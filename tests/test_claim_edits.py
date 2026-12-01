"""Editing a claim: the reviewer's wording lies over the extracted claim and can be undone."""
import copy
import json

import pytest
from fastapi.testclient import TestClient

from knowledge_graph import server, verification
from knowledge_graph.config import apply_defaults
from knowledge_graph.llm import LLMError
from knowledge_graph.summaries import current_summaries, store_summary, summarize
from knowledge_graph.verification import check_claims, pending_claims, suggest_fix
from knowledge_graph.visualization import build_graph_data
from knowledge_graph.workspace import (
    WorkspaceError,
    apply_document_update,
    claim_id,
    document_record,
    empty_workspace,
    load_workspace,
    projected_claims,
    save_workspace,
    set_correction,
)

CFG = apply_defaults({'llm': {'model': 'fake', 'base_url': 'http://unused'},
                      'inference': {'enabled': False}, 'standardization': {'enabled': False},
                      'visualization': {'name_communities': False}})
TEXT = ("Coffee is grown in the tropics. Coffea canephora, known as robusta, is native to central Africa. It tolerates heat. It is grown mainly in Vietnam. "
        "Many smallholders sell through cooperatives. The report left out the details. Robusta trades on the London exchange.")
FACTS = [("Coffea canephora", "is native to", "central Africa", 1, {}), ("Coffea canephora", "tolerates", "heat", 2, {}),
         ("Coffea canephora", "is grown mainly in", "Vietnam", 3, {}),
         ("smallholder farmers", "sell through", "cooperatives", 4, {}),
         ("report", "omitted", "details", 5, {"polarity": "negative"}),
         ("Coffea canephora", "trades on", "London exchange", 6, {})]


def collection():
    doc = document_record("coffee.txt", TEXT)
    claims = [{"subject": s, "predicate": p, "object": o, "document_id": doc["id"], "document": "coffee.txt",
               "source": doc["passages"][i]["text"], "evidence": [doc["passages"][i]], **extra} for s, p, o, i, extra in FACTS]
    workspace, _ = apply_document_update(empty_workspace("Coffee"), [("coffee.txt", TEXT)], claims)
    return workspace


def find(workspace, obj):
    return next(t for t in projected_claims(workspace) if t["object"] == obj or t.get("edited", {}).get("object") == obj)


class Model:
    model = "fake"

    def __init__(self, reply=None):
        self.reply, self.prompts, self.dropped = reply, [], 0

    def complete(self, user, system=None):
        self.prompts.append(user)
        if self.reply is not None:
            return self.reply if isinstance(self.reply, str) else json.dumps(self.reply)
        n = sum(1 for line in user.splitlines() if line.startswith("Claim "))
        return json.dumps({"results": [{"claim": i, "verdict": "supported", "reason": ""} for i in range(1, n + 1)]})

    def invalidate(self, *args):
        self.dropped += 1


def test_an_edit_changes_what_is_shown_and_keeps_what_was_extracted():
    workspace = collection()
    original = find(workspace, "details")
    set_correction(workspace, "edit", {"claim_id": original["id"], "fields": {"polarity": "positive", "predicate": " left  out "}})
    edited = find(workspace, "details")
    assert edited["id"] == original["id"] and edited["predicate"] == "left out" and "polarity" not in edited or edited["polarity"] == "positive"
    assert edited["edited"] == {"polarity": "negative", "predicate": "omitted"}
    assert workspace["claims"][4]["predicate"] == "omitted" and workspace["claims"][4]["polarity"] == "negative"

    set_correction(workspace, "edit", {"claim_id": original["id"], "fields": {"predicate": "omitted", "polarity": "negative"}})
    assert "edits" in workspace["overrides"] and workspace["overrides"]["edits"] == {}  # back to the original: no edit left
    set_correction(workspace, "edit", {"claim_id": original["id"], "fields": {"time": "1945"}})
    assert find(workspace, "details")["time"] == "1945"
    set_correction(workspace, "unedit", {"claim_id": original["id"]})
    assert "edited" not in find(workspace, "details") and "time" not in find(workspace, "details")


def test_bad_edits_are_refused():
    workspace = collection()
    cid = find(workspace, "heat")["id"]
    for fields in ({"predicate": "  "}, {"polarity": "maybe"}, {"colour": "red"}, {"object": "coffea canephora"}, {"time": 1945}, "x"):
        with pytest.raises(WorkspaceError):
            set_correction(workspace, "edit", {"claim_id": cid, "fields": fields})
    workspace["inferred"] = [{"subject": "heat", "predicate": "is a", "object": "weather", "inferred": True}]
    with pytest.raises(WorkspaceError, match="extracted"):
        set_correction(workspace, "edit", {"claim_id": claim_id(workspace["inferred"][0]), "fields": {"predicate": "is"}})
    assert workspace["overrides"].get("edits", {}) == {}


def test_an_edit_ends_the_old_verdict_and_the_edited_claim_is_checked():
    workspace = collection()
    client = Model()
    check_claims(workspace, CFG, client)
    cid = find(workspace, "cooperatives")["id"]
    assert find(workspace, "cooperatives")["check"]["verdict"] == "supported" and pending_claims(workspace) == []
    set_correction(workspace, "confirm", {"claim_id": cid})
    set_correction(workspace, "edit", {"claim_id": cid, "fields": {"subject": "many smallholder farmers"}})
    assert "check" not in find(workspace, "cooperatives") and workspace["overrides"]["confirmed"] == []
    assert [t["subject"] for _, t in pending_claims(workspace)] == ["many smallholder farmers"]
    check_claims(workspace, CFG, client)
    assert "Claim 1: many smallholder farmers | sell through | cooperatives" in client.prompts[-1]
    assert find(workspace, "cooperatives")["check"]["verdict"] == "supported"
    set_correction(workspace, "unedit", {"claim_id": cid})
    assert "check" not in find(workspace, "cooperatives")  # the verdict was for the edited wording


def test_an_edit_marks_a_summary_that_used_the_claim_as_out_of_date():
    workspace = collection()
    data = build_graph_data(projected_claims(workspace), dates_as_values=True)
    store_summary(workspace, "entity", "Coffea canephora",
                  summarize(workspace, data, "entity", "Coffea canephora", CFG, Model("It is native to central Africa [1].")))
    assert current_summaries(workspace, data)["entities"]["Coffea canephora"]["stale"] is False
    set_correction(workspace, "edit", {"claim_id": find(workspace, "heat")["id"], "fields": {"predicate": "withstands"}})
    assert current_summaries(workspace, data)["entities"]["Coffea canephora"]["stale"] is True


def test_the_checker_is_shown_the_sentence_that_introduces_a_name():
    workspace = collection()
    client = Model()
    check_claims(workspace, CFG, client)
    block = client.prompts[0][client.prompts[0].index("| London exchange"):]
    assert 'Earlier in the document: "Coffea canephora, known as robusta, is native to central Africa."' in block
    early = client.prompts[0][client.prompts[0].index("Claim 2:"):client.prompts[0].index("Claim 3:")]
    assert "Earlier in the document" not in early  # the name is already in the sentences just before


def test_a_suggested_fix_gives_only_the_fields_that_change():
    workspace = collection()
    cid = find(workspace, "details")["id"]
    fix = suggest_fix(workspace, cid, CFG, Model({"action": "edit", "subject": "report", "predicate": "omitted", "object": "details",
                                                 "time": None, "polarity": "positive", "reason": "It did  leave them out."}))
    assert fix == {"action": "edit", "fields": {"polarity": "positive"}, "reason": "It did leave them out."}
    same = Model({"action": "edit", "subject": "report", "predicate": "omitted", "object": "details", "polarity": "negative"})
    assert suggest_fix(workspace, cid, CFG, same) == {"action": "keep"}
    assert suggest_fix(workspace, cid, CFG, Model({"action": "reject", "reason": "Not said."})) == {"action": "reject", "reason": "Not said."}
    bad = Model("Looks fine to me.")
    with pytest.raises(LLMError):
        suggest_fix(workspace, cid, CFG, bad)
    assert bad.dropped == 1
    assert workspace["overrides"].get("edits") is None  # a suggestion changes nothing


def test_a_suggestion_is_told_what_the_check_found():
    workspace = collection()
    doubts = Model({"results": [{"claim": 5, "verdict": "partly", "reason": "The report did leave them out."}]
                    + [{"claim": i, "verdict": "supported"} for i in (1, 2, 3, 4, 6)]})
    check_claims(workspace, CFG, doubts)
    client = Model({"action": "keep"})
    suggest_fix(workspace, find(workspace, "details")["id"], CFG, client)
    assert "A reviewer's note on what is wrong: The report did leave them out." in client.prompts[0]
    assert "Claim 1: report | omitted | details  [negated]" in client.prompts[0]


@pytest.fixture
def app(tmp_path, monkeypatch):
    save_workspace(tmp_path / "Coffee.json", collection())
    fake = Model({"action": "edit", "subject": "many smallholder farmers", "predicate": "sell through", "object": "cooperatives",
                  "time": "", "polarity": "positive", "reason": "The passage says many."})
    monkeypatch.setattr(verification.LLMClient, "from_config", classmethod(lambda cls, config: fake))
    return fake


def test_the_server_suggests_then_saves_an_edit_and_undoes_it(app, tmp_path):
    client = TestClient(server.create_app(copy.deepcopy(CFG), str(tmp_path)))
    assert '"fixEndpoint"' in client.get("/graph/Coffee").text
    workspace = load_workspace(tmp_path / "Coffee.json")
    cid = find(workspace, "cooperatives")["id"]
    fix = client.post("/api/fix/Coffee", json={"claim_id": cid}).json()
    assert fix == {"action": "edit", "fields": {"subject": "many smallholder farmers"}, "reason": "The passage says many."}
    assert load_workspace(tmp_path / "Coffee.json")["revision"] == workspace["revision"]  # nothing saved yet

    saved = client.post("/api/review/Coffee", json={"revision": workspace["revision"], "action": "edit", "claim_id": cid,
                                                    "fields": fix["fields"]})
    assert saved.status_code == 200
    flat = json.loads((tmp_path / "Coffee.json").read_text(encoding="utf-8"))
    assert any(t["subject"] == "many smallholder farmers" and t["edited"] == {"subject": "smallholder farmers"} for t in flat)
    assert "many smallholder farmers" in client.get("/graph/Coffee").text
    undone = client.post("/api/review/Coffee", json={"revision": saved.json()["revision"], "action": "unedit", "claim_id": cid})
    assert undone.status_code == 200 and "many smallholder farmers" not in (tmp_path / "Coffee.json").read_text(encoding="utf-8")

    assert client.post("/api/fix/Coffee", json={"claim_id": "claim_nope"}).status_code == 409
    read_only = TestClient(server.create_app(copy.deepcopy(CFG), str(tmp_path), read_only=True))
    assert read_only.post("/api/fix/Coffee", json={"claim_id": cid}).status_code == 403
    assert '"fixEndpoint"' not in read_only.get("/graph/Coffee").text


def test_edits_are_validated_when_a_workspace_is_loaded(tmp_path):
    workspace = collection()
    set_correction(workspace, "edit", {"claim_id": find(workspace, "heat")["id"], "fields": {"predicate": "withstands"}})
    save_workspace(tmp_path / "c.json", workspace)
    assert find(load_workspace(tmp_path / "c.json"), "heat")["predicate"] == "withstands"
    workspace["overrides"]["edits"]["x"] = {"colour": "red"}
    (tmp_path / "c.workspace.json").write_text(json.dumps(workspace), encoding="utf-8")
    with pytest.raises(WorkspaceError, match="claim edits"):
        load_workspace(tmp_path / "c.json")
