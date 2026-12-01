"""The claim check: a second opinion on whether each claim's passage supports it."""
import copy
import json

import pytest
from fastapi.testclient import TestClient

from knowledge_graph import main as pipeline
from knowledge_graph import server, verification
from knowledge_graph.config import apply_defaults
from knowledge_graph.llm import LLMError
from knowledge_graph.query import GraphIndex, format_facts
from knowledge_graph.verification import check_claims, check_summary, pending_claims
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
TEXT = ("Marie Curie was a physicist born in Warsaw. She studied in Paris. Pierre was appointed professor at the Sorbonne. "
        "Their daughter Irène was born in 1897. That same year she finished her thesis.")
FACTS = [("Marie Curie", "was born in", "Warsaw", 0), ("Marie Curie", "studied in", "Paris", 1),
         ("Pierre Curie", "was appointed professor at", "University of Paris", 2),
         ("Irène", "is daughter of", "Marie Curie", 3), ("Marie Curie", "finished", "thesis", 4)]


class Checker:
    """Answers every batch from a table of verdicts keyed by the claim's object."""
    model = "fake-checker"

    def __init__(self, doubts=None, reply=None):
        self.doubts, self.reply, self.prompts, self.dropped = doubts or {}, reply, [], 0

    def complete(self, user, system=None):
        self.prompts.append(user)
        if self.reply is not None:
            return self.reply
        results = []
        for line in user.splitlines():
            if line.startswith("Claim "):
                number = int(line.split(":")[0].split()[1])
                verdict, reason = next(((v, r) for key, (v, r) in self.doubts.items() if f"| {key}" in line), ("supported", ""))
                results.append({"claim": number, "verdict": verdict, "reason": reason})
        return json.dumps({"results": results})

    def invalidate(self, *args):
        self.dropped += 1


def collection():
    doc = document_record("curie.txt", TEXT)
    claims = [{"subject": s, "predicate": p, "object": o, "document_id": doc["id"], "document": "curie.txt",
               "source": doc["passages"][i]["text"], "evidence": [doc["passages"][i]]} for s, p, o, i in FACTS]
    claims.append({"subject": "Marie Curie", "predicate": "won", "object": "Nobel Prize"})  # cites nothing
    workspace, _ = apply_document_update(empty_workspace("Curie"), [("curie.txt", TEXT)], claims)
    return workspace


SORBONNE = {"University of Paris": ("partly", "The passage says the Sorbonne,  not the University of Paris.")}


def test_verdicts_are_stored_and_shown_on_the_claims():
    workspace = collection()
    client = Checker(SORBONNE)
    counts = check_claims(workspace, CFG, client)
    assert counts == {"checked": 5, "supported": 4, "partly": 1, "unsupported": 0, "failed": 0, "skipped": 1}
    by_object = {t["object"]: t for t in projected_claims(workspace)}
    assert by_object["Warsaw"]["check"] == {"verdict": "supported"}
    assert by_object["University of Paris"]["check"] == {"verdict": "partly",
                                                         "reason": "The passage says the Sorbonne, not the University of Paris."}
    assert "check" not in by_object["Nobel Prize"]  # nothing to check it against
    assert check_summary(projected_claims(workspace)) == {"supported": 4, "partly": 1, "unsupported": 0, "checked": 5,
                                                          "unchecked": 1, "doubted": 1}


def test_the_checker_sees_the_sentences_before_the_passage():
    workspace = collection()
    client = Checker()
    check_claims(workspace, CFG, client)
    prompt = client.prompts[0]
    block = prompt[prompt.index("| thesis"):]
    assert 'Just before the passage: "' in block and "Their daughter Irène was born in 1897." in block.split("Passages:")[0]
    assert 'The document begins: "Marie Curie was a physicist born in Warsaw."' in block
    first = prompt[prompt.index("Claim 1:"):prompt.index("Claim 2:")]
    assert "Just before" not in first and "document begins" not in first  # the first sentence has nothing before it


def test_only_claims_without_a_current_verdict_are_sent_again():
    workspace = collection()
    client = Checker()
    check_claims(workspace, CFG, client)
    assert pending_claims(workspace) == [] and check_claims(workspace, CFG, client)["checked"] == 0
    assert len(client.prompts) == 1

    workspace["claims"][0]["evidence"][0]["text"] = "Marie Curie was born in Kraków."   # the passage changed
    assert [t["object"] for _, t in pending_claims(workspace)] == ["Warsaw"]
    assert "check" not in next(t for t in projected_claims(workspace) if t["object"] == "Warsaw")  # the old verdict is not shown
    assert check_claims(workspace, CFG, client)["checked"] == 1
    assert check_claims(workspace, CFG, client, refresh=True)["checked"] == 5

    workspace["claims"] = workspace["claims"][1:]
    check_claims(workspace, CFG, client)
    assert set(workspace["checks"]) == {claim_id(t) for t in workspace["claims"][:4]}  # verdicts of removed claims go


def test_a_reply_that_cannot_be_read_leaves_claims_unchecked():
    workspace = collection()
    client = Checker(reply="I think they are all fine.")
    counts = check_claims(workspace, CFG, client)
    assert counts["checked"] == 0 and counts["failed"] == 5 and client.dropped == 1 and workspace["checks"] == {}
    partial = Checker(reply=json.dumps({"results": [{"claim": 1, "verdict": "Supported"}, {"claim": 2, "verdict": "maybe"},
                                                    {"claim": 99, "verdict": "supported"}, "x"]}))
    counts = check_claims(workspace, CFG, partial)
    assert counts["checked"] == 1 and counts["failed"] == 4


def test_a_doubted_claim_can_be_kept_and_then_leaves_the_list():
    workspace = collection()
    check_claims(workspace, CFG, Checker(SORBONNE))
    doubted = next(t for t in projected_claims(workspace) if t["object"] == "University of Paris")
    set_correction(workspace, "confirm", {"claim_id": doubted["id"]})
    kept = next(t for t in projected_claims(workspace) if t["object"] == "University of Paris")
    assert kept["check"]["confirmed"] is True and check_summary(projected_claims(workspace))["doubted"] == 0
    set_correction(workspace, "unconfirm", {"claim_id": doubted["id"]})
    assert check_summary(projected_claims(workspace))["doubted"] == 1
    with pytest.raises(WorkspaceError):
        set_correction(workspace, "confirm", {"claim_id": "claim_nope"})


def test_chat_is_told_which_facts_are_doubted():
    workspace = collection()
    check_claims(workspace, CFG, Checker(SORBONNE))
    triples = projected_claims(workspace)
    text, _ = format_facts(GraphIndex.build(triples), range(len(triples)))
    assert text.count("[doubted:") == 1 and "only partly supports this (The passage says the Sorbonne" in text


def test_checks_survive_a_save_and_bad_ones_are_refused(tmp_path):
    workspace = collection()
    check_claims(workspace, CFG, Checker(SORBONNE))
    save_workspace(tmp_path / "curie.json", workspace)
    assert len(load_workspace(tmp_path / "curie.json")["checks"]) == 5
    flat = json.loads((tmp_path / "curie.json").read_text(encoding="utf-8"))
    assert sum(1 for t in flat if t.get("check")) == 5
    workspace["checks"]["x"] = {"verdict": "fine"}
    (tmp_path / "curie.workspace.json").write_text(json.dumps(workspace), encoding="utf-8")
    with pytest.raises(WorkspaceError, match="claim checks"):
        load_workspace(tmp_path / "curie.json")


@pytest.fixture
def checker(tmp_path, monkeypatch):
    save_workspace(tmp_path / "Curie.json", collection())
    fake = Checker(SORBONNE)
    monkeypatch.setattr(verification.LLMClient, "from_config", classmethod(lambda cls, config: fake))
    return fake


def test_the_server_checks_in_steps_until_nothing_remains(checker, tmp_path):
    client = TestClient(server.create_app(copy.deepcopy(CFG), str(tmp_path)))
    assert '"checkEndpoint"' in client.get("/graph/Curie").text
    first = client.post("/api/check/Curie", json={"limit": 2}).json()
    assert first["counts"]["checked"] == 2 and first["remaining"] == 3 and first["summary"]["unchecked"] == 4
    assert client.post("/api/check/Curie", json={"limit": 200}).json()["remaining"] == 0
    done = client.post("/api/check/Curie", json={})
    assert done.json() == {"counts": {"checked": 0}, "remaining": 0, "revision": done.json()["revision"],
                           "summary": {"supported": 4, "partly": 1, "unsupported": 0, "checked": 5, "unchecked": 1, "doubted": 1}}
    page = client.get("/graph/Curie").text
    assert "The passage says the Sorbonne, not the University of Paris." in page

    doubted = next(t for t in projected_claims(load_workspace(tmp_path / "Curie.json")) if t["object"] == "University of Paris")
    checker.doubts = {}
    again = client.post("/api/check/Curie", json={"claim_id": doubted["id"]}).json()   # one claim, asked again
    assert again["checks"] == {doubted["id"]: {"verdict": "supported"}} and again["summary"]["doubted"] == 0
    assert client.post("/api/review/Curie", json={"revision": again["revision"], "action": "confirm",
                                                  "claim_id": doubted["id"]}).status_code == 200
    unsourced = next(t for t in projected_claims(load_workspace(tmp_path / "Curie.json")) if t["object"] == "Nobel Prize")
    assert client.post("/api/check/Curie", json={"claim_id": unsourced["id"]}).status_code == 409
    assert client.post("/api/check/Nope", json={}).status_code == 404


def test_a_failed_check_is_reported_and_a_read_only_library_refuses(checker, tmp_path):
    checker.reply = "no json"
    client = TestClient(server.create_app(copy.deepcopy(CFG), str(tmp_path)))
    assert client.post("/api/check/Curie", json={}).status_code == 502
    assert "checks" not in load_workspace(tmp_path / "Curie.json")
    read_only = TestClient(server.create_app(copy.deepcopy(CFG), str(tmp_path), read_only=True))
    assert read_only.post("/api/check/Curie", json={}).status_code == 403
    assert '"checkEndpoint"' not in read_only.get("/graph/Curie").text


def test_the_command_line_checks_a_collection_and_lists_the_doubts(checker, tmp_path, capsys):
    counts = pipeline.verify_collection(str(tmp_path / "Curie.json"), copy.deepcopy(CFG))
    out = capsys.readouterr().out
    assert counts["checked"] == 5 and "Checking 5 claims" in out and "Supported: 4  Partly: 1  Not supported: 0  Unchecked: 1" in out
    assert "partly: Pierre Curie | was appointed professor at | University of Paris  (The passage says the Sorbonne" in out
    assert "The passage says the Sorbonne" in (tmp_path / "Curie.html").read_text(encoding="utf-8")
    assert pipeline.verify_collection(str(tmp_path / "Curie.json"), copy.deepcopy(CFG))["checked"] == 0
    assert "already has a current verdict" in capsys.readouterr().out


def test_a_request_failure_does_not_stop_the_run():
    class Flaky(Checker):
        def complete(self, user, system=None):
            if not self.prompts:
                self.prompts.append(user)
                raise LLMError("timeout")
            return super().complete(user, system)

    workspace = collection()
    workspace["claims"] = workspace["claims"] * 1  # five checkable claims fit one batch; force two batches
    verification_batch = verification.BATCH
    verification.BATCH = 3
    try:
        counts = check_claims(workspace, CFG, Flaky())
    finally:
        verification.BATCH = verification_batch
    assert counts["failed"] == 3 and counts["checked"] == 2


def test_merged_names_are_given_to_the_checker():
    line = verification.claim_line({"subject": "Hanford Engineer Works", "predicate": "shipped", "object": "plutonium",
                                    "subject_aliases": ["Hanford"], "object_aliases": None, "time": "1945", "polarity": "negative"})
    assert line == ('Hanford Engineer Works | shipped | plutonium  [time: 1945; "Hanford Engineer Works" is also written: Hanford; negated]')
