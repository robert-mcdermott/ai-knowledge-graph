"""Cited summaries: written from extracted claims, stored with the workspace, and flagged when they age."""
import copy
import json

import pytest
from fastapi.testclient import TestClient

from knowledge_graph import main as pipeline
from knowledge_graph import server, summaries
from knowledge_graph.config import apply_defaults
from knowledge_graph.llm import LLMError
from knowledge_graph.summaries import (
    clean_summary,
    current_summaries,
    store_summary,
    summarize,
    summarize_themes,
)
from knowledge_graph.visualization import build_graph_data
from knowledge_graph.workspace import (
    WorkspaceError,
    apply_document_update,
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

TEXT = ("Marie Curie was born in Warsaw. Marie Curie discovered polonium. Marie Curie discovered radium. "
        "Marie Curie married Pierre Curie. Pierre Curie taught at the Sorbonne.")
FACTS = [("Marie Curie", "was born in", "Warsaw"), ("Marie Curie", "discovered", "polonium"),
         ("Marie Curie", "discovered", "radium"), ("Marie Curie", "married", "Pierre Curie"),
         ("Pierre Curie", "taught at", "Sorbonne")]


class FakeClient:
    model = "fake-model"

    def __init__(self, reply):
        self.reply, self.prompts, self.dropped = reply, [], 0

    def complete(self, user_prompt, system_prompt=None):
        self.prompts.append(user_prompt)
        return self.reply

    def invalidate(self, user_prompt, system_prompt=None):
        self.dropped += 1


def collection():
    doc = document_record("curie.txt", TEXT)
    claims = [{"subject": s, "predicate": p, "object": o, "document_id": doc["id"], "document": "curie.txt",
               "source": doc["passages"][min(i, len(doc["passages"]) - 1)]["text"],
               "evidence": [doc["passages"][min(i, len(doc["passages"]) - 1)]]} for i, (s, p, o) in enumerate(FACTS)]
    workspace, _ = apply_document_update(empty_workspace("Curie"), [("curie.txt", TEXT)], claims)
    return workspace


def graph(workspace):
    return build_graph_data(projected_claims(workspace), dates_as_values=True)


def test_citation_marks_are_renumbered_and_unknown_ones_removed():
    text, cites = clean_summary("<think>plan</think>She found two elements [4, 2]. She was Polish [9].\nFacts used: [4, 2]",
                                {2: "claim_b", 4: "claim_d"})
    assert text == "She found two elements [1][2]. She was Polish."
    assert cites == {"1": "claim_d", "2": "claim_b"}


def test_a_reply_without_citations_is_refused():
    with pytest.raises(LLMError):
        clean_summary("Marie Curie was a physicist.", {1: "claim_a"})


def test_an_entity_summary_cites_claims_and_is_current_until_they_change():
    workspace = collection()
    client = FakeClient("Marie Curie was born in Warsaw [1] and discovered polonium and radium [2][3].")
    record = summarize(workspace, graph(workspace), "entity", "Marie Curie", CFG, client)
    ids = [t["id"] for t in projected_claims(workspace)]
    assert record["cites"] == {"1": ids[0], "2": ids[1], "3": ids[2]}
    assert record["claims"] == 4 and record["model"] == "fake-model"
    assert "[1] Marie Curie → was born in → Warsaw" in client.prompts[0]
    assert "Pierre Curie → taught at" not in client.prompts[0]  # a claim that does not name the entity

    store_summary(workspace, "entity", "Marie Curie", record)
    shown = current_summaries(workspace, graph(workspace))["entities"]["Marie Curie"]
    assert shown["stale"] is False and shown["text"].startswith("Marie Curie was born")

    set_correction(workspace, "reject", {"claim_id": ids[1]})
    shown = current_summaries(workspace, graph(workspace))["entities"]["Marie Curie"]
    assert shown["stale"] is True and "2" not in shown["cites"]  # the rejected claim can no longer be opened


def test_inferred_claims_are_never_summarized():
    workspace = collection()
    workspace["inferred"] = [{"subject": "Marie Curie", "predicate": "worked with", "object": "Sorbonne", "inferred": True}]
    client = FakeClient("She was born in Warsaw [1].")
    summarize(workspace, graph(workspace), "entity", "Marie Curie", CFG, client)
    assert "worked with" not in client.prompts[0]


def test_too_few_claims_or_an_unknown_subject_is_an_error_without_a_model_call():
    workspace = collection()
    client = FakeClient("unused")
    with pytest.raises(WorkspaceError, match="too few"):
        summarize(workspace, graph(workspace), "entity", "Sorbonne", CFG, client)
    with pytest.raises(WorkspaceError, match="Unknown"):
        summarize(workspace, graph(workspace), "theme", "Nobody", CFG, client)
    assert client.prompts == []


def test_an_uncited_reply_is_dropped_from_the_reply_cache():
    workspace = collection()
    client = FakeClient("Marie Curie was a scientist.")
    with pytest.raises(LLMError):
        summarize(workspace, graph(workspace), "entity", "Marie Curie", CFG, client)
    assert client.dropped == 1


def test_theme_summaries_are_written_once_and_again_only_when_stale():
    workspace = collection()
    client = FakeClient("The Curies worked on radioactive elements [1][2].")
    data = graph(workspace)
    assert summarize_themes(workspace, data, CFG, client) >= 1
    key = data["meta"]["communities"][0]["top"][0]
    assert workspace["summaries"]["themes"][key]["text"].startswith("The Curies")
    asked = len(client.prompts)
    assert summarize_themes(workspace, data, CFG, client) == 0 and len(client.prompts) == asked

    set_correction(workspace, "reject", {"claim_id": projected_claims(workspace)[0]["id"]})
    assert summarize_themes(workspace, graph(workspace), CFG, client) >= 1


def test_summaries_survive_a_save_and_reach_the_page(tmp_path):
    workspace = collection()
    record = summarize(workspace, graph(workspace), "entity", "Marie Curie", CFG, FakeClient("Born in Warsaw [1]."))
    store_summary(workspace, "entity", "Marie Curie", record)
    path = tmp_path / "curie.json"
    save_workspace(path, workspace)
    loaded = load_workspace(path)
    assert loaded["summaries"]["entities"]["Marie Curie"]["text"] == "Born in Warsaw [1]."
    html = tmp_path / "curie.html"
    from knowledge_graph.visualization import render_knowledge_graph
    _, data = render_knowledge_graph(projected_claims(loaded), str(html), config=CFG, workspace=loaded)
    assert data["meta"]["summaries"]["entities"]["Marie Curie"]["stale"] is False
    assert "Born in Warsaw [1]." in html.read_text(encoding="utf-8")

    loaded["summaries"]["entities"]["Marie Curie"] = "not a record"
    (tmp_path / "curie.workspace.json").write_text(json.dumps(loaded), encoding="utf-8")
    with pytest.raises(WorkspaceError, match="summaries"):
        load_workspace(path)


@pytest.fixture
def app(tmp_path, monkeypatch):
    save_workspace(tmp_path / "Curie.json", collection())
    fake = FakeClient("Marie Curie discovered polonium [2] and radium [3].")
    monkeypatch.setattr(summaries.LLMClient, "from_config", classmethod(lambda cls, config: fake))
    return fake


def test_the_server_writes_a_summary_and_keeps_it(app, tmp_path):
    client = TestClient(server.create_app(copy.deepcopy(CFG), str(tmp_path)))
    assert "/api/summaries/Curie" in client.get("/graph/Curie").text
    reply = client.post("/api/summaries/Curie", json={"kind": "entity", "key": "Marie Curie"})
    assert reply.status_code == 200, reply.text
    body = reply.json()
    assert body["summary"]["text"] == "Marie Curie discovered polonium [1] and radium [2]." and body["summary"]["stale"] is False
    assert body["revision"] == load_workspace(tmp_path / "Curie.json")["revision"]
    assert "discovered polonium [1]" in client.get("/graph/Curie").text  # the page a later visit loads
    # A correction made with the revision the reply gave is accepted without a reload.
    cid = projected_claims(load_workspace(tmp_path / "Curie.json"))[4]["id"]
    assert client.post("/api/review/Curie", json={"revision": body["revision"], "action": "reject", "claim_id": cid}).status_code == 200

    assert client.post("/api/summaries/Curie", json={"kind": "entity", "key": "Marie Curie", "refresh": True}).status_code == 200
    assert app.dropped == 1  # "Rewrite" does not serve the cached reply
    assert client.post("/api/summaries/Curie", json={"kind": "page", "key": "x"}).status_code == 400
    assert client.post("/api/summaries/Curie", json={"kind": "entity", "key": "Sorbonne"}).status_code == 409
    assert client.post("/api/summaries/Nope", json={"kind": "entity", "key": "Marie Curie"}).status_code == 404


def test_a_model_failure_is_reported_and_nothing_is_saved(app, tmp_path):
    app.reply = "No citations here."
    client = TestClient(server.create_app(copy.deepcopy(CFG), str(tmp_path)))
    reply = client.post("/api/summaries/Curie", json={"kind": "entity", "key": "Marie Curie"})
    assert reply.status_code == 502 and "citations" in reply.json()["detail"]
    assert "summaries" not in load_workspace(tmp_path / "Curie.json")


def test_a_read_only_library_shows_summaries_but_writes_none(app, tmp_path):
    workspace = load_workspace(tmp_path / "Curie.json")
    store_summary(workspace, "entity", "Marie Curie",
                  summarize(workspace, graph(workspace), "entity", "Marie Curie", CFG, FakeClient("Born in Warsaw [1].")))
    save_workspace(tmp_path / "Curie.json", workspace)
    client = TestClient(server.create_app(copy.deepcopy(CFG), str(tmp_path), read_only=True))
    page = client.get("/graph/Curie").text
    assert "Born in Warsaw [1]." in page and "/api/summaries/Curie" not in page
    assert client.post("/api/summaries/Curie", json={"kind": "entity", "key": "Marie Curie"}).status_code == 403


def test_the_command_line_summarizes_a_collection_as_it_is(app, tmp_path, capsys):
    path = tmp_path / "Curie.json"
    assert pipeline.summarize_collection(str(path), copy.deepcopy(CFG)) >= 1
    workspace = load_workspace(path)
    assert next(iter(workspace["summaries"]["themes"].values()))["text"].startswith("Marie Curie discovered")
    assert "Marie Curie discovered polonium [1]" in (tmp_path / "Curie.html").read_text(encoding="utf-8")
    assert "Wrote" in capsys.readouterr().out
    asked = len(app.prompts)
    assert pipeline.summarize_collection(str(path), copy.deepcopy(CFG)) == 0 and len(app.prompts) == asked


def test_a_collection_in_another_language_is_summarized_in_that_language():
    spanish = ("La Alhambra es un conjunto de palacios y jardines que se encuentra en la ciudad de Granada. "
               "Los reyes nazaríes la construyeron durante los siglos trece y catorce sobre la colina de la Sabika. ") * 3
    workspace = collection()
    workspace["documents"][0]["text"] = spanish
    assert summaries.summary_config(workspace, CFG)["extraction"]["language"] == "Spanish"
    assert summaries.summary_config(collection(), CFG) is CFG  # English: nothing to add
    fixed = apply_defaults({"llm": {"model": "fake", "base_url": "http://unused"}, "extraction": {"language": "French"}})
    assert summaries.summary_config(workspace, fixed) is fixed  # a configured language wins
