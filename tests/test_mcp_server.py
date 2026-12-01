"""The MCP tools: plain-method behavior first, then the same tools through a real MCP client."""
import asyncio
import json

import pytest

from knowledge_graph.config import apply_defaults
from knowledge_graph.llm import LLMClient, LLMError
from knowledge_graph.mcp_server import Collections, ToolFailure, create_server
from knowledge_graph.workspace import (
    apply_document_update,
    document_record,
    empty_workspace,
    load_workspace,
    save_workspace,
)

CFG = apply_defaults({"llm": {"model": "fake", "base_url": "http://unused"}, "inference": {"enabled": False},
                      "standardization": {"enabled": False}, "visualization": {"name_communities": False}})
DOC_A = "James Watt refined the steam engine in 1769. Steam engines powered railways. Railways connected cities."
DOC_B = "The cotton gin was invented by Eli Whitney."


def claim(doc, passage, subject, predicate, obj, **extra):
    return {"subject": subject, "predicate": predicate, "object": obj, "document": doc["name"], "document_id": doc["id"],
            "evidence": [doc["passages"][passage]], "source": doc["passages"][passage]["text"], **extra}


@pytest.fixture
def graphs(tmp_path):
    a, b = document_record("a.txt", DOC_A), document_record("b.txt", DOC_B)
    triples = [
        claim(a, 0, "James Watt", "refined", "steam engine", time="1769", subject_type="person",
              object_type="technology", subject_aliases=["Watt"]),
        claim(a, 1, "steam engine", "powered", "railways", subject_type="technology", object_type="technology"),
        claim(a, 2, "railways", "connected", "cities", object_type="place"),
        claim(b, 0, "cotton gin", "invented by", "Eli Whitney", polarity="uncertain", object_type="person"),
    ]
    workspace, _ = apply_document_update(empty_workspace("history"), [("a.txt", DOC_A), ("b.txt", DOC_B)], triples)
    workspace["inferred"] = [{"subject": "steam engine", "predicate": "is a", "object": "engine", "inferred": True,
                              "method": "taxonomy"}]
    save_workspace(str(tmp_path / "history.json"), workspace)
    return tmp_path


@pytest.fixture
def kg(graphs):
    return Collections(str(graphs), CFG)


class Fake:
    """Stands in for the model; every reply cites the first passage it was shown."""

    def __init__(self, triples=None, error=None):
        self.triples = triples if triples is not None else [
            {"subject": "Ada Lovelace", "predicate": "wrote", "object": "the first program",
             "subject_type": "person", "object_type": "work", "source_ids": ["P1"]}]
        self.error, self.calls = error, 0

    def complete(self, user, system=None):
        self.calls += 1
        if self.error:
            raise self.error
        return json.dumps({"triples": self.triples})

    def invalidate(self, *args):
        pass


def install(monkeypatch, fake):
    monkeypatch.setattr(LLMClient, "from_config", classmethod(lambda cls, cfg: fake))
    return fake


# ------------------------------------------------------------------ read tools
def test_list_and_overview(kg):
    listing = kg.list_collections()
    assert listing["count"] == 1
    assert listing["collections"][0] | {"modified": ""} == {
        "name": "history", "entities": 7, "claims": 5, "inferred_claims": 1, "documents": 2, "modified": ""}
    overview = kg.overview("history")
    assert overview["extracted_claims"] == 4 and overview["inferred_claims"] == 1
    assert overview["documents"] == ["a.txt", "b.txt"]
    assert overview["central_entities"][0] == {"entity": "steam engine", "connections": 3, "type": "technology"}
    assert sum(t["entities"] for t in overview["themes"]) == 7
    assert overview["entity_types"]["person"] == 2


def test_unknown_collection_names_the_available_ones(kg):
    with pytest.raises(ToolFailure, match="Available collections: history"):
        kg.overview("nope")
    with pytest.raises(ToolFailure, match="No collection named"):
        kg.overview("../history")


def test_search_entities_matches_names_aliases_and_words(kg):
    by_alias = kg.search_entities("history", "watt")["entities"]
    assert by_alias[0]["entity"] == "James Watt" and by_alias[0]["aliases"] == ["Watt"]
    # An exact name outranks a longer name that contains it.
    assert [e["entity"] for e in kg.search_entities("history", "engine")["entities"]][:2] == ["engine", "steam engine"]
    assert kg.search_entities("history", "railway travel")["entities"][0]["entity"] == "railways"
    nothing = kg.search_entities("history", "quantum chromodynamics")
    assert nothing["count"] == 0 and "kg_get_overview" in nothing["hint"]
    assert kg.search_entities("history", "e", limit=2)["count"] == 2


def test_get_entity_lists_claims_with_direction_evidence_and_paging(kg):
    entity = kg.get_entity("history", "STEAM ENGINE")
    assert entity["entity"] == "steam engine" and entity["total_claims"] == 3 and not entity["has_more"]
    first = entity["claims"][0]
    assert (first["subject"], first["direction"], first["time"]) == ("James Watt", "incoming", "1769")
    assert first["kind"] == "extracted" and first["evidence"] == "source-linked" and first["documents"] == ["a.txt"]
    assert first["passage"] == "James Watt refined the steam engine in 1769."
    assert entity["claims"][-1] == {"id": entity["claims"][-1]["id"], "subject": "steam engine", "predicate": "is a",
                                    "object": "engine", "kind": "inferred", "method": "taxonomy", "direction": "outgoing"}
    assert kg.get_entity("history", "steam engine", extracted_only=True)["total_claims"] == 2
    page = kg.get_entity("history", "steam engine", limit=1, offset=1)
    assert page["has_more"] and page["next_offset"] == 2 and len(page["claims"]) == 1
    assert kg.get_entity("history", "Watt")["entity"] == "James Watt"  # alias
    assert kg.get_entity("history", "cotton gin")["claims"][0]["polarity"] == "uncertain"


def test_unknown_entity_suggests_close_names(kg):
    with pytest.raises(ToolFailure, match="Closest names: .*steam engine"):
        kg.get_entity("history", "engines of steam")
    with pytest.raises(ToolFailure, match="kg_search_entities"):
        kg.get_entity("history", "zzz")


def test_find_path_reports_steps_and_respects_extracted_only(kg):
    path = kg.find_path("history", "watt", "cities")
    assert path["found"] and path["path"] == ["James Watt", "steam engine", "railways", "cities"] and path["length"] == 3
    assert [s["claims"][0]["predicate"] for s in path["steps"]] == ["refined", "powered", "connected"]
    missing = kg.find_path("history", "James Watt", "Eli Whitney")
    assert not missing["found"] and "No connection" in missing["hint"]
    assert kg.find_path("history", "James Watt", "engine")["found"]
    only = kg.find_path("history", "James Watt", "engine", extracted_only=True)
    assert not only["found"] and "extracted_only=false" in only["hint"]


def test_search_claims_ranks_passage_matches_and_can_exclude_inferred(kg):
    found = kg.search_claims("history", "What powered the railways?")
    assert found["matched_entities"] == ["railways"]
    assert (found["claims"][0]["subject"], found["claims"][0]["predicate"]) == ("steam engine", "powered")
    everything = kg.search_claims("history", "steam engine", limit=10)
    assert any(c["kind"] == "inferred" for c in everything["claims"])
    assert all(c["kind"] == "extracted" for c in kg.search_claims("history", "steam engine", extracted_only=True)["claims"])
    assert kg.search_claims("history", "steam engine", limit=1)["count"] == 1
    nothing = kg.search_claims("history", "quantum chromodynamics")
    assert nothing["count"] == 0 and nothing["hint"]


def test_get_claim_returns_every_passage_with_its_location(kg):
    claim_id = kg.get_entity("history", "James Watt")["claims"][0]["id"]
    full = kg.get_claim("history", claim_id)
    assert full["passages"] == [{"document": "a.txt", "page": 1, "start": 0, "end": 44,
                                 "text": "James Watt refined the steam engine in 1769.", "status": "source-linked"}]
    assert "passage" not in full
    with pytest.raises(ToolFailure, match="No claim with id"):
        kg.get_claim("history", "claim_missing")


def test_long_passages_are_shortened_in_lists_but_not_in_get_claim(tmp_path):
    text = "Alice founded Acme " + "and kept building it " * 40 + "for years."
    doc = document_record("long.txt", text)
    workspace, _ = apply_document_update(empty_workspace("long"), [("long.txt", text)],
                                         [claim(doc, 0, "Alice", "founded", "Acme")])
    save_workspace(str(tmp_path / "long.json"), workspace)
    kg = Collections(str(tmp_path), CFG)
    short = kg.get_entity("long", "Alice")["claims"][0]
    assert len(short["passage"]) <= 301 and short["passage"].endswith("…")
    assert kg.get_claim("long", short["id"])["passages"][0]["text"] == doc["passages"][0]["text"]


def test_results_follow_changes_on_disk(graphs, kg):
    assert kg.overview("history")["extracted_claims"] == 4
    workspace = load_workspace(str(graphs / "history.json"))
    workspace["claims"] = workspace["claims"][:1]
    save_workspace(str(graphs / "history.json"), workspace)
    assert kg.overview("history")["extracted_claims"] == 1


# ----------------------------------------------------------------- write tools
def test_preview_document_makes_no_model_calls(kg, monkeypatch):
    fake = install(monkeypatch, Fake())
    added = kg.preview_document("history", "c.txt", "Ada Lovelace wrote the first program.")
    assert (added["change"], added["collection_exists"], added["model_requests_for_extraction"]) == ("added", True, 1)
    assert kg.preview_document("history", "a.txt", DOC_A)["change"] == "unchanged"
    changed = kg.preview_document("history", "a.txt", DOC_A + " More.")
    assert changed["change"] == "updated" and "replace=true" in changed["note"]
    assert kg.preview_document("brand-new", "c.txt", "Some text.")["collection_exists"] is False
    assert fake.calls == 0
    with pytest.raises(ToolFailure, match="empty"):
        kg.preview_document("history", "c.txt", "   ")
    with pytest.raises(ToolFailure, match="without slashes"):
        kg.preview_document("history", "../c.txt", "text")


def test_add_document_extends_a_collection_and_reports_what_changed(graphs, kg, monkeypatch):
    install(monkeypatch, Fake())
    seen = []
    result = kg.add_document("history", "c.txt", "Ada Lovelace wrote the first program.", progress=lambda d, t: seen.append((d, t)))
    assert (result["change"], result["created_collection"], result["new_claims"]) == ("added", False, 1)
    assert result["claims_now"] == 5 and result["run"]["chunks"] == 1 and seen == [(1, 1)]
    assert result["examples"][0]["subject"] == "Ada Lovelace" and result["examples"][0]["evidence"] == "source-linked"
    assert kg.get_entity("history", "ada lovelace")["claims"][0]["passage"] == "Ada Lovelace wrote the first program."
    assert (graphs / "history.html").exists()
    assert len(load_workspace(str(graphs / "history.json"))["documents"]) == 3


def test_add_document_is_a_no_op_for_identical_text_and_guards_replacement(kg, monkeypatch):
    fake = install(monkeypatch, Fake())
    assert kg.add_document("history", "a.txt", DOC_A)["change"] == "unchanged" and fake.calls == 0
    with pytest.raises(ToolFailure, match="replace=true"):
        kg.add_document("history", "b.txt", "The cotton gin was patented in 1794.")
    assert fake.calls == 0
    replaced = kg.add_document("history", "b.txt", "Ada Lovelace wrote the first program.", replace=True)
    assert (replaced["change"], replaced["new_claims"], replaced["removed_claims"]) == ("updated", 1, 1)
    with pytest.raises(ToolFailure, match="No entity named"):
        kg.get_entity("history", "Eli Whitney")


def test_add_document_can_create_a_collection(graphs, kg, monkeypatch):
    install(monkeypatch, Fake())
    result = kg.add_document("notes", "c.txt", "Ada Lovelace wrote the first program.")
    assert result["created_collection"] and result["entities_now"] == 2
    assert {c["name"] for c in kg.list_collections()["collections"]} == {"history", "notes"}
    with pytest.raises(ToolFailure, match="collection name may use"):
        kg.add_document("../escape", "c.txt", "Some text.")
    install(monkeypatch, Fake(triples=[]))
    with pytest.raises(ToolFailure, match="no claims"):
        kg.add_document("empty", "c.txt", "Nothing to see here.")
    assert not (graphs / "empty.json").exists()


def test_failed_extraction_writes_nothing(graphs, kg, monkeypatch):
    before = (graphs / "history.workspace.json").read_text(encoding="utf-8")
    install(monkeypatch, Fake(error=LLMError("endpoint unreachable")))
    with pytest.raises(ToolFailure, match="nothing was written.*endpoint unreachable"):
        kg.add_document("history", "c.txt", "Ada Lovelace wrote the first program.")
    assert (graphs / "history.workspace.json").read_text(encoding="utf-8") == before


def test_writing_needs_a_model_and_is_off_when_read_only(graphs):
    with pytest.raises(ToolFailure, match="--config"):
        Collections(str(graphs)).add_document("history", "c.txt", "Some text.")
    with pytest.raises(ToolFailure, match="--read-only"):
        Collections(str(graphs), CFG, read_only=True).add_document("history", "c.txt", "Some text.")
    assert Collections(str(graphs)).overview("history")["entities"] == 7  # reading needs no configuration


# ------------------------------------------------------- through the protocol
def run_client(collections, scenario):
    mcp = pytest.importorskip("mcp")

    async def main():
        async with mcp.Client(create_server(collections)) as client:
            return await scenario(client)

    return asyncio.run(main())


def test_server_lists_tools_with_schemas_and_hints(kg, graphs):
    async def scenario(client):
        return (await client.list_tools()).tools, client.instructions

    tools, instructions = run_client(kg, scenario)
    by_name = {t.name: t for t in tools}
    assert set(by_name) == {"kg_list_collections", "kg_get_overview", "kg_search_entities", "kg_get_entity",
                            "kg_search_claims", "kg_find_path", "kg_get_claim", "kg_preview_document", "kg_add_document",
                            "kg_suggest_merges", "kg_reject_claim", "kg_edit_claim", "kg_merge_entities"}
    assert all(t.annotations.read_only_hint for name, t in by_name.items() if name not in ("kg_add_document", "kg_reject_claim", "kg_edit_claim", "kg_merge_entities"))
    add = by_name["kg_add_document"]
    assert add.annotations.read_only_hint is False and add.annotations.open_world_hint is True
    assert set(add.input_schema["required"]) == {"collection", "name", "text"} and "ctx" not in add.input_schema["properties"]
    assert by_name["kg_search_entities"].input_schema["properties"]["limit"]["maximum"] == 50
    assert all(t.description and all(p.get("description") for p in t.input_schema["properties"].values()) for t in tools)
    assert "kg_list_collections" in instructions

    read_only_tools, _ = run_client(Collections(str(graphs), CFG, read_only=True), scenario)
    assert "kg_add_document" not in {t.name for t in read_only_tools}


def test_tools_return_structured_results_and_readable_errors(kg):
    async def scenario(client):
        ok = await client.call_tool("kg_find_path", {"collection": "history", "source": "watt", "target": "cities"})
        missing = await client.call_tool("kg_get_entity", {"collection": "history", "entity": "zzz"})
        invalid = await client.call_tool("kg_search_entities", {"collection": "history", "query": "x", "limit": 500})
        return ok, missing, invalid

    ok, missing, invalid = run_client(kg, scenario)
    assert not ok.is_error and ok.structured_content["path"][0] == "James Watt"
    assert json.loads(ok.content[0].text)["length"] == 3
    assert missing.is_error and "No entity named 'zzz'" in missing.content[0].text
    assert invalid.is_error


def test_add_document_through_the_protocol(kg, monkeypatch):
    install(monkeypatch, Fake())

    async def scenario(client):
        added = await client.call_tool("kg_add_document", {"collection": "history", "name": "c.txt",
                                                           "text": "Ada Lovelace wrote the first program."})
        refused = await client.call_tool("kg_add_document", {"collection": "history", "name": "c.txt", "text": "Changed."})
        return added, refused

    added, refused = run_client(kg, scenario)
    assert not added.is_error and added.structured_content["new_claims"] == 1
    assert refused.is_error and "replace=true" in refused.content[0].text


def test_check_describes_collections_and_tools_without_serving(graphs, kg, capsys):
    pytest.importorskip("mcp")
    from knowledge_graph.mcp_server import describe, main
    text = describe(kg, create_server(kg))
    assert "history: 7 entities, 5 claims, 2 documents" in text and "kg_add_document uses fake." in text
    main(["--graphs", str(graphs), "--config", str(graphs / "missing.toml"), "--check"])
    out = capsys.readouterr()
    assert "kg_add_document will ask for a configuration" in out.out and "no usable configuration" in out.err
    main(["--graphs", str(graphs), "--read-only", "--check"])
    assert "kg_add_document is off" in capsys.readouterr().out


def test_inferred_claims_that_were_checked_carry_their_passage(graphs, kg):
    path = str(graphs / "history.json")
    workspace = load_workspace(path)
    passage = workspace["claims"][1]["evidence"][0]
    workspace["inferred"].append({"subject": "James Watt", "predicate": "enabled", "object": "railways", "inferred": True,
                                  "method": "llm_hub", "evidence": [passage], "source": passage["text"]})
    save_workspace(path, workspace)
    claims = {c["predicate"]: c for c in kg.get_entity("history", "railways")["claims"]}
    assert claims["enabled"]["kind"] == "inferred" and claims["enabled"]["checked_against"] == "source passage"
    assert claims["enabled"]["passage"] == "Steam engines powered railways." and "evidence" not in claims["enabled"]
    assert kg.get_claim("history", claims["enabled"]["id"])["passages"][0]["document"] == "a.txt"
    unchecked = kg.get_entity("history", "engine")["claims"][0]
    assert unchecked["kind"] == "inferred" and "passage" not in unchecked and "checked_against" not in unchecked


# ------------------------------------------------------------- corrections
def test_a_claim_can_be_rejected_and_restored(graphs, kg):
    cid = kg.search_claims("history", "steam engine railways")["claims"][0]["id"]
    out = kg.reject_claim("history", cid)
    assert out["status"] == "rejected" and out["claim"]["id"] == cid
    assert cid not in {c["id"] for c in kg.search_claims("history", "steam engine railways")["claims"]}
    assert cid in load_workspace(str(graphs / "history.json"))["overrides"]["rejected"]
    assert kg.reject_claim("history", cid, restore=True)["status"] == "restored"
    assert cid in {c["id"] for c in kg.search_claims("history", "steam engine railways")["claims"]}
    with pytest.raises(ToolFailure, match="No claim with id"):
        kg.reject_claim("history", "nope")


def test_two_names_can_be_merged_and_the_merge_undone(graphs, kg):
    out = kg.merge_entities("history", "eli whitney", "James Watt")   # names are matched without regard to case
    assert (out["status"], out["source"], out["target"]) == ("merged", "Eli Whitney", "James Watt")
    assert kg.get_entity("history", "Eli Whitney")["entity"] == "James Watt"   # the old name is an alias now
    assert kg.merge_entities("history", "Eli Whitney", undo=True)["was_merged_into"] == "James Watt"
    assert kg.get_entity("history", "Eli Whitney")["entity"] == "Eli Whitney"
    with pytest.raises(ToolFailure, match="not merged"):
        kg.merge_entities("history", "Eli Whitney", undo=True)
    with pytest.raises(ToolFailure, match="same entity"):
        kg.merge_entities("history", "Watt", "James Watt")           # an alias of the target
    suggestions = kg.suggest_merges("history")
    assert suggestions["count"] == len(suggestions["suggestions"])


def test_corrections_are_refused_when_read_only(graphs):
    locked = Collections(str(graphs), CFG, read_only=True)
    cid = locked.search_claims("history", "steam engine")["claims"][0]["id"]
    with pytest.raises(ToolFailure, match="--read-only"):
        locked.reject_claim("history", cid)
    with pytest.raises(ToolFailure, match="--read-only"):
        locked.merge_entities("history", "Eli Whitney", "James Watt")


def test_files_are_read_only_from_the_folders_the_server_was_given(graphs, tmp_path_factory, monkeypatch):
    allowed, elsewhere = tmp_path_factory.mktemp("docs"), tmp_path_factory.mktemp("private")
    (allowed / "ada.txt").write_text("Ada Lovelace wrote the first program.")
    (elsewhere / "secret.txt").write_text("Do not read this.")
    (allowed / "link.txt").symlink_to(elsewhere / "secret.txt")
    with pytest.raises(ToolFailure, match="--allow-dir"):
        Collections(str(graphs), CFG).read_file(str(allowed / "ada.txt"))
    kg = Collections(str(graphs), CFG, allow_dirs=[str(allowed)])
    assert kg.read_file(str(allowed / "ada.txt")) == ("ada.txt", "Ada Lovelace wrote the first program.")
    for outside in (elsewhere / "secret.txt", allowed / ".." / elsewhere.name / "secret.txt", allowed / "link.txt"):
        with pytest.raises(ToolFailure, match="outside the folders"):
            kg.read_file(str(outside))
    with pytest.raises(ToolFailure, match="no file"):
        kg.read_file(str(allowed / "missing.txt"))
    assert kg.preview_file("history", str(allowed / "ada.txt"))["change"] == "added"
    monkeypatch.setattr(LLMClient, "from_config", classmethod(lambda cls, config: Fake()))
    added = kg.add_file("history", str(allowed / "ada.txt"))
    assert added["document"] == "ada.txt" and added["change"] == "added"


def test_the_tools_offered_follow_the_server_options(graphs, tmp_path):
    def names(collections):
        async def scenario(client):
            return {tool.name for tool in (await client.list_tools()).tools}
        return run_client(collections, scenario)

    plain = names(Collections(str(graphs), CFG))
    assert {"kg_reject_claim", "kg_edit_claim", "kg_merge_entities", "kg_suggest_merges", "kg_add_document"} <= plain
    assert not {"kg_add_file", "kg_preview_file"} & plain
    assert {"kg_add_file", "kg_preview_file"} <= names(Collections(str(graphs), CFG, allow_dirs=[str(tmp_path)]))
    locked = names(Collections(str(graphs), CFG, read_only=True, allow_dirs=[str(tmp_path)]))
    assert "kg_suggest_merges" in locked and "kg_preview_file" in locked
    assert not {"kg_reject_claim", "kg_edit_claim", "kg_merge_entities", "kg_add_document", "kg_add_file"} & locked


def test_stored_summaries_reach_agents_with_the_claims_they_cite(graphs, kg, monkeypatch):
    from knowledge_graph import summaries
    from knowledge_graph.summaries import store_summary, summarize
    monkeypatch.setattr(summaries, "MIN_CLAIMS", 2)  # the fixture is tiny
    from knowledge_graph.visualization import build_graph_data
    from knowledge_graph.workspace import load_workspace, projected_claims

    class Writer:
        model = "fake"

        def complete(self, user, system=None):
            return "Watt refined the steam engine [1], which powered the railways [2]."

    assert "summary" not in kg.get_entity("history", "steam engine")
    path = str(graphs / "history.json")
    workspace = load_workspace(path)
    data = build_graph_data(projected_claims(workspace), dates_as_values=True)
    store_summary(workspace, "entity", "steam engine", summarize(workspace, data, "entity", "steam engine", CFG, Writer()))
    theme = data["meta"]["communities"][0]["top"][0]
    store_summary(workspace, "theme", theme, summarize(workspace, data, "theme", theme, CFG, Writer()))
    save_workspace(path, workspace)

    entity = kg.get_entity("history", "steam engine")
    assert entity["summary"].startswith("Watt refined the steam engine [1]") and "summary_out_of_date" not in entity
    cited = kg.get_claim("history", entity["summary_cites"]["1"])
    assert cited["subject"] == "James Watt" and cited["object"] == "steam engine"
    assert "summary" not in kg.get_entity("history", "steam engine", offset=1)  # only with the first page
    assert any(t.get("summary", "").startswith("Watt refined") for t in kg.overview("history")["themes"])

    kg.reject_claim("history", entity["summary_cites"]["2"])
    entity = kg.get_entity("history", "steam engine")
    assert entity["summary_out_of_date"] is True and "2" not in entity["summary_cites"]


def test_claims_carry_the_passage_check_when_there_is_one(graphs, kg):
    from knowledge_graph.verification import check_claims
    from knowledge_graph.workspace import load_workspace

    class Doubter:
        model = "fake"

        def complete(self, user, system=None):
            n = user.count("\nClaim ") + user.startswith("Claim ") + 1
            return json.dumps({"results": [{"claim": i, "verdict": "unsupported" if i == 1 else "supported",
                                            "reason": "The passage does not say this." if i == 1 else ""} for i in range(1, n)]})

    path = str(graphs / "history.json")
    workspace = load_workspace(path)
    assert check_claims(workspace, CFG, Doubter())["checked"] == 4
    save_workspace(path, workspace)
    claims = kg.get_entity("history", "James Watt")["claims"]
    assert claims[0]["passage_check"] == "unsupported" and claims[0]["passage_check_reason"] == "The passage does not say this."
    assert kg.get_entity("history", "railways", extracted_only=True)["claims"][0]["passage_check"] == "supported"


def test_a_claim_can_be_edited_and_restored_by_an_agent(graphs, kg):
    claim = kg.get_entity("history", "James Watt")["claims"][0]
    edited = kg.edit_claim("history", claim["id"], {"predicate": "improved", "time": "1776"})
    assert edited["status"] == "edited" and edited["claim"]["predicate"] == "improved" and edited["claim"]["time"] == "1776"
    assert edited["was"] == {"predicate": "refined", "time": "1769"}
    shown = kg.get_entity("history", "James Watt")["claims"][0]
    assert shown["id"] == claim["id"] and shown["edited_from"] == {"predicate": "refined", "time": "1769"}
    assert kg.edit_claim("history", claim["id"], undo=True)["claim"]["predicate"] == "refined"
    with pytest.raises(ToolFailure, match="at least one"):
        kg.edit_claim("history", claim["id"], {})
    with pytest.raises(ToolFailure, match="No extracted claim"):
        kg.edit_claim("history", "claim_nope", {"predicate": "x"})
    with pytest.raises(ToolFailure, match="read-only"):
        Collections(str(graphs), CFG, read_only=True).edit_claim("history", claim["id"], {"predicate": "x"})
