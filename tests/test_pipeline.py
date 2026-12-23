"""Wave 7: typed triples, provenance, parallel extraction, community naming."""
import json

import pytest

from knowledge_graph import main as m
from knowledge_graph.llm import LLMTruncatedError
from knowledge_graph.visualization import build_graph_data, entity_types

CFG = {"llm": {"model": "x", "base_url": "http://x", "concurrency": 3}, "chunking": {"chunk_size": 12, "overlap": 3},
       "standardization": {"enabled": False}, "inference": {"enabled": False}}


class FakeClient:
    def __init__(self, replies):
        self.replies = replies
        self.calls = 0

    def complete(self, user, system=None):
        self.calls += 1
        for key, reply in self.replies.items():
            if key in user:
                if isinstance(reply, Exception):
                    raise reply
                return reply
        return "[]"


def patch(monkeypatch, client):
    monkeypatch.setattr(m.LLMClient, "from_config", classmethod(lambda cls, cfg: client))


def test_normalize_triple_validates_types_and_attaches_source():
    chunk = "James Watt refined the steam engine. It changed factories."
    t = m.normalize_triple({"subject": " James Watt ", "predicate": "refined", "object": "steam engine",
                            "subject_type": "Person", "object_type": "gadget"}, chunk)
    # "gadget" is not a listed type, so the entity is typed as a plain concept rather than left untyped.
    assert t == {"subject": "James Watt", "predicate": "refined", "object": "steam engine", "subject_type": "person",
                 "object_type": "concept", "evidence_status": "unverified"}


def test_process_with_llm_keeps_types_and_drops_bad_items(monkeypatch):
    reply = json.dumps([{"subject": "a", "predicate": "p", "object": "b", "subject_type": "place", "object_type": "event"},
                        {"subject": "a", "predicate": "p"}, {"subject": 5, "predicate": "p", "object": "b"}])
    patch(monkeypatch, FakeClient({"```": reply}))
    with pytest.raises(m.LLMError, match="Triple 2"):
        m.process_with_llm(CFG, "a p b.")


def test_chunks_run_in_parallel_and_keep_order(monkeypatch):
    text = " ".join(f"Sentence {i} is here now." for i in range(1, 9))  # 40 words -> several chunks of <=12
    replies = {f"Sentence {i} is": json.dumps([{"subject": f"Sentence {i}", "predicate": "is", "object": "here"}]) for i in (1, 4, 7)}
    client = FakeClient(replies)
    patch(monkeypatch, client)
    out = m.process_text_in_chunks(CFG, text)
    assert client.calls >= 3
    chunks = [t["chunk"] for t in out]
    assert chunks == sorted(chunks)  # order preserved despite concurrency
    assert all(t["evidence_status"] == "unverified" for t in out)


def test_failed_chunk_aborts_unless_continue(monkeypatch):
    text = " ".join(f"Sentence {i} is here now." for i in range(1, 9))
    # "[P1] " ties the reply to the chunk whose first passage this is: later chunks show it only as context.
    client = FakeClient({"[P1] Sentence 1 is": LLMTruncatedError("cut off"),
                         "Sentence 4 is": json.dumps([{"subject": "s", "predicate": "p", "object": "o"}])})
    patch(monkeypatch, client)
    try:
        m.process_text_in_chunks(CFG, text)
        raise AssertionError("expected LLMError")
    except m.LLMError as e:
        assert "Chunk 1/" in str(e)
    out = m.process_text_in_chunks(CFG, text, continue_on_error=True)
    assert out and all(t["chunk"] != 1 for t in out)


def test_entity_types_majority_vote():
    triples = [{"subject": "watt", "predicate": "p", "object": "engine", "subject_type": "person", "object_type": "technology"},
               {"subject": "engine", "predicate": "p", "object": "x", "subject_type": "concept"},
               {"subject": "engine", "predicate": "p", "object": "y", "subject_type": "technology"},
               {"subject": "z", "predicate": "p", "object": "engine", "object_type": "bogus"}]
    assert entity_types(triples) == {"watt": "person", "engine": "technology"}


def test_graph_data_has_shapes_types_and_type_legend():
    triples = [{"subject": "watt", "predicate": "p", "object": "engine", "subject_type": "person", "object_type": "technology"},
               {"subject": "engine", "predicate": "q", "object": "mill"}]
    data = build_graph_data(triples, community_names={0: "Steam power"})
    by_id = {n["id"]: n for n in data["nodes"]}
    assert by_id["watt"]["shape"] == "diamond" and by_id["watt"]["type"] == "person"
    assert by_id["engine"]["shape"] == "hexagon"
    assert by_id["mill"]["shape"] == "dot" and "type" not in by_id["mill"]
    assert [t["type"] for t in data["meta"]["types"]] == ["person", "technology"]
    assert data["meta"]["communities"][0]["name"] == "Steam power"


def test_community_namer_parses_mapping(monkeypatch):
    patch(monkeypatch, FakeClient({"clusters": '{"1": "Steam power", "2": "  Labour  ", "x": "bad", "9": "out of range"}'}))
    namer = m.make_community_namer({"visualization": {"name_communities": True}})
    communities = [{"id": 0, "top": ["a", "b"]}, {"id": 1, "top": ["c"]}]
    assert namer(communities) == {0: "Steam power", 1: "Labour"}
    assert m.make_community_namer({"visualization": {"name_communities": False}}) is None
    assert namer([{"id": 0, "top": ["a"]}]) == {}  # a single community needs no name


def test_a_year_written_as_a_number_does_not_fail_the_chunk():
    from knowledge_graph.main import tidy_model_triples
    from knowledge_graph.workspace import validate_triples
    items = [{"subject": "Trinity test", "predicate": "took place in", "object": 1945, "time": 1945, "attribution": None},
             {"subject": "Gadget", "predicate": "yielded", "object": "21 kilotons", "time": 1945.5, "polarity": ""},
             {"subject": "a", "predicate": "b", "object": "c", "time": True}]
    tidy_model_triples(items)
    assert items[0] == {"subject": "Trinity test", "predicate": "took place in", "object": "1945", "time": "1945"}
    assert items[1]["time"] == "1945.5" and "polarity" not in items[1]
    validate_triples(items[:2])
    with pytest.raises(Exception, match="time must be a string"):   # a real mistake is still reported
        validate_triples(items[2:])


def test_later_chunks_are_given_the_sentences_before_them_as_context(monkeypatch):
    text = ("Ada Lovelace was an English mathematician. " + " ".join(f"Filler sentence number {i} goes here." for i in range(1, 7))
            + " She bequeathed him the heirlooms.")
    client = FakeClient({})
    patch(monkeypatch, client)
    prompts = []
    original = client.complete
    client.complete = lambda user, system=None, **kw: (prompts.append(user), original(user, system, **kw))[1]
    cfg = dict(CFG, chunking={"chunk_size": 14, "overlap": 0})
    m.process_text_in_chunks(cfg, text, continue_on_error=True)
    first = next(p for p in prompts if "[P1] Ada Lovelace was" in p)
    last = next(p for p in prompts if "She bequeathed him the heirlooms." in p.split("```")[1])
    assert "Context from the same document" not in first              # nothing comes before the first chunk
    assert 'The document begins: "Ada Lovelace was an English mathematician."' in last
    before = last.split("```")[0]
    assert "Just before the passages:" in before and "Filler sentence number" in before
    assert "Ada Lovelace was" not in last.split("```")[1]             # context is not among the passages that can be cited
    assert m.chunk_context([], batch=[]) == ""


def test_a_predicate_that_already_denies_is_not_also_marked_negative():
    base = {"subject": "error", "object": "statement", "source_ids": []}
    assert m.normalize_triple(dict(base, predicate="will not bubble out of", polarity="negative"), "")["polarity"] == "positive"
    assert m.normalize_triple(dict(base, predicate="doesn't leave", polarity="negative"), "")["polarity"] == "positive"
    assert m.normalize_triple(dict(base, predicate="bubbles out of", polarity="negative"), "")["polarity"] == "negative"
    assert m.normalize_triple(dict(base, predicate="is noted in", polarity="negative"), "")["polarity"] == "negative"
    for denied in ("has no", "no pudo entrar en", "n'a pas rejoint", "ne fut pas", "non fu", "não foi", "war kein"):
        assert m.normalize_triple(dict(base, predicate=denied, polarity="negative"), "")["polarity"] == "positive", denied
    assert m.normalize_triple(dict(base, predicate="began im Mai in", polarity="negative"), "")["polarity"] == "negative"


def test_a_year_the_text_does_not_mention_is_not_kept_as_a_date(monkeypatch):
    text = "Grace was admitted the next year. She graduated in 1928. The unit flew in 1965-66."
    claims = [("Grace", "was admitted to", "Vassar", "1929"), ("Grace", "graduated from", "Vassar", "1928"),
              ("unit", "flew in", "missions", "1966"), ("Grace", "sat", "exam", "the next year")]
    client = FakeClient({"Grace was admitted": json.dumps([
        {"subject": s, "predicate": p, "object": o, "time": when, "source_ids": ["P1"]} for s, p, o, when in claims])})
    patch(monkeypatch, client)
    out = m.process_with_llm(CFG, text)
    assert [t.get("time") for t in out] == [None, "1928", "1966", "the next year"]
    assert len(out) == 4  # only the date goes, never the claim
    shown = m.process_with_llm(CFG, text, context='The document begins: "Classes began in 1929."')
    assert shown[0]["time"] == "1929"  # the context was shown to the model, so its years count
