
from knowledge_graph import entity_standardization as es
from knowledge_graph.entity_standardization import (
    _apply_transitive_inference,
    _identify_communities,
    _infer_relationships_by_lexical_similarity,
    infer_relationships,
)


def T(s, p, o, **extra):
    return {"subject": s, "predicate": p, "object": o, **extra}


def no_llm(**inference):
    cfg = {"inference": {"use_llm_for_inference": False}}
    cfg["inference"].update(inference)
    return cfg


def inferred(result):
    return [t for t in result if t.get("inferred")]


CHAIN = [T("manchester", "located in", "england"), T("england", "located in", "europe"),
         T("watt", "invented", "steam engine")]


def test_no_rules_by_default_means_no_inferred_edges():
    result = infer_relationships(CHAIN, no_llm())
    assert inferred(result) == []
    assert len(result) == 3


def test_transitive_keeps_predicate_and_records_via():
    result = infer_relationships(CHAIN, no_llm(apply_transitive=True))
    new = inferred(result)
    assert new == [{"subject": "manchester", "predicate": "located in", "object": "europe",
                    "inferred": True, "method": "transitive", "via": "england"}]


def test_transitive_only_for_transitive_predicate_families():
    triples = [T("watt", "invented", "steam engine"), T("steam engine", "powered", "trains")]
    assert inferred(infer_relationships(triples, no_llm(apply_transitive=True))) == []


def test_transitive_requires_same_family_on_both_hops():
    triples = [T("a", "part of", "b"), T("b", "located in", "c")]
    assert inferred(infer_relationships(triples, no_llm(apply_transitive=True))) == []


def test_transitive_can_be_limited_to_chosen_groups():
    cfg = no_llm(apply_transitive=True, transitive_predicate_groups=["is a"])
    assert inferred(infer_relationships(CHAIN, cfg)) == []


def test_transitive_skips_hub_intermediates():
    hub_edges = [T("x", "led to", "technology")] + [T("technology", "led to", f"thing{i}") for i in range(12)]
    degree = es._degrees(hub_edges)
    graph = {"x": {"technology"}, "technology": {f"thing{i}" for i in range(12)}}
    assert _apply_transitive_inference(hub_edges, graph, degree, {"transitive_max_hub_degree": 10}) == []
    loose = _apply_transitive_inference(hub_edges, graph, degree,
                                        {"transitive_max_hub_degree": 100, "transitive_max_per_subject": 3})
    assert len(loose) == 3  # per-subject cap


def test_transitive_never_duplicates_existing_pair():
    triples = CHAIN + [T("europe", "contains", "manchester")]
    assert inferred(infer_relationships(triples, no_llm(apply_transitive=True))) == []


def test_lexical_is_opt_in_and_ignores_stopwords_and_short_words():
    entities = {"steam engine", "steam power", "the revolution", "industrial revolution", "iron", "iron ore"}
    triples = [T("iron", "used in", "steam engine")]
    assert inferred(infer_relationships(triples + [T("a", "b", "c")], no_llm())) == []
    new = _infer_relationships_by_lexical_similarity(entities, triples)
    pairs = {(t["subject"], t["object"], t["predicate"]) for t in new}
    assert ("steam engine", "steam power", "related to") in pairs
    assert all("revolution" not in s and "revolution" not in o for s, o, _ in pairs)  # domain stop-word
    assert all("iron" not in (s, o) or "ore" in s + o for s, o, _ in pairs)  # 'iron' too short
    assert all(t["method"] == "lexical" for t in new)


def test_budget_caps_inferred_edges_relative_to_extracted():
    triples = [T(f"a{i}", "located in", f"b{i}") for i in range(4)] + \
              [T(f"b{i}", "located in", f"c{i}") for i in range(4)]
    result = infer_relationships(triples, no_llm(apply_transitive=True, max_inferred_ratio=0.25))
    assert len(inferred(result)) == 2  # 8 extracted * 0.25
    unlimited = infer_relationships(triples, no_llm(apply_transitive=True, max_inferred_ratio=10))
    assert len(inferred(unlimited)) == 4


def test_llm_results_take_priority_over_rules(monkeypatch):
    monkeypatch.setattr(es, "_infer_bridges_with_llm",
                        lambda *a, **k: [es._make_inferred("manchester", "trades with", "europe", "llm_bridge")])
    monkeypatch.setattr(es, "_infer_hub_relationships_with_llm", lambda *a, **k: [])
    monkeypatch.setattr(es, "_infer_within_community_relationships", lambda *a, **k: [])
    cfg = {"inference": {"use_llm_for_inference": True, "apply_transitive": True, "max_inferred_ratio": 1.0}}
    new = inferred(infer_relationships(CHAIN, cfg))
    # The LLM edge for the same pair wins; the transitive duplicate is dropped.
    assert [t["method"] for t in new] == ["llm_bridge"]


def test_llm_results_drop_self_loops_and_already_connected_pairs(monkeypatch):
    monkeypatch.setattr(es, "_infer_bridges_with_llm",
                        lambda *a, **k: [es._make_inferred("england", "part of", "europe", "llm_bridge"),
                                         es._make_inferred("europe", "same", "europe", "llm_bridge")])
    monkeypatch.setattr(es, "_infer_hub_relationships_with_llm", lambda *a, **k: [])
    monkeypatch.setattr(es, "_infer_within_community_relationships", lambda *a, **k: [])
    cfg = {"inference": {"use_llm_for_inference": True}}
    assert inferred(infer_relationships(CHAIN, cfg)) == []


def test_identify_communities_is_iterative_and_undirected():
    graph = {f"n{i}": {f"n{i+1}"} for i in range(5000)}  # would overflow a recursive DFS
    graph["island"] = {"rock"}
    comms = _identify_communities(graph)
    assert len(comms) == 2
    assert {"island", "rock"} in comms


def test_llm_inference_parses_and_tags(monkeypatch):
    class FakeClient:
        def __init__(self, *a, **k): pass
        def complete(self, user, system=None):
            return '[{"subject": "a", "predicate": "influenced deeply and lastingly", "object": "b"}, {"subject": "c", "predicate": "p", "object": "c"}]'
    monkeypatch.setattr(es.LLMClient, "from_config", classmethod(lambda cls, cfg: FakeClient()))
    out = es._llm_infer({}, "s", "u", "llm_within", "test")
    assert out == [{"subject": "a", "predicate": "influenced deeply and lastingly", "object": "b",
                    "inferred": True, "method": "llm_within"}]


def test_llm_inference_maps_names_case_insensitively_and_drops_unknown(monkeypatch):
    class FakeClient:
        def __init__(self, *a, **k): pass
        def complete(self, user, system=None):
            return ('[{"subject": "Isabel De Castilla", "predicate": "reinó en", "object": "castilla"},'
                    ' {"subject": "isabel de castilla", "predicate": "visitó", "object": "atlantis"}]')
    monkeypatch.setattr(es.LLMClient, "from_config", classmethod(lambda cls, cfg: FakeClient()))
    known = {"isabel de castilla": "isabel de castilla", "castilla": "castilla"}
    out = es._llm_infer({}, "s", "u", "llm_bridge", "test", known)
    assert out == [{"subject": "isabel de castilla", "predicate": "reinó en", "object": "castilla",
                    "inferred": True, "method": "llm_bridge"}]


def test_llm_inference_error_is_swallowed(monkeypatch, caplog):
    class Boom:
        def __init__(self, *a, **k): pass
        def complete(self, *a, **k): raise RuntimeError("down")
    monkeypatch.setattr(es.LLMClient, "from_config", classmethod(lambda cls, cfg: Boom()))
    with caplog.at_level("INFO", logger="knowledge_graph"):
        assert es._llm_infer({}, "s", "u", "llm_within", "test") == []
    assert "down" in caplog.text


def test_transitive_inference_never_drops_premise_qualifiers():
    for qualifier in ({'polarity': 'negative'}, {'polarity': 'uncertain'}, {'time': '1900'}, {'attribution': 'a disputed report'}):
        triples = [T('a', 'located in', 'b', **qualifier), T('b', 'located in', 'c')]
        result = _apply_transitive_inference(triples, {'a': {'b'}, 'b': {'c'}}, {}, {})
        assert result == []


def test_inference_context_retains_qualifiers():
    line = es._format_triples([T('a', 'founded', 'b', polarity='negative', time='1900', attribution='Author')], 1)
    assert 'negative' in line and '1900' in line and 'Author' in line


# --- Proposals from a model are checked against the source passages ------------------------------

def passage(pid, text):
    return {"id": pid, "text": text, "document": "doc.txt", "document_id": "doc_1", "start": 0, "end": len(text),
            "page": 1, "status": "source-linked"}


BIRTH = passage("p_birth", "Marie Curie was born in Warsaw.")
PRIZE = passage("p_prize", "Marie Curie and Henri Becquerel shared the 1903 Nobel Prize in Physics.")
DAUGHTER = passage("p_daughter", "Her daughter Irène assisted her during the war.")
SOURCED = [T("Marie Curie", "born in", "Warsaw", evidence=[BIRTH]),
           T("Marie Curie", "shared", "Nobel Prize in Physics", evidence=[PRIZE]),
           T("Henri Becquerel", "shared", "Nobel Prize in Physics", evidence=[PRIZE]),
           T("Irène", "assisted", "Marie Curie", evidence=[DAUGHTER]),
           T("radium", "glows in", "the dark")]  # a claim without a passage


class Checker:
    """Answers the support check; records what it was shown."""

    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def complete(self, user, system=None):
        self.prompts.append(user)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply(user) if callable(self.reply) else self.reply


def proposals(*items):
    return {"llm_hub": [es._make_inferred(s, p, o, "llm_hub") for s, p, o in items], "llm_bridge": [], "llm_within": [],
            "taxonomy": [es._make_inferred("Nobel Prize in Physics", "involves", "physics", "taxonomy")]}


def test_supported_proposals_keep_their_passage_and_the_rest_are_dropped(monkeypatch):
    checker = Checker('{"results": [{"claim": 1, "supported": true, "source_ids": ["P1"]},'
                      ' {"claim": 2, "supported": false, "source_ids": []},'
                      ' {"claim": 3, "supported": true, "source_ids": ["P9"]}]}')
    monkeypatch.setattr(es.LLMClient, "from_config", classmethod(lambda cls, cfg: checker))
    out = es.check_proposals(proposals(("Henri Becquerel", "shared prize with", "Marie Curie"),
                                       ("Henri Becquerel", "discovered", "radium"),
                                       ("Irène", "is daughter of", "Warsaw"),
                                       ("radium", "found in", "the dark"),
                                       ("Marie Curie", "is", "Henri Becquerel")), SOURCED, {})
    kept = out["llm_hub"]
    assert [(t["subject"], t["predicate"], t["object"]) for t in kept] == [("Henri Becquerel", "shared prize with", "Marie Curie")]
    assert kept[0]["evidence"] == [PRIZE] and kept[0]["evidence_status"] == "source-linked" and kept[0]["inferred"]
    assert kept[0]["source"] == PRIZE["text"]
    assert len(out["taxonomy"]) == 1  # rules are not checked
    # One request: the vague "is" proposal and the one with no passages were never sent.
    assert len(checker.prompts) == 1
    shown = checker.prompts[0]
    assert "1. Henri Becquerel | shared prize with | Marie Curie" in shown and "3. Irène | is daughter of | Warsaw" in shown
    assert "found in" not in shown and "| is |" not in shown and f"[P1] {PRIZE['text']}" in shown


def test_a_citation_must_be_one_of_the_passages_offered_for_that_claim(monkeypatch):
    # P1 is the prize passage (offered for claim 1); claim 2 is about Irène and Warsaw and was never shown it.
    def reply(user):
        assert "[P1]" in user and "[P2]" in user
        return '{"results": [{"claim": 2, "supported": true, "source_ids": ["P1"]}]}'
    monkeypatch.setattr(es.LLMClient, "from_config", classmethod(lambda cls, cfg: Checker(reply)))
    out = es.check_proposals(proposals(("Henri Becquerel", "won", "Nobel Prize in Physics"),
                                       ("Irène", "visited", "Warsaw")), SOURCED[:1] + SOURCED[2:4], {})
    assert out["llm_hub"] == []


def test_check_is_skipped_without_passages_or_when_switched_off_and_fails_closed(monkeypatch, caplog):
    def explode(cls, cfg):
        raise AssertionError("no model call expected")
    monkeypatch.setattr(es.LLMClient, "from_config", classmethod(explode))
    wanted = proposals(("Henri Becquerel", "discovered", "radium"))
    bare = [T(t["subject"], t["predicate"], t["object"]) for t in SOURCED]
    assert len(es.check_proposals(wanted, bare, {})["llm_hub"]) == 1          # nothing to check against
    assert len(es.check_proposals(wanted, SOURCED, {"inference": {"require_support": False}})["llm_hub"]) == 1

    monkeypatch.setattr(es.LLMClient, "from_config", classmethod(lambda cls, cfg: Checker(RuntimeError("down"))))
    asked = proposals(("Henri Becquerel", "met", "Marie Curie"))
    with caplog.at_level("ERROR", logger="knowledge_graph"):
        assert es.check_proposals(asked, SOURCED, {})["llm_hub"] == []       # unchecked is dropped, the run goes on
    assert "Error checking proposed relationships" in caplog.text


def test_inference_only_adds_model_proposals_the_sources_support(monkeypatch):
    monkeypatch.setattr(es, "_infer_bridges_with_llm", lambda *a, **k: [])
    monkeypatch.setattr(es, "_infer_within_community_relationships", lambda *a, **k: [])
    monkeypatch.setattr(es, "_infer_hub_relationships_with_llm", lambda *a, **k: [
        es._make_inferred("Henri Becquerel", "shared prize with", "Marie Curie", "llm_hub"),
        es._make_inferred("Henri Becquerel", "discovered", "radium", "llm_hub")])
    checker = Checker('{"results": [{"claim": 1, "supported": true, "source_ids": ["P1"]}]}')
    monkeypatch.setattr(es.LLMClient, "from_config", classmethod(lambda cls, cfg: checker))
    new = inferred(infer_relationships(SOURCED, {"inference": {"taxonomy": False}}))
    assert [(t["subject"], t["object"], t["method"]) for t in new] == [("Henri Becquerel", "Marie Curie", "llm_hub")]
    assert new[0]["evidence"][0]["id"] == "p_prize"


def test_a_cited_passage_must_concern_both_entities(monkeypatch):
    # The birth passage is offered for both claims (it is about Marie Curie), and the model cites it for both.
    reply = '{"results": [{"claim": 1, "supported": true, "source_ids": ["P1"]}, {"claim": 2, "supported": true, "source_ids": ["P1"]}]}'
    monkeypatch.setattr(es.LLMClient, "from_config", classmethod(lambda cls, cfg: Checker(reply)))
    much_later = dict(DAUGHTER, start=5000, end=5048)
    sourced = [T("Marie Curie", "born in", "Warsaw", evidence=[BIRTH]), T("Poland", "contains", "Warsaw", evidence=[BIRTH]),
               T("Irène", "assisted", "Paris hospitals", evidence=[much_later])]
    out = es.check_proposals(proposals(("Marie Curie", "born in", "Poland"), ("Marie Curie", "trained", "Irène")), sourced, {})
    # A claim about Poland cites the birth passage, so it concerns Poland. "Irène" is not in it,
    # no claim about her cites it, and she is first mentioned thousands of characters later.
    assert [(t["subject"], t["object"]) for t in out["llm_hub"]] == [("Marie Curie", "Poland")]


def test_a_passage_supports_a_claim_about_an_entity_named_in_the_sentence_before(monkeypatch):
    def at(pid, text, start):
        return dict(passage(pid, text), start=start, end=start + len(text))
    died = at("p_died", "Marie Curie died on 4 July 1934 at a sanatorium in Passy.", 0)
    notebooks = at("p_notebooks", "Her laboratory notebooks are stored at the Bibliothèque nationale de France.", 58)
    far = at("p_far", "Their laboratory was a converted shed.", 5000)
    sourced = [T("Marie Curie", "died at", "sanatorium in Passy", evidence=[died]),
               T("laboratory notebooks", "are stored at", "Bibliothèque nationale de France", evidence=[notebooks]),
               T("converted shed", "housed", "laboratory", evidence=[far])]
    # Every claim cites the first passage offered for it, which is about its subject.
    reply = '{"results": [{"claim": 1, "supported": true, "source_ids": ["P1"]}, {"claim": 2, "supported": true, "source_ids": ["P3"]}]}'
    monkeypatch.setattr(es.LLMClient, "from_config", classmethod(lambda cls, cfg: Checker(reply)))
    out = es.check_proposals(proposals(("laboratory notebooks", "belong to", "Marie Curie"),
                                       ("converted shed", "belonged to", "Marie Curie")), sourced, {})
    # "Her" in the notebooks passage reaches the sentence before; the shed passage is far from any mention of her.
    assert [(t["subject"], t["object"]) for t in out["llm_hub"]] == [("laboratory notebooks", "Marie Curie")]
    assert out["llm_hub"][0]["evidence"][0]["id"] == "p_notebooks"


# --- Isolated groups are linked from the passages they were extracted from ------------------------

def sentence(pid, start, text):
    return {**passage(pid, text), "start": start, "end": start + len(text)}


OPENING = sentence("s0", 0, "The Apollo program landed the first people on the Moon.")
GEMINI = sentence("s1", 60, "Project Gemini tested the docking that Apollo would depend on.")
TWELVE = sentence("s2", 130, "Apollo 12 landed near the Surveyor 3 probe.")
COFFEE = sentence("s3", 180, "Coffee is grown in Brazil.")
ISLANDS = [T("Apollo program", "landed people on", "Moon", evidence=[OPENING]),
           T("Project Gemini", "tested", "docking", evidence=[GEMINI]),
           T("Apollo program", "followed", "Project Gemini", evidence=[GEMINI]),
           T("Apollo 12", "landed near", "Surveyor 3", evidence=[TWELVE]),
           T("coffee", "grown in", "Brazil")]  # a group with no passage cannot be grounded


def grounded(reply, monkeypatch):
    model = Checker(reply)
    monkeypatch.setattr(es.LLMClient, "from_config", classmethod(lambda cls, cfg: model))
    graph = {}
    for t in ISLANDS:
        graph.setdefault(t["subject"], set()).add(t["object"])
    found, unlinked = es._infer_grounded_bridges(ISLANDS, _identify_communities(graph), es._degrees(ISLANDS), {})
    return found, unlinked, model


def test_an_isolated_group_is_linked_through_the_passages_that_name_both_ends(monkeypatch):
    found, unlinked, model = grounded(
        '[{"subject": "Apollo 12", "predicate": "was mission of", "object": "Apollo program", "source_ids": ["P1", "P3"]}]',
        monkeypatch)
    assert [(t["subject"], t["predicate"], t["object"], t["method"]) for t in found] == [
        ("Apollo 12", "was mission of", "Apollo program", "llm_bridge")]
    assert found[0]["evidence"] == [OPENING, TWELVE] and found[0]["inferred"] and found[0]["evidence_status"] == "source-linked"
    assert [sorted(g) for g in unlinked] == [["Brazil", "coffee"]]  # left for the name-only bridge
    shown = model.prompts[0]
    # The group's sentence, its neighbour and the document's opening are shown; the group with no passage is not.
    assert f"[P1] {OPENING['text']}" in shown and f"[P3] {TWELVE['text']}" in shown and "coffee" not in shown
    assert "entities: Apollo 12; Surveyor 3" in shown and "Apollo program" in shown.split("candidates:")[1]
    # The usual check then gives a second opinion, shown only the passages the proposal cited.
    for verdict, kept in (("true", found), ("false", [])):
        second = Checker('{"results": [{"claim": 1, "supported": ' + verdict + ', "source_ids": ["P1", "P2"]}]}')
        monkeypatch.setattr(es.LLMClient, "from_config", classmethod(lambda cls, cfg, second=second: second))
        checked = es.check_proposals({"llm_bridge": list(found), "llm_hub": [], "llm_within": []}, ISLANDS, {})
        assert checked["llm_bridge"] == kept
        assert f"[P1] {OPENING['text']}" in second.prompts[0] and GEMINI["text"] not in second.prompts[0]


def test_a_grounded_link_must_cite_passages_that_name_both_entities(monkeypatch):
    for reply in (
        # the cited sentence does not name the Apollo program, and "Apollo" alone is not enough
        '[{"subject": "Apollo 12", "predicate": "was mission of", "object": "Apollo program", "source_ids": ["P3"]}]',
        '[{"subject": "Apollo 12", "predicate": "was mission of", "object": "Apollo program", "source_ids": ["P9"]}]',
        '[{"subject": "Apollo 12", "predicate": "was mission of", "object": "Apollo program"}]',
        '[{"subject": "Apollo 12", "predicate": "related to", "object": "Apollo program", "source_ids": ["P1", "P3"]}]',
        '[{"subject": "Apollo 12", "predicate": "visited", "object": "Surveyor 3", "source_ids": ["P3"]}]',  # both in the group
        '[{"subject": "Apollo 12", "predicate": "orbited", "object": "Mars", "source_ids": ["P3"]}]',
        "not json", RuntimeError("down"),
    ):
        found, unlinked, _ = grounded(reply, monkeypatch)
        assert found == [] and len(unlinked) == 2
