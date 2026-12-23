"""Wave 3: taxonomy, singularization, LLM bridging and hub enrichment."""
from knowledge_graph import entity_standardization as es
from knowledge_graph.entity_standardization import (
    _infer_taxonomy,
    _singularize,
    infer_relationships,
    standardize_entities,
)


def T(s, p, o, **extra):
    return {"subject": s, "predicate": p, "object": o, **extra}


def inferred(result):
    return [t for t in result if t.get("inferred")]


# ---- taxonomy -------------------------------------------------------------- #
def test_taxonomy_links_specific_to_head_term():
    entities = {"quantum computing", "computing", "steam engine", "engine"}
    new = _infer_taxonomy(entities, [])
    pairs = {(t["subject"], t["predicate"], t["object"]) for t in new}
    assert ("quantum computing", "is a", "computing") in pairs
    assert ("steam engine", "is a", "engine") in pairs
    assert all(t["method"] == "taxonomy" for t in new)


def test_taxonomy_does_not_treat_prepositional_phrase_as_head():
    new = _infer_taxonomy({"developments in electronics", "electronics"}, [])
    assert [(t["subject"], t["predicate"], t["object"]) for t in new] == [
        ("developments in electronics", "involves", "electronics")]


def test_taxonomy_containment_uses_involves():
    new = _infer_taxonomy({"internet of things", "internet", "things"}, [])
    preds = {(t["predicate"], t["object"]) for t in new}
    # "of things" is a prepositional tail, so "things" is not treated as the head noun.
    assert preds == {("involves", "internet"), ("involves", "things")}


def test_taxonomy_ignores_a_head_that_follows_a_preposition_and_contained_parts_of_a_contained_name():
    entities = {"remains of marie curie", "marie curie", "curie", "the curie", "nobel prize in physics", "physics"}
    pairs = {(t["subject"], t["predicate"], t["object"]) for t in _infer_taxonomy(entities, [])}
    # "remains of marie curie" is not a kind of curie; it involves the person, and that is enough.
    # "the curie" is the same words as "curie" with an article, so nothing links them.
    assert pairs == {("remains of marie curie", "involves", "marie curie"), ("marie curie", "is a", "curie"),
                     ("nobel prize in physics", "involves", "physics")}
    people = [T("marie curie", "born in", "warsaw", subject_type="person")]
    typed = {(t["subject"], t["object"]) for t in _infer_taxonomy(entities, people)}
    assert ("marie curie", "curie") not in typed  # a person is not a kind of their surname
    family = [T("the curies", "includes", "pierre curie", subject_type="person"), T("petites curies", "nicknamed", "x-ray vans")]
    named = {(t["subject"], t["predicate"], t["object"]) for t in _infer_taxonomy({"petites curies", "the curies", "curies"}, family + [T("curies", "are", "family", subject_type="person")])}
    assert ("petites curies", "is a", "curies") not in named  # nothing is a kind of a person


def test_taxonomy_links_a_possessive_name_to_its_owner():
    entities = {"Marie Curie's laboratory notebooks", "Marie Curie", "Bibliothèque nationale de France", "Curie’s chair"}
    pairs = {(t["subject"], t["predicate"], t["object"]) for t in _infer_taxonomy(entities, [])}
    assert pairs == {("Marie Curie's laboratory notebooks", "involves", "Marie Curie")}


def test_taxonomy_does_not_link_a_name_to_a_place_or_date_inside_it():
    typed = [T("Chicago", "is in", "Illinois", subject_type="place", object_type="place"),
             T("Fermi", "built", "Chicago Pile-3", object_type="technology"),
             T("plutonium", "is", "element", subject_type="concept"), T("x", "made", "plutonium production", object_type="concept")]
    entities = {t[k] for t in typed for k in ("subject", "object")}
    pairs = {(t["subject"], t["object"]) for t in _infer_taxonomy(entities, typed)}
    assert ("Chicago Pile-3", "Chicago") not in pairs and ("plutonium production", "plutonium") in pairs


def test_taxonomy_never_invents_nodes_or_duplicates_pairs():
    triples = [T("quantum computing", "extends", "computing")]
    assert _infer_taxonomy({"quantum computing", "computing", "lonely term"}, triples) == []


def test_taxonomy_on_by_default_in_inference():
    triples = [T("quantum computing", "used in", "cryptography"), T("computing", "enabled", "internet")]
    cfg = {"inference": {"use_llm_for_inference": False}}
    new = inferred(infer_relationships(triples, cfg))
    assert [(t["subject"], t["object"], t["method"]) for t in new] == [("quantum computing", "computing", "taxonomy")]
    assert inferred(infer_relationships(triples, {"inference": {"use_llm_for_inference": False, "taxonomy": False}})) == []


def test_taxonomy_skips_people_places_and_organizations():
    triples = [T("nikola tesla", "founded", "tesla", subject_type="person", object_type="organization"),
               T("great britain", "led", "industrialization", subject_type="place"),
               T("quantum computing", "extends", "cryptography", subject_type="technology")]
    entities = {"nikola tesla", "tesla", "great britain", "britain", "quantum computing", "computing", "industrialization", "cryptography"}
    new = _infer_taxonomy(entities, triples)
    assert [(t["subject"], t["object"]) for t in new] == [("quantum computing", "computing")]


def test_taxonomy_respects_non_english_phrases_and_predicates():
    from knowledge_graph.entity_standardization import taxonomy_predicates
    # "entrega de granada" is not a kind of "granada": "de" ends the modifier phrase
    new = _infer_taxonomy({"entrega de granada", "granada", "palacio nazarí", "palacio"}, [], taxonomy_predicates("Spanish"),
                          head_first=True)
    assert [(t["subject"], t["predicate"], t["object"]) for t in new] == [
        ("entrega de granada", "incluye", "granada"), ("palacio nazarí", "es un", "palacio")]
    assert taxonomy_predicates("auto") == ("is a", "involves") and taxonomy_predicates("Deutsch") == ("ist ein", "umfasst")
    cfg = {"inference": {"use_llm_for_inference": False}, "extraction": {"language": "French"}}
    out = inferred(infer_relationships([T("moteur à vapeur", "alimente", "usines"), T("moteur", "est", "machine")], cfg))
    assert out and (out[0]["predicate"], out[0]["object"]) == ("est un", "moteur")  # head-first: a "moteur à vapeur" is a moteur


# ---- singularization ------------------------------------------------------- #
def test_singularize_rules():
    assert _singularize("factories") == "factory"
    assert _singularize("processes") == "process"
    assert _singularize("assistants") == "assistant"
    assert _singularize("physics") == "physics"
    assert _singularize("glass") == "glass"
    assert _singularize("bus") == "bus"
    assert _singularize("gas") == "gas"


def test_plural_variants_merge_only_when_both_exist():
    triples = [T("smart assistants", "use", "voice"), T("smart assistant", "made by", "amazon"),
               T("factories", "employed", "workers")]
    out = standardize_entities(triples, {"standardization": {}})
    names = {t["subject"] for t in out} | {t["object"] for t in out}
    assert len(names & {"smart assistants", "smart assistant"}) == 1
    assert "factories" in names  # no singular variant present, name untouched


# ---- LLM bridging & hub ---------------------------------------------------- #
class RecordingClient:
    def __init__(self, reply):
        self.reply = reply
        self.prompts = []

    def complete(self, user, system=None):
        self.prompts.append(user)
        return self.reply


def patch_client(monkeypatch, client):
    monkeypatch.setattr(es.LLMClient, "from_config", classmethod(lambda cls, cfg: client))


MAIN = [T("steam engine", "powered", "railways"), T("railways", "connected", "cities"),
        T("steam engine", "invented by", "watt"), T("cities", "grew", "fast")]
ISLAND1 = [T("internet", "developed by", "darpa")]
ISLAND2 = [T("assembly line", "pioneered by", "ford")]


def test_bridging_batches_components_and_tags_results(monkeypatch):
    client = RecordingClient('[{"subject": "internet", "predicate": "succeeded", "object": "railways"},'
                             ' {"subject": "assembly line", "predicate": "used in", "object": "cities"}]')
    patch_client(monkeypatch, client)
    cfg = {"inference": {"use_llm_for_inference": True, "llm_hub": False, "taxonomy": False,
                         "bridge_groups_per_call": 5}}
    new = inferred(infer_relationships(MAIN + ISLAND1 + ISLAND2, cfg))
    assert {t["method"] for t in new} == {"llm_bridge"}
    assert len(client.prompts) == 1  # both islands in one call
    prompt = client.prompts[0]
    assert "steam engine" in prompt and "Group 1" in prompt and "Group 2" in prompt
    assert "internet developed by darpa" in prompt  # island context included


def test_bridging_respects_per_call_and_component_limits(monkeypatch):
    client = RecordingClient("[]")
    patch_client(monkeypatch, client)
    cfg = {"inference": {"use_llm_for_inference": True, "llm_hub": False, "taxonomy": False,
                         "bridge_groups_per_call": 1, "max_bridge_components": 1}}
    infer_relationships(MAIN + ISLAND1 + ISLAND2, cfg)
    assert len(client.prompts) == 1  # only one component considered


def test_bridging_skipped_for_single_component(monkeypatch):
    client = RecordingClient("[]")
    patch_client(monkeypatch, client)
    infer_relationships(MAIN, {"inference": {"use_llm_for_inference": True, "llm_hub": False}})
    assert client.prompts == []


def test_hub_enrichment_filters_to_hub_entities_and_caps(monkeypatch):
    reply = ('[{"subject": "steam engine", "predicate": "preceded", "object": "cities"},'
             ' {"subject": "steam engine", "predicate": "invented", "object": "not an entity"},'
             ' {"subject": "railways", "predicate": "reached", "object": "watt"}]')
    client = RecordingClient(reply)
    patch_client(monkeypatch, client)
    cfg = {"inference": {"use_llm_for_inference": True, "llm_bridge": False, "taxonomy": False,
                         "hub_entities": 5, "hub_max_new": 1}}
    new = inferred(infer_relationships(MAIN, cfg))
    assert [(t["subject"], t["object"], t["method"]) for t in new] == [("steam engine", "cities", "llm_hub")]
    assert "Known relationships" in client.prompts[0] and "steam engine powered railways" in client.prompts[0]


def test_priority_order_llm_before_taxonomy(monkeypatch):
    # Hub proposes an edge for the same pair the taxonomy rule would create; the LLM edge wins.
    client = RecordingClient('[{"subject": "quantum computing", "predicate": "extends", "object": "computing"}]')
    patch_client(monkeypatch, client)
    triples = [T("quantum computing", "used in", "cryptography"), T("computing", "enabled", "internet"),
               T("cryptography", "protects", "internet")]
    cfg = {"inference": {"use_llm_for_inference": True, "llm_bridge": False, "hub_entities": 5}}
    new = inferred(infer_relationships(triples, cfg))
    assert [(t["predicate"], t["method"]) for t in new] == [("extends", "llm_hub")]


def _series(*names, types=None, predicate="is part of"):
    from knowledge_graph.entity_standardization import _infer_series
    triples = [T(n, "is mentioned with", "something", **({"subject_type": types[n]} if types and n in types else {})) for n in names]
    return [(t["subject"], t["predicate"], t["object"]) for t in _infer_series(set(names), triples, predicate)]


def test_a_numbered_name_is_part_of_the_program_it_is_named_after():
    assert _series("Apollo 11", "Apollo 13", "Apollo program", "Saturn V", "Apollo Guidance Computer") == [
        ("Apollo 11", "is part of", "Apollo program"), ("Apollo 13", "is part of", "Apollo program")]
    assert _series("Gemini 8", "Project Gemini") == [("Gemini 8", "is part of", "Project Gemini")]
    assert _series("Voyager 2", "the Voyager space program") == [("Voyager 2", "is part of", "the Voyager space program")]
    assert _series("Luna-9", "Luna programme") == [("Luna-9", "is part of", "Luna programme")]


def test_the_series_rule_works_in_the_detected_languages():
    for member, whole in (("Apollo 11", "Apollo-Programm"), ("Apollo 11", "programme Apollo"), ("Apolo 11", "programa Apolo"),
                          ("Apollo 11", "programma Apollo"), ("Apolo 11", "Projeto Apolo"), ("Apollo 11", "missions Apollo")):
        assert _series(member, whole) == [(member, "is part of", whole)], whole
    from knowledge_graph.entity_standardization import part_of_predicate
    assert part_of_predicate("Spanish") == "es parte de" and part_of_predicate("German") == "ist Teil von"
    assert part_of_predicate("auto") == part_of_predicate(None) == "is part of"


def test_the_series_rule_leaves_other_numbered_names_alone():
    assert _series("Apollo 11") == []                                                     # no program in the graph: none is invented
    assert _series("Phase 2", "building project", "Building 7", "Chicago Pile-1", "Chicago") == []
    assert _series("Elizabeth II", "Elizabeth project", types={"Elizabeth II": "person"}) == []
    assert _series("World War II", "World War I", "Manhattan Project") == []
    assert _series("Apollo 11", "Apollo program", "Apollo missions") and len(_series("Apollo 11", "Apollo program", "Apollo missions")) == 1


def test_series_links_come_first_and_respect_what_the_text_already_says():
    triples = [T("Apollo program", "was run by", "NASA"), T("Apollo 7", "was first crewed flight of", "Apollo program"),
               T("Apollo 16", "landed in", "Descartes Highlands"), T("Apollo 12", "landed near", "Surveyor 3")]
    new = inferred(infer_relationships(triples, {"inference": {"use_llm_for_inference": False}}))
    assert [(t["subject"], t["object"], t["method"]) for t in new] == [
        ("Apollo 12", "Apollo program", "taxonomy"), ("Apollo 16", "Apollo program", "taxonomy")]
    assert inferred(infer_relationships(triples, {"inference": {"use_llm_for_inference": False, "taxonomy": False}})) == []
