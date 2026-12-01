from knowledge_graph.entity_standardization import standardize_entities


def T(s, p, o):
    return {"subject": s, "predicate": p, "object": o, "chunk": 1}


def names(result):
    return {t["subject"] for t in result} | {t["object"] for t in result}


def test_case_and_stopword_variants_are_merged():
    triples = [T("The Steam Engine", "powered", "mills"), T("steam engine", "invented by", "watt"),
               T("Steam engine", "spread to", "europe")]
    out = standardize_entities(triples, {"standardization": {}})
    # One spelling survives: the stop-word variant is dropped and a capitalized form wins the tie.
    assert names(out) & {"The Steam Engine", "steam engine", "Steam engine"} == {"Steam engine"}


def test_original_casing_is_kept_and_the_most_used_spelling_wins():
    triples = [T("NASA", "launched", "Apollo 11"), T("nasa", "built", "Saturn V"), T("NASA", "trained", "astronauts"),
               T("Apollo 11", "landed on", "the Moon")]
    out = standardize_entities(triples, {"standardization": {}})
    assert {"NASA", "Apollo 11", "Saturn V", "astronauts"} <= names(out)
    assert "nasa" not in names(out)
    assert all("subject_aliases" not in t for t in out)  # a casing change is not an alias


def test_word_subset_merging_is_off_by_default():
    triples = [T("steam engine", "powered", "steam engine factories"),
               T("industrial cities", "grew during", "industrial revolution")]
    out = standardize_entities(triples, {"standardization": {}})
    assert len(out) == 2
    assert {"steam engine factories", "industrial cities", "industrial revolution"} <= names(out)


def test_word_subset_merging_can_be_enabled():
    triples = [T("steam engine", "powered", "steam engine factories"), T("mills", "used", "steam engine")]
    out = standardize_entities(triples, {"standardization": {"merge_word_subsets": True}})
    assert "steam engine factories" not in names(out)
    assert all(t["subject"] != t["object"] for t in out)  # self-loop removed


def test_extra_fields_and_long_predicates_are_preserved_or_trimmed():
    triples = [dict(T("a", "one two three four", "b"), source="s1")]
    out = standardize_entities(triples, {"standardization": {}})
    assert out[0]["predicate"] == "one two three four"
    assert out[0]["source"] == "s1" and out[0]["chunk"] == 1


def test_invalid_triples_are_dropped():
    out = standardize_entities([T("a", "p", "b"), {"subject": "x"}, "junk"], {"standardization": {}})
    assert len(out) == 1


def test_case_variants_introduced_by_llm_resolution_are_merged(monkeypatch):
    from knowledge_graph import entity_standardization as es

    class Client:
        def complete(self, user, system=None):
            return '{"Coffee Beans": ["beans"]}'  # the model picks a capitalised standard name
    monkeypatch.setattr(es.LLMClient, "from_config", classmethod(lambda cls, cfg: Client()))
    triples = [T("coffee beans", "come from", "cherries"), T("beans", "are", "seeds"), T("coffee beans", "are", "roasted")]
    out = standardize_entities(triples, {"standardization": {"use_llm_for_entities": True}, "llm": {}})
    names = {t["subject"] for t in out} | {t["object"] for t in out}
    assert len({n.lower() for n in names}) == len(names)  # no case duplicates
    assert "coffee beans" in names and "Coffee Beans" not in names  # the more frequent form wins


# --- Merges proposed by the model are checked before they rewrite anyone's claims -----------------

def P(s, p, o, s_type="person", o_type="person"):
    return dict(T(s, p, o), subject_type=s_type, object_type=o_type)


def test_merge_conflict_keeps_different_people_apart_but_allows_name_variants():
    from knowledge_graph.entity_standardization import merge_conflict
    people = {name: "person" for name in ("Marie Curie", "Pierre Curie", "Jacques Curie", "Bronisława", "Maria", "Curie",
                                          "Irène Joliot-Curie", "Frédéric Joliot-Curie", "Warren G. Harding")}
    for variant, standard in [("Jacques Curie", "Pierre Curie"), ("Bronisława", "Marie Curie"),
                              ("Frédéric Joliot-Curie", "Irène Joliot-Curie"), ("she", "Marie Curie")]:
        assert merge_conflict(variant, standard, people, {}), (variant, standard)
    for variant, standard in [("Maria", "Marie Curie"), ("Curie", "Marie Curie"), ("Mme Curie", "Marie Curie"),
                              ("marie curie", "Marie Curie"), ("Irène", "Irène Joliot-Curie"),
                              ("W. Harding", "Warren G. Harding"), ("President Warren G. Harding", "Warren G. Harding")]:
        assert merge_conflict(variant, standard, people, {}) is None, (variant, standard)
    # Names of things are not compared word by word ...
    assert merge_conflict("radium metal", "Radium", {"Radium": "technology"}, {}) is None
    assert merge_conflict("USA", "United States", {}, {}) is None
    # ... but two things that a claim relates are different things,
    assert merge_conflict("Radium Institute", "Radium", {}, {("radium institute", "radium"): ["studies"]})
    assert merge_conflict("Bronisława", "Marie Curie", people, {("bronisława", "marie curie"): ["is mother of"]})
    assert merge_conflict("polonium", "Poland", {}, {("polonium", "poland"): ["named after"]})
    # unless the claim itself says they are two names for one thing.
    for predicate in ("was born as", "is also known as", "adopted the name", "renamed to", "nicknamed", "is called"):
        assert merge_conflict("Maria Skłodowska", "Marie Curie", people,
                              {("marie curie", "maria skłodowska"): [predicate]}) is None, predicate
    mixed = {("marie curie", "maria skłodowska"): ["was born as", "wrote to"]}
    assert merge_conflict("Maria Skłodowska", "Marie Curie", people, mixed)


def test_a_group_that_would_merge_two_different_people_is_dropped_whole():
    from knowledge_graph.entity_standardization import safe_merges
    triples = [P("Pierre Curie", "married", "Marie Curie"), P("Jacques Curie", "is brother of", "Pierre Curie")]
    accepted, rejected = safe_merges({"Curie": ["Pierre Curie", "Jacques Curie"], "Marie Curie": ["Maria", "Marie"],
                                      "bad": "not a list", 7: ["x"]}, triples)
    assert accepted == {"Maria": "Marie Curie", "Marie": "Marie Curie"}
    assert {variant for variant, _, _ in rejected} == {"Pierre Curie", "Jacques Curie"}


def test_model_proposed_merge_of_relatives_does_not_move_their_claims(monkeypatch):
    from knowledge_graph import entity_standardization as es

    class Client:
        def complete(self, user, system=None):
            return '{"Marie Curie": ["Maria", "Bronisława"], "Pierre Curie": ["Jacques Curie"]}'
    monkeypatch.setattr(es.LLMClient, "from_config", classmethod(lambda cls, cfg: Client()))
    triples = [P("Maria", "moved to", "Paris", o_type="place"), P("Bronisława", "ran", "boarding school", o_type="organization"),
               P("Marie Curie", "met", "Pierre Curie"), P("Jacques Curie", "built", "electrometer", o_type="technology")]
    out = standardize_entities(triples, {"standardization": {"use_llm_for_entities": True}, "llm": {}})
    claims = {(t["subject"], t["predicate"], t["object"]) for t in out}
    assert ("Marie Curie", "moved to", "Paris") in claims  # a spelling variant is merged
    assert ("Bronisława", "ran", "boarding school") in claims and ("Jacques Curie", "built", "electrometer") in claims
