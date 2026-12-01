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


def test_reworded_claims_about_the_same_pair_are_merged_and_keep_all_evidence():
    from knowledge_graph.entity_standardization import merge_reworded_claims
    first = {"id": "p1", "text": "Pierre was appointed professor at the Sorbonne in 1904."}
    second = {"id": "p2", "text": "He was appointed professor in 1904."}
    triples = [
        dict(T("Pierre Curie", "was appointed professor at", "Sorbonne"), time="1904", evidence=[first]),
        dict(T("Pierre Curie", "appointed professor at", "Sorbonne"), time="1904", evidence=[second]),
        dict(T("Pierre Curie", "appointed professor at", "Sorbonne"), evidence=[second]),          # undated: joins the dated claim
        dict(T("Irène", "is the daughter of", "Marie Curie")), dict(T("Irène", "is daughter of", "Marie Curie")),
        # Not rewordings: a different pair, the opposite direction, a different date, a denial.
        dict(T("Academy", "awarded", "Marie Curie")), dict(T("Marie Curie", "was awarded", "Nobel Prize")),
        dict(T("Marie Curie", "visited", "Paris"), time="1891"), dict(T("Marie Curie", "has visited", "Paris"), time="1903"),
        dict(T("Hopper", "designed", "ENIAC"), polarity="negative"), dict(T("Hopper", "has designed", "ENIAC")),
    ]
    out = merge_reworded_claims(triples)
    said = [(t["subject"], t["predicate"], t["object"], t.get("time")) for t in out]
    assert said.count(("Pierre Curie", "appointed professor at", "Sorbonne", "1904")) == 1 and len([c for c in said if c[0] == "Pierre Curie"]) == 1
    merged = next(t for t in out if t["subject"] == "Pierre Curie")
    assert {e["id"] for e in merged["evidence"]} == {"p1", "p2"}
    assert len([c for c in said if c[0] == "Irène"]) == 1
    assert ("Academy", "awarded", "Marie Curie", None) in said and ("Marie Curie", "was awarded", "Nobel Prize", None) in said
    assert len([c for c in said if c[2] == "Paris"]) == 2 and len([c for c in said if c[0] == "Hopper"]) == 2
    assert merge_reworded_claims(out) is out  # nothing left to merge
    # The same wording with and without a date is one claim, dated.
    twice = merge_reworded_claims([dict(T("curie", "named after", "the Curies"), time="later"), T("curie", "named after", "the Curies")])
    assert [(t["predicate"], t.get("time")) for t in twice] == [("named after", "later")]


def test_one_statement_split_two_ways_between_predicate_and_object_is_one_claim():
    from knowledge_graph.entity_standardization import merge_split_claims
    crew = {"id": "p1", "text": "Frank Borman, Jim Lovell and William Anders became the first humans to leave Earth orbit."}
    later = {"id": "p2", "text": "The command module returned to Earth orbit."}
    trust = {"id": "p3", "text": "The Trust worked to buy up the world's known supplies of uranium and thorium."}
    triples = [
        dict(T("Frank Borman", "was one of", "first humans to leave Earth orbit"), evidence=[crew]),
        dict(T("Frank Borman", "was among first humans to leave", "Earth orbit"), evidence=[crew]),
        dict(T("command module", "returned to", "Earth orbit"), evidence=[later]),
        # Not the same statement: a different word, a denial.
        dict(T("Trust", "worked to buy up", "world's known supplies of uranium"), evidence=[trust]),
        dict(T("Trust", "worked to buy up", "world's known supplies of thorium"), evidence=[trust]),
        dict(T("Oak Ridge", "grew to", "about 75,000 residents"), evidence=[crew]),
        dict(T("Oak Ridge", "grew to", "75,000 residents"), evidence=[later]),
        dict(T("Hopper", "designed", "the first compiler"), evidence=[crew], polarity="negative"),
        dict(T("Hopper", "designed the first", "compiler"), evidence=[crew]),
    ]
    out = merge_split_claims(triples)
    said = [(t["subject"], t["predicate"], t["object"]) for t in out]
    # The object other claims use is kept, so no entity exists only as a longer phrase.
    assert [c for c in said if c[0] == "Frank Borman"] == [("Frank Borman", "was among first humans to leave", "Earth orbit")]
    assert len([c for c in said if c[0] == "Trust"]) == 2 and len([c for c in said if c[0] == "Hopper"]) == 2
    # From different passages only articles, auxiliaries and "about" before a number may differ.
    assert [c for c in said if c[0] == "Oak Ridge"] == [("Oak Ridge", "grew to", "75,000 residents")]
    apart = [dict(T("Borman", "was among", "the critics"), evidence=[crew]), dict(T("Borman", "was", "critics"), evidence=[later]),
             dict(T("Curie", "wrote about", "radium"), evidence=[crew]), dict(T("Curie", "wrote", "radium"), evidence=[later])]
    assert merge_split_claims(apart) is apart
    assert merge_split_claims(out) is out  # nothing left to merge
    # With nothing else to choose between them, the shorter object wins and both passages are kept.
    same = merge_split_claims([dict(T("Oak Ridge", "grew to", "about 75,000 residents"), evidence=[crew, later]),
                               dict(T("Oak Ridge", "grew to", "75,000 residents"), evidence=[later])])
    assert [(t["object"], {e["id"] for e in t["evidence"]}) for t in same] == [("75,000 residents", {"p1", "p2"})]


def test_predicates_are_lower_cased_except_for_names_inside_them():
    from knowledge_graph.entity_standardization import _tidy_pred, normalize_predicates
    assert _tidy_pred("Was  Born In") == "was born in" and _tidy_pred("INVENTED") == "invented"
    assert _tidy_pred("Offered Pierre Curie's chair to") == "offered Pierre Curie's chair to"
    assert _tidy_pred("NASA funded") == "NASA funded"
    triples = [T("a", "Was born in", "b"), T("c", "was born in", "d"), T("e", "was born in", "f")]
    normalize_predicates(triples)
    assert {t["predicate"] for t in triples} == {"was born in"}


def test_a_lone_surname_joins_the_only_person_who_has_it():
    triples = [P("J. Robert Oppenheimer", "directed", "Los Alamos", o_type="place"), P("Oppenheimer", "resigned in", "1945", o_type="date"),
               P("Marie Curie", "married", "Pierre Curie"), P("Curie", "toured", "United States", o_type="place"),
               P("Groves", "reported to", "Leslie R. Groves")]
    out = standardize_entities(triples, {"standardization": {}})
    claims = {(t["subject"], t["predicate"], t["object"]) for t in out}
    assert ("J. Robert Oppenheimer", "resigned in", "1945") in claims
    assert next(t for t in out if t["predicate"] == "resigned in")["subject_aliases"] == ["Oppenheimer"]
    assert ("Curie", "toured", "United States") in claims           # two Curies: it could be either
    assert ("Groves", "reported to", "Leslie R. Groves") in claims  # a claim relates them, so they stay apart


def test_a_naming_claim_is_dropped_when_its_name_is_merged_away(monkeypatch):
    from knowledge_graph import entity_standardization as es

    class Client:
        def complete(self, user, system=None):
            return '{"Los Alamos National Laboratory": ["Project Y"]}'
    monkeypatch.setattr(es.LLMClient, "from_config", classmethod(lambda cls, cfg: Client()))
    triples = [T("weapons laboratory", "was code-named", "Project Y"), T("Project Y", "opened in", "1943"),
               T("Los Alamos National Laboratory", "is in", "New Mexico")]
    out = standardize_entities(triples, {"standardization": {"use_llm_for_entities": True}, "llm": {}})
    claims = {(t["subject"], t["predicate"], t["object"]) for t in out}
    # The code name lives on as an alias; the sentence that only introduced it is gone.
    assert claims == {("Los Alamos National Laboratory", "opened in", "1943"), ("Los Alamos National Laboratory", "is in", "New Mexico")}
    assert next(t for t in out if t["predicate"] == "opened in")["subject_aliases"] == ["Project Y"]


def test_a_preposition_before_a_date_does_not_make_a_second_claim():
    from knowledge_graph.entity_standardization import merge_reworded_claims
    passage = {"id": "p1", "text": "The district was formally abolished on 15 August 1947."}
    merged = merge_reworded_claims([
        {"subject": "district", "predicate": "was formally abolished on", "object": "15 August 1947", "evidence": [passage]},
        {"subject": "district", "predicate": "was formally abolished", "object": "15 August 1947", "time": "15 August 1947", "evidence": [passage]},
        {"subject": "district", "predicate": "was abolished by", "object": "1947"},          # "by" changes the meaning
        {"subject": "district", "predicate": "was abolished", "object": "1947"},
        {"subject": "crew", "predicate": "trained at", "object": "Apollo 11"},               # not a date
        {"subject": "crew", "predicate": "trained", "object": "Apollo 11"},
    ])
    assert [(t["predicate"], t["object"]) for t in merged] == [
        ("was formally abolished on", "15 August 1947"), ("was abolished by", "1947"), ("was abolished", "1947"),
        ("trained at", "Apollo 11"), ("trained", "Apollo 11")]
    assert merged[0]["time"] == "15 August 1947"
