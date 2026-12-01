"""The answer-key scorer, and the committed Marie Curie sample measured with it."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import evaluate  # noqa: E402

KEY = {
    "facts": [{"id": "born", "ends": [["marie curie", "maria"], ["warsaw"]], "says": ["born"]},
              {"id": "mother", "ends": [["bronisława"], ["school"]]},
              {"id": "sister", "ends": [["bronisława"], ["institute"]], "says": ["director"]},
              {"id": "radium", "ends": [["curie"], ["=radium"]]}],
    "errors": [{"id": "ran", "ends": [["=marie curie"], ["school"]], "says": ["ran"], "predicate_only": True, "why": "her mother did"}],
    "distinct": [{"id": "two", "facts": ["mother", "sister"], "end": 0, "why": "two people"}],
}


def T(s, p, o, **extra):
    return {"subject": s, "predicate": p, "object": o, **extra}


def test_facts_match_in_either_direction_through_aliases_and_exact_names():
    triples = [T("Warsaw", "is birthplace of; born 1867", "Marie Curie"),             # reversed
               T("Bronisława (mother)", "ran", "boarding school"),
               T("Bronisława (sister)", "was first director of", "Radium Institute"),
               T("M. Curie", "isolated", "radium metal", subject_aliases=["Marie Curie"]),   # "radium metal" is not "=radium"
               T("Pierre Curie", "announced", "Radium", inferred=True)]                # inferred claims are not counted
    result = evaluate.evaluate(triples, KEY)
    assert result["found"] == 3 and result["missing"] == ["radium"] and result["coverage"] == 0.75
    assert result["errors"] == [] and result["merged"] == [] and result["claims"] == 4
    assert evaluate.evaluate(triples, KEY, include_inferred=True)["missing"] == []


def test_known_errors_and_merged_entities_are_reported():
    triples = [T("Marie Curie", "ran", "boarding school"), T("Bronisława", "funded", "boarding school"),
               T("Bronisława", "was first director of", "Radium Institute"),
               T("Marie Curie", "attended", "boarding school her mother ran")]   # "ran" is not in the predicate
    result = evaluate.evaluate(triples, KEY)
    assert [e["claim"] for e in result["errors"]] == [["Marie Curie", "ran", "boarding school"]]
    assert result["merged"] == [{"id": "two", "why": "two people", "entity": "Bronisława"}]
    text = evaluate.report(result, "run")
    assert "1 known errors" in text and "mixed up: Bronisława" in text and "missing: born, radium" in text


def test_the_committed_marie_curie_sample_meets_its_answer_key():
    with open(os.path.join(ROOT, "data", "eval", "marie-curie.json"), encoding="utf-8") as f:
        key = json.load(f)
    assert os.path.exists(os.path.join(ROOT, key["text"]))
    with open(os.path.join(ROOT, "data", "samples", "marie-curie.json"), encoding="utf-8") as f:
        result = evaluate.evaluate(json.load(f), key)
    assert result["coverage"] >= 0.9, result["missing"]
    assert result["errors"] == [] and result["merged"] == []
