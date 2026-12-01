#!/usr/bin/env python3
"""Score a generated graph against a hand-written answer key.

    python scripts/evaluate.py out/marie-curie.json data/eval/marie-curie.json

An answer key lists facts a careful reader would expect ("facts"), claims that would be wrong
("errors"), and pairs of facts whose subjects must be different entities ("distinct"). A fact
names its two ends by keywords and, optionally, words the relationship should contain:

    {"id": "born", "ends": [["marie curie", "maria"], ["warsaw"]], "says": ["born"]}

A claim matches when one of its entities (or an alias) contains a keyword from each end, in
either order, and the claim's wording contains one of the "says" words ("predicate_only": true
looks at the predicate alone; a keyword written "=name" must equal the entity name). Matching is by substring
and ignores case, so the key tolerates different phrasings but is not a proof of correctness:
it measures coverage of known facts and catches known mistakes. Read the claims before trusting
a new model on a new kind of text.
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))


def _names(triple, side):
    return [triple[side].casefold()] + [alias.casefold() for alias in triple.get(side + "_aliases", [])]


def _has(names, keywords):
    """A keyword matches by substring; a keyword written "=name" must equal the entity name."""
    for keyword in keywords:
        keyword = keyword.casefold()
        if keyword.startswith("="):
            if keyword[1:] in names:
                return True
        elif any(keyword in name for name in names):
            return True
    return False


def matches(triple, fact):
    """The side (0 or 1) of ``fact["ends"]`` that the triple's subject fills, or None if no match."""
    subject, obj = _names(triple, "subject"), _names(triple, "object")
    parts = [triple["predicate"]] if fact.get("predicate_only") else \
        [triple["predicate"], triple["subject"], triple["object"], str(triple.get("time", ""))]
    wording = " ".join(parts).casefold()
    if fact.get("says") and not any(word.casefold() in wording for word in fact["says"]):
        return None
    first, second = fact["ends"]
    if _has(subject, first) and _has(obj, second):
        return 0
    if _has(subject, second) and _has(obj, first):
        return 1
    return None


def evaluate(triples, key, include_inferred=False):
    """Coverage, known errors and entity mix-ups for a list of triples against an answer key."""
    claims = [t for t in triples if include_inferred or not t.get("inferred")]
    found, missing, where = [], [], {}
    for fact in key.get("facts", []):
        hit = next(((t, side) for t in claims if (side := matches(t, fact)) is not None), None)
        if hit:
            found.append(fact["id"])
            triple, side = hit
            where[fact["id"]] = (triple["subject"], triple["object"]) if side == 0 else (triple["object"], triple["subject"])
        else:
            missing.append(fact["id"])
    errors = [{"id": e["id"], "why": e.get("why", ""), "claim": [t["subject"], t["predicate"], t["object"]]}
              for e in key.get("errors", []) for t in claims if matches(t, e) is not None]
    merged = []
    for check in key.get("distinct", []):
        a, b = check["facts"]
        if a in where and b in where and where[a][check.get("end", 0)] == where[b][check.get("end", 0)]:
            merged.append({"id": check["id"], "why": check.get("why", ""), "entity": where[a][check.get("end", 0)]})
    total = len(key.get("facts", []))
    return {"claims": len(claims), "facts": total, "found": len(found), "coverage": round(len(found) / total, 3) if total else 0.0,
            "missing": missing, "errors": errors, "merged": merged}


def report(result, name=""):
    lines = [f"{name or 'Graph'}: {result['found']} of {result['facts']} expected facts found "
             f"({result['coverage']:.0%}) in {result['claims']} extracted claims; "
             f"{len(result['errors'])} known errors; {len(result['merged'])} entity mix-ups"]
    lines += [f"  wrong: {' | '.join(e['claim'])}  ({e['why']})" for e in result["errors"]]
    lines += [f"  mixed up: {m['entity']}  ({m['why']})" for m in result["merged"]]
    if result["missing"]:
        lines.append("  missing: " + ", ".join(result["missing"]))
    return "\n".join(lines)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2:
        print(__doc__)
        return 2
    *graphs, key_path = argv
    with open(key_path, encoding="utf-8") as f:
        key = json.load(f)
    for path in graphs:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        print(report(evaluate(data.get("triples", data) if isinstance(data, dict) else data, key), os.path.relpath(path)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
