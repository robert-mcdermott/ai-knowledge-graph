#!/usr/bin/env python3
"""Measure whether chat retrieval puts the answer in front of the model. No model is called.

    python scripts/evaluate_retrieval.py            # one line per collection, then the questions missed
    python scripts/evaluate_retrieval.py --budget 6000

For each question in ``data/eval/questions.json`` the facts chat would send are retrieved, and the
question counts as answerable when one of them (with its source passage) contains the expected words.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from knowledge_graph.config import DEFAULTS  # noqa: E402
from knowledge_graph.query import GraphChat  # noqa: E402


class _NoModel:
    def complete(self, user, system=None):
        return "[]"  # the entity-picking fallback finds nothing


def answered(facts, alternatives):
    """True when one fact contains every word of one alternative."""
    lines = [json.dumps(f, ensure_ascii=False).casefold() for f in facts]
    return any(all(word.casefold() in line for word in words) for words in alternatives for line in lines)


def evaluate(samples_dir=None, questions_path=None, **query):
    """``{collection: [(question, answerable, facts sent, claims in the graph, estimated tokens)]}``"""
    samples_dir = samples_dir or os.path.join(ROOT, "data", "samples")
    with open(questions_path or os.path.join(ROOT, "data", "eval", "questions.json"), encoding="utf-8") as f:
        questions = json.load(f)
    settings = dict(DEFAULTS["query"], **query)
    out = {}
    for name, items in questions.items():
        if not isinstance(items, list):
            continue
        with open(os.path.join(samples_dir, f"{name}.json"), encoding="utf-8") as f:
            triples = json.load(f)
        rows = []
        for item in items:
            context = GraphChat(triples, {"query": settings}, client=_NoModel())._prepare(item["q"])
            facts = [triples[i] for i in context["kept"]]
            rows.append((item["q"], answered(facts, item["answer"]), len(facts), len(triples), context["used"]))
        out[name] = rows
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--budget", type=int, help="max_context_tokens to test")
    parser.add_argument("--max-triples", type=int, help="max_triples to test")
    args = parser.parse_args()
    query = {k: v for k, v in (("max_context_tokens", args.budget), ("max_triples", args.max_triples)) if v}
    results = evaluate(**query)
    total = found = 0
    for name, rows in results.items():
        good = sum(r[1] for r in rows)
        total, found = total + len(rows), found + good
        print(f"{name:24} {good}/{len(rows)}   facts sent {sum(r[2] for r in rows) // len(rows)} of {rows[0][3]}, "
              f"about {sum(r[4] for r in rows) // len(rows)} tokens")
        for r in rows:
            if not r[1]:
                print(f"    missed: {r[0]}")
    print(f"TOTAL {found}/{total}")


if __name__ == "__main__":
    main()
