"""Suggest entities in a collection that are probably the same thing, for a person to confirm.

Collections keep names as extracted, so "Los Alamos laboratory" from one document and "Los Alamos
National Laboratory" from another stay apart until someone merges them. This module finds the
likely pairs. It never merges anything: a suggestion is accepted or refused in review, and a
refusal is remembered so the pair is not offered again.

No model is called. Candidates come from the names themselves and from the graph, and anything
:func:`knowledge_graph.entity_standardization.merge_conflict` would refuse is left out.
"""
from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from difflib import SequenceMatcher

from knowledge_graph.entity_standardization import _entity_types, _is_naming, merge_conflict
from knowledge_graph.workspace import projected_claims

# A leading word that picks out one of several: the "Second Industrial Revolution" is not the first.
_PICKS_ONE = {"first", "second", "third", "fourth", "fifth", "northern", "southern", "eastern", "western", "central",
              "north", "south", "east", "west", "upper", "lower", "new", "old", "other", "early", "late"}
_SKIP_WORDS = {"the", "a", "an", "of", "and", "in", "at", "for", "to", "on", "de", "la", "el", "los", "las", "del", "le", "les", "der", "die", "das"}
# A longer name that adds one of these is a different thing, not a fuller name:
# "Radium Institute in Warsaw" is not "Radium Institute"; "remains of Marie Curie" is not her.
_DIFFERENT_THING = {"in", "at", "of", "for", "from", "near", "by", "'s", "’s"}
# Words that can follow a name without changing what it names: "Clinton Engineer Works site".
_SAME_KIND = {"site", "laboratory", "lab", "project", "program", "programme", "company", "corporation", "inc",
              "ltd", "university", "institute", "committee", "agency", "department", "city", "river", "island"}


def _words(name):
    name = re.sub(r"\([^)]*\)", " ", name)  # "Aquarius (lunar module)" is named Aquarius
    plain = "".join(c for c in unicodedata.normalize("NFKD", name) if not unicodedata.combining(c))
    return [w for w in re.findall(r"[^\W_]+(?:['’]s)?", plain.casefold()) if w not in _SKIP_WORDS]


def _numbers(name):
    return sorted(re.findall(r"\d+", name))


def _close_spelling(wa, wb):
    """Same number of words, differing only by small spelling changes ("programme"/"program")."""
    if len(wa) != len(wb):
        return False
    for x, y in zip(wa, wb, strict=True):
        if x != y and (min(len(x), len(y)) < 5 or SequenceMatcher(None, x, y).ratio() < 0.8):
            return False
    return True


def separate_pairs(workspace):
    """Pairs a reviewer has said are different, as frozensets of two names."""
    return {frozenset(pair) for pair in workspace.get("overrides", {}).get("separate", []) if len(pair) == 2}


def suggest_merges(workspace, limit=30):
    """Likely duplicate entities, best first.

    Each suggestion is ``{"source", "target", "reason", "score", "shared"}``: merging would redirect
    ``source`` (the less connected name) to ``target``. ``shared`` lists up to three entities both
    are connected to, which is the quickest way for a reader to judge the pair.
    """
    triples = [t for t in projected_claims(workspace) if not t.get("inferred")]
    types = _entity_types(triples)
    degree, neighbours, related = defaultdict(int), defaultdict(set), defaultdict(list)
    for t in triples:
        s, o = t["subject"], t["object"]
        degree[s] += 1
        degree[o] += 1
        neighbours[s].add(o)
        neighbours[o].add(s)
        related[(s.casefold(), o.casefold())].append(t["predicate"])
    names = sorted(degree)
    refused = separate_pairs(workspace)
    words = {n: _words(n) for n in names}
    by_word = defaultdict(set)
    for name in names:
        for word in words[name]:
            if len(word) >= 3:
                by_word[word].add(name)

    def consider(a, b):
        if frozenset((a, b)) in refused or merge_conflict(a, b, types, related):
            return None
        wa, wb = words[a], words[b]
        if not wa or not wb:
            return None
        named = [p for p in related.get((a.casefold(), b.casefold()), []) + related.get((b.casefold(), a.casefold()), [])
                 if _is_naming(p)]
        kinds = {types.get(a), types.get(b)} - {None}
        if len(kinds) > 1 and not named:
            return None  # a person and a place with similar names are not duplicates
        shared = sorted((neighbours[a] & neighbours[b]) - {a, b}, key=lambda n: -degree[n])
        if named:
            reason, score = f'a claim says so: "{named[0]}"', 1.0
        elif _numbers(a) != _numbers(b):
            return None  # "Apollo 1" and "Apollo 11", "uranium" and "uranium-235"
        elif wa == wb or "".join(wa) == "".join(wb):
            reason, score = "same words", 0.95
        elif set(wa) < set(wb) or set(wb) < set(wa):
            longer, shorter = (b, a) if len(wb) > len(wa) else (a, b)
            wl, ws = words[longer], words[shorter]
            added = [w for w in re.findall(r"[^\W_]+|['’]s", longer.casefold()) if w not in ws]
            if "," in longer or any(w in _DIFFERENT_THING or w in _PICKS_ONE for w in added):
                return None
            if wl[:len(ws)] == ws and not all(w in _SAME_KIND for w in wl[len(ws):]):
                return None  # words added after the name change what it is: "Fat Man design"
            if len(ws) == 1 and not shared and "person" not in kinds:
                return None  # "workers" and "Black workers" with nothing in common
            reason, score = "one name is a shorter form of the other", 0.6 + 0.2 * len(ws) / len(wl)
        elif _close_spelling(wa, wb):
            reason, score = "very similar spelling", 0.8
        else:
            return None
        score = min(1.0, score + 0.05 * min(len(shared), 3))
        source, target = sorted((a, b), key=lambda n: (degree[n], len(n), n))
        return {"source": source, "target": target, "reason": reason, "score": round(score, 3), "shared": shared[:3]}

    seen, found = set(), []
    for group in by_word.values():
        if len(group) > 60:
            continue  # a word that common ("project", "university") says nothing by itself
        ordered = sorted(group)
        for i, a in enumerate(ordered):
            for b in ordered[i + 1:]:
                if (a, b) in seen:
                    continue
                seen.add((a, b))
                suggestion = consider(a, b)
                if suggestion:
                    found.append(suggestion)
    for (a, b), predicates in related.items():  # names linked only by a naming claim may share no word
        pair = tuple(sorted((a, b)))
        if any(_is_naming(p) for p in predicates):
            originals = [n for n in names if n.casefold() in pair]
            if len(originals) == 2 and tuple(sorted(originals)) not in seen:
                seen.add(tuple(sorted(originals)))
                suggestion = consider(*originals)
                if suggestion:
                    found.append(suggestion)
    found.sort(key=lambda s: (-s["score"], s["source"]))
    return found[:limit]
