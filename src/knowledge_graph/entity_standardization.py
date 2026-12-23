"""Entity standardization and relationship inference for knowledge graphs.

Two public entry points:

* :func:`standardize_entities` merges different surface forms of the same entity.
* :func:`infer_relationships` adds *inferred* triples. Every inferred triple carries
  ``inferred: True`` and a ``method``: ``llm_bridge`` (links an isolated component to
  the main graph), ``llm_hub`` (general-knowledge links between central entities),
  ``llm_within`` (lexically related pairs inside a component), ``taxonomy``
  (``quantum computing`` is a ``computing``), ``transitive`` (with the intermediate
  node in ``via``) or ``lexical``.

Inference is deliberately conservative. Rule-based methods are opt-in, the total
number of inferred edges is capped relative to the extracted ones, and a node pair
is never connected twice.
"""
from __future__ import annotations

import logging
import re
import unicodedata
from collections import Counter, defaultdict, deque
from difflib import SequenceMatcher

from knowledge_graph.llm import LLMClient, extract_json_from_text
from knowledge_graph.prompts import prompt_factory, system_prompt_for
from knowledge_graph.workspace import merge_claims

logger = logging.getLogger(__name__)

log = logging.getLogger("knowledge_graph.entity_standardization")

REQUIRED_KEYS = ("subject", "predicate", "object")

# Predicate families for which A -p-> B -p-> C reasonably implies A -p-> C.
# Keys are the canonical predicate written on the inferred edge.
TRANSITIVE_PREDICATE_GROUPS: dict[str, set[str]] = {
    "is a": {"is a", "is an", "is", "is type of", "type of", "subclass of", "kind of", "instance of"},
    "part of": {"part of", "component of", "belongs to", "member of", "included in", "contained in",
                "within"},
    "located in": {"located in", "in", "situated in", "based in", "city in", "country in", "region of"},
    "led to": {"led to", "leads to", "lead to", "resulted in", "results in", "caused", "causes",
               "enabled", "enables", "gave rise to", "paved way for", "contributed to", "drove",
               "fueled", "spurred", "triggered"},
}

INFERENCE_PRIORITY = ("series", "llm_bridge", "llm_hub", "llm_within", "taxonomy", "transitive", "lexical")

# Words that, when they immediately precede a candidate head noun, mean the phrase is
# not "<modifier> <head>" ("developments in electronics" is not a kind of electronics).
_PHRASE_BREAKERS = {
    # English
    "in", "of", "for", "on", "at", "to", "with", "by", "from", "and", "or", "the", "a", "an",
    # Spanish / Portuguese / Italian / French / German function words that end a modifier phrase
    "de", "del", "da", "do", "das", "dos", "la", "el", "los", "las", "en", "por", "para", "con", "y", "e", "o",
    "di", "della", "dello", "delle", "dei", "degli", "il", "lo", "gli", "le", "du", "des", "au", "aux", "et",
    "von", "vom", "der", "die", "den", "dem", "und", "für", "mit", "im", "am", "zu", "zum", "zur",
}

# Predicates written on taxonomy edges, per configured extraction language.
_TAXONOMY_PREDICATES = {
    "english": ("is a", "involves"),
    "spanish": ("es un", "incluye"), "español": ("es un", "incluye"),
    "portuguese": ("é um", "envolve"), "português": ("é um", "envolve"),
    "italian": ("è un", "coinvolge"), "italiano": ("è un", "coinvolge"),
    "french": ("est un", "implique"), "français": ("est un", "implique"),
    "german": ("ist ein", "umfasst"), "deutsch": ("ist ein", "umfasst"),
}


_HEAD_FIRST_LANGUAGES = {"spanish", "español", "portuguese", "português", "italian", "italiano", "french", "français"}


def taxonomy_predicates(language):
    key = (language or "auto").strip().lower()
    return _TAXONOMY_PREDICATES.get(key, _TAXONOMY_PREDICATES["english"])


def head_first(language):
    """True for languages where the head noun precedes its modifiers ("palacio nazarí")."""
    return (language or "auto").strip().lower() in _HEAD_FIRST_LANGUAGES

_PLURAL_EXCEPTIONS = {"physics", "economics", "politics", "mathematics", "ethics", "news", "series",
                      "species", "analysis", "crisis", "basis", "thesis", "bus", "gas", "plus", "status"}

_LEXICAL_STOPWORDS = {
    "about", "above", "after", "again", "against", "along", "among", "around", "because", "before",
    "being", "below", "between", "during", "early", "first", "great", "having", "later", "major",
    "modern", "other", "second", "several", "since", "their", "there", "these", "third", "those",
    "through", "under", "until", "where", "which", "while", "would", "years", "system", "systems",
    "process", "processes", "industry", "industries", "industrial", "revolution", "revolutions",
    "technology", "technologies", "development", "developments", "production",
}


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
def limit_predicate_length(predicate, max_words=3):
    """Enforce a maximum word limit on predicates (drops a trailing stop-word)."""
    words = predicate.split()
    if len(words) <= max_words:
        return predicate
    shortened = " ".join(words[:max_words])
    stop_words = {"a", "an", "the", "of", "with", "by", "to", "from", "in", "on", "for", "via"}
    if shortened.split()[-1].lower() in stop_words and len(words) > 1:
        shortened = " ".join(shortened.split()[:-1])
    return shortened


def _valid_triples(triples, context):
    valid, invalid = [], 0
    for triple in triples:
        if isinstance(triple, dict) and all(k in triple for k in REQUIRED_KEYS):
            valid.append(triple)
        else:
            invalid += 1
    if invalid:
        log.warning(f"filtered out {invalid} invalid triples missing required fields ({context})")
    return valid


def _pair_key(subject, obj):
    """Order-independent key so A→B and B→A count as the same connection."""
    return (subject, obj) if subject <= obj else (obj, subject)


def _norm_pred(predicate):
    return re.sub(r"\s+", " ", predicate.strip().lower())


def _tidy_pred(predicate):
    """A predicate as stored: single spaces, and lower-case unless a word carries a capital of its own.

    "Was Born In" and "was born in" become one wording, while a name inside a predicate keeps its
    capitals ("offered Pierre Curie's chair to"). A word counts as a name when the same predicate
    also has lower-case words, so a predicate written entirely in title case is lowered as a whole.
    """
    words = re.sub(r"\s+", " ", predicate.strip()).split(" ")
    if not any(w == w.lower() and any(c.isalpha() for c in w) for w in words[1:]):
        return " ".join(words).lower()
    return " ".join([words[0].lower() if words[0][1:] == words[0][1:].lower() else words[0], *words[1:]])


def _degrees(triples):
    degree = Counter()
    for t in triples:
        degree[t["subject"]] += 1
        degree[t["object"]] += 1
    return degree


def _make_inferred(subject, predicate, obj, method, **extra):
    triple = {"subject": subject, "predicate": predicate.strip(), "object": obj,
              "inferred": True, "method": method}
    triple.update(extra)
    return triple


# --------------------------------------------------------------------------- #
# Standardization
# --------------------------------------------------------------------------- #
def standardize_entities(triples, config):
    """Standardize entity names across all triples.

    Always merges forms that differ only by case, whitespace or stop-words
    ("The Steam Engine" / "steam engine"). Merging by shared words or word stems
    ("steam engine factories" → "steam engine") is aggressive and only runs when
    ``standardization.merge_word_subsets`` is true. LLM-based resolution runs when
    ``standardization.use_llm_for_entities`` is true.
    """
    if not triples:
        return triples

    log.info("Standardizing entity names across all triples...")
    std_cfg = config.get("standardization", {})
    valid_triples = _valid_triples(triples, "standardization")
    if not valid_triples:
        log.error("No valid triples found for entity standardization")
        return []

    all_entities = set()
    for triple in valid_triples:
        all_entities.add(triple["subject"].lower())
        all_entities.add(triple["object"].lower())

    counts = Counter()
    spellings = defaultdict(Counter)  # lower-case name -> how often each original spelling was used
    for triple in valid_triples:
        for side in ("subject", "object"):
            counts[triple[side].lower()] += 1
            spellings[triple[side].lower()][triple[side]] += 1

    def spelling(name):
        """Most used original casing of a lower-case name; a capitalized form wins a tie ("NASA", not "nasa")."""
        forms = spellings.get(name)
        return max(forms, key=lambda form: (forms[form], form != form.lower(), form)) if forms else name

    # Pass 1: exact match after lower-casing and stop-word removal.
    stopwords = {"the", "a", "an", "of", "and", "or", "in", "on", "at", "to", "for", "with", "by", "as"}

    def normalize_text(text):
        # Keep punctuation that distinguishes identities: C++, C#, x-ray, etc.
        words = [_singularize(w) for w in text.casefold().split() if w not in stopwords]
        return " ".join(words)

    groups = defaultdict(list)
    for entity in sorted(all_entities, key=lambda x: (-len(x), x)):
        normalized = normalize_text(entity)
        if normalized:
            groups[normalized].append(entity)

    types = {name.lower(): value for name, value in _entity_types(valid_triples).items()}
    guarded = defaultdict(list)
    for normalized, variants in groups.items():
        for variant in variants:
            guarded[(normalized, types.get(variant, ""))].append(variant)
    mapping = {}
    for variants in guarded.values():
        standard = sorted(variants, key=lambda v: (-counts[v], len(v)))[0]
        for variant in variants:
            mapping[variant] = standard
            if variant != standard:
                logger.debug("standardize (normalize): %r -> %r", variant, standard)

    # Pass 2 (opt-in): shared-word / shared-stem merging.
    if std_cfg.get("merge_word_subsets", False):
        for entity, standard in _word_subset_merges(set(mapping.values())).items():
            logger.debug("standardize (word subset): %r -> %r", entity, standard)
            mapping[entity] = standard
        # Re-point anything that mapped to a now-merged standard.
        for entity, standard in list(mapping.items()):
            while mapping.get(standard, standard) != standard:
                standard = mapping[standard]
            mapping[entity] = standard

    standardized = []
    for triple in valid_triples:
        new_triple = dict(triple)
        for side in ("subject", "object"):
            lowered = triple[side].lower()
            new_triple[side] = spelling(mapping.get(lowered, lowered))
            if new_triple[side].lower() != lowered:  # a different name, not just a different casing
                new_triple[side + "_aliases"] = sorted(set(triple.get(side + "_aliases", [])) | {triple[side]})
        new_triple.setdefault("chunk", 0)
        standardized.append(new_triple)

    if std_cfg.get("use_llm_for_entities", False):
        standardized = _resolve_entities_with_llm(standardized, config)
        _merge_case_variants(standardized)
    _merge_lone_surnames(standardized)

    filtered = [t for t in standardized if t["subject"] != t["object"]]
    if len(filtered) < len(standardized):
        log.info(f"Removed {len(standardized) - len(filtered)} self-referencing triples")
    normalize_predicates(filtered)
    filtered = merge_split_claims(merge_reworded_claims(filtered))

    log.info(f"Standardized {len(all_entities)} entities into {len(set(mapping.values()))} standard forms")
    return filtered


def normalize_predicates(triples):
    """Canonicalize predicates in place: case/whitespace, and merge tense variants
    that differ only by a trailing "s" on the verb ("involve" / "involves") when both occur,
    keeping the more frequent form."""
    counts = Counter()
    for t in triples:
        t["predicate"] = _tidy_pred(t["predicate"])
        counts[t["predicate"]] += 1

    def key(pred):
        words = pred.lower().split()
        if not words:
            return pred
        first = words[0]
        if first.endswith("ies") and len(first) > 4:
            first = first[:-3] + "y"
        elif first.endswith(("ses", "xes", "ches", "shes")):
            first = first[:-2]
        elif first.endswith("s") and not first.endswith("ss") and len(first) > 3:
            first = first[:-1]
        return " ".join([first] + words[1:])

    groups = defaultdict(list)
    for pred in counts:
        groups[key(pred)].append(pred)
    canonical = {}
    merged = 0
    for variants in groups.values():
        best = max(variants, key=lambda v: (counts[v], -len(v), v))
        for v in variants:
            canonical[v] = best
            if v != best:
                merged += 1
    if merged:
        for t in triples:
            t["predicate"] = canonical[t["predicate"]]
        log.info(f"Merged {merged} predicate variants (e.g. tense forms)")
    return triples


_FILLER_WORDS = {"is", "are", "was", "were", "be", "been", "being", "has", "have", "had", "a", "an", "the", "jointly", "also"}


_DATE_PREPOSITIONS = {"on", "in", "at", "during", "en", "el"}
_DATE_OBJECT = re.compile(r"^(?:\D{0,24})?(?:\d{1,2}\D{1,14})?(?:1\d{3}|20\d{2})$")


def merge_reworded_claims(triples):
    """Merge claims about the same pair of entities that say the same thing in slightly different words.

    Overlapping chunks often yield "was appointed professor at" and "appointed professor at", or
    "is the daughter of" and "is daughter of", for one subject and object. Predicates that are equal
    once auxiliaries and articles are removed are merged, but only for the same ordered pair, the
    same polarity and a compatible time: "awarded" and "was awarded" between different pairs mean
    opposite things and are left alone. The most used wording is kept (the longer one on a tie) and
    the evidence of all of them is combined.
    """
    def key(t):
        words = [w for w in _norm_pred(t["predicate"]).split() if w not in _FILLER_WORDS]
        # Before a date the preposition belongs to the date: "was abolished on | 15 August 1947" and
        # "was abolished | 15 August 1947" are one statement. "by", "until" and "since" are not dropped.
        if len(words) > 1 and words[-1] in _DATE_PREPOSITIONS and (t.get("object_type") == "date" or _DATE_OBJECT.search(t["object"])):
            words = words[:-1]
        return (t["subject"], t["object"], t.get("polarity", "positive") or "positive", bool(t.get("inferred")),
                (t.get("attribution") or "").casefold(), " ".join(words) or _norm_pred(t["predicate"]))

    usage = Counter(_norm_pred(t["predicate"]) for t in triples)
    groups = defaultdict(list)
    for t in triples:
        groups[key(t)].append(t)
    result, merged = [], 0
    for members in groups.values():
        by_time = defaultdict(list)
        for t in members:
            by_time[(t.get("time") or "").casefold()].append(t)
        # Claims without a date join the dated ones only when there is a single date to join.
        dated = [k for k in by_time if k]
        if "" in by_time and len(dated) == 1:
            by_time[dated[0]].extend(by_time.pop(""))
        for same in by_time.values():
            wordings = {(_norm_pred(t["predicate"]), t.get("time") or "") for t in same}
            if len(wordings) > 1:
                best = max((t["predicate"] for t in same), key=lambda p: (usage[_norm_pred(p)], len(p), p))
                time = next((t["time"] for t in same if t.get("time")), None)
                merged += len(wordings) - 1
                same = [dict(t, predicate=best, **({"time": time} if time else {})) for t in same]
            result.extend(same)
    if merged:
        log.info(f"Merged {merged} claims that repeated another claim in different words")
        return merge_claims(result)
    return triples


# Words that may fall on either side of the split between a predicate and its object, or be dropped,
# without changing what is said: "was one of | first humans" and "was among first humans to leave |".
_ROUGHLY = {"about", "around", "approximately", "roughly", "nearly", "some"}
_SPLIT_FILLERS = _FILLER_WORDS | _ROUGHLY | {"one", "of", "among", "yet"}


def merge_split_claims(triples):
    """Merge claims that say the same thing but divide it differently between predicate and object.

    Two chunks that overlap can read one sentence as "Frank Borman | was one of | first humans to
    leave Earth orbit" and as "Frank Borman | was among first humans to leave | Earth orbit". That
    draws the same statement twice and adds an entity that is only a longer phrase. Claims are
    merged when they have the same subject, cite the same passage, and their predicate and object
    read as the same words in the same order once auxiliaries and articles are removed. A different
    word anywhere ("supplies of uranium" / "supplies of thorium") keeps them apart. The claim whose
    object is used more elsewhere is kept (the shorter object on a tie), with the evidence of both.

    Claims from different passages are merged only on a stricter reading, where nothing but
    auxiliaries, articles and "about" before a number is ignored: "grew to | about 75,000 residents"
    and "grew to | 75,000 residents" are one claim, while "was among | the critics" and
    "was | the critics" need a shared passage.
    """
    def strict(t):
        found = re.findall(r"[^\W_]+", unicodedata.normalize("NFKD", f"{t['predicate']} {t['object']}").casefold())
        return tuple(w for i, w in enumerate(found) if w not in _FILLER_WORDS and not (
            w in _ROUGHLY and i + 1 < len(found) and found[i + 1][0].isdigit()))

    def words(t):
        text = unicodedata.normalize("NFKD", f"{t['predicate']} {t['object']}").casefold()
        return tuple(w for w in re.findall(r"[^\W_]+", text) if w not in _SPLIT_FILLERS)

    def passages(t):
        return {e.get("id") or e.get("text") for e in t.get("evidence") or [] if isinstance(e, dict)} - {None, ""}

    groups = defaultdict(list)
    for t in triples:
        if not t.get("inferred"):
            groups[(t["subject"], t.get("polarity", "positive") or "positive",
                    (t.get("attribution") or "").casefold(), words(t))].append(t)
    uses = Counter()
    for t in triples:
        uses[t["subject"]] += 1
        uses[t["object"]] += 1
    replace = {}
    for key, members in groups.items():
        if not key[3] or len({t["object"] for t in members}) < 2:
            continue
        own = Counter(t["object"] for t in members)
        ranked = sorted(members, key=lambda t: (-(uses[t["object"]] - own[t["object"]]), len(t["object"]), t["object"]))
        best = ranked[0]
        for t in ranked[1:]:
            times = {(x.get("time") or "").casefold() for x in (best, t)} - {""}
            if t["object"] != best["object"] and len(times) < 2 and (passages(t) & passages(best) or strict(t) == strict(best)):
                replace[id(t)] = best
    if not replace:
        return triples
    result = []
    for t in triples:
        best = replace.get(id(t))
        if best is None:
            result.append(t)
        else:
            log.debug(f"Same claim, split differently: {t['subject']} | {t['predicate']} | {t['object']} -> {best['predicate']} | {best['object']}")
            kept = {k: v for k, v in t.items() if k not in ("object_type", "object_aliases")}
            for field in ("object_type", "object_aliases"):
                if field in best:
                    kept[field] = best[field]
            result.append(dict(kept, predicate=best["predicate"], object=best["object"]))
    log.info(f"Merged {len(replace)} claims that split the same statement differently")
    return merge_claims(result)


def _singularize(word):
    """Cheap English singularization used only to *group* variants ("factories"/"factory")."""
    if len(word) <= 3 or word in _PLURAL_EXCEPTIONS or word.endswith(("ss", "us", "is")):
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("sses", "xes", "ches", "shes", "zes")):
        return word[:-2]
    if word.endswith("s"):
        return word[:-1]
    return word


def _merge_case_variants(triples):
    """After LLM resolution, names that differ only by case are merged into the most frequent form."""
    counts = Counter()
    for t in triples:
        counts[t["subject"]] += 1
        counts[t["object"]] += 1
    by_lower = defaultdict(list)
    for name in counts:
        by_lower[name.lower()].append(name)
    canonical = {}
    for variants in by_lower.values():
        if len(variants) > 1:
            best = max(variants, key=lambda v: (counts[v], v != v.lower(), v))
            for v in variants:
                canonical[v] = best
    if canonical:
        for t in triples:
            for side in ("subject", "object"):
                old = t[side]
                t[side] = canonical.get(old, old)
                if old != t[side]:
                    t[side + "_aliases"] = sorted(set(t.get(side + "_aliases", [])) | {old})
        log.info(f"Merged {len(canonical) - len(set(canonical.values()))} case variants of entity names")
    return triples


def _merge_lone_surnames(triples):
    """Merge a person named by surname alone into the one person in the graph who has that surname.

    "Oppenheimer" joins "J. Robert Oppenheimer" when no other person's name ends in Oppenheimer.
    "Curie" is left alone when the graph has Marie, Pierre and Ève Curie, because it could be any
    of them. Only names typed as a person (or untyped) are considered on either side.
    """
    types = _entity_types(triples)
    names = {t[side] for t in triples for side in ("subject", "object")}
    people = [n for n in names if types.get(n) in ("person", None)]
    by_surname = defaultdict(list)
    for name in people:
        tokens = _name_tokens(name)
        if len(name.split()) >= 2 and tokens and types.get(name) == "person" and "(" not in name:
            by_surname[name.split()[-1].casefold()].append(name)
    mapping = {}
    for name in people:
        owners = by_surname.get(name.casefold(), []) if len(name.split()) == 1 else []
        if len(owners) == 1 and (owners[0], name) not in mapping.items():
            mapping[name] = owners[0]
    related = {(t["subject"], t["object"]) for t in triples} | {(t["object"], t["subject"]) for t in triples}
    mapping = {short: full for short, full in mapping.items() if (short, full) not in related}
    for t in triples:
        for side in ("subject", "object"):
            if t[side] in mapping:
                t[side + "_aliases"] = sorted(set(t.get(side + "_aliases", [])) | {t[side]})
                t[side] = mapping[t[side]]
    if mapping:
        log.info(f"Merged {len(mapping)} people named by surname alone into their full names")
    return mapping


def _word_subset_merges(standard_forms):
    """Aggressive merges: one name's words are a subset of another's, or they share word stems."""
    merges = {}
    sorted_standards = sorted(standard_forms, key=len)
    for i, entity1 in enumerate(sorted_standards):
        e1_words = set(entity1.split())
        for entity2 in sorted_standards[i + 1:]:
            e2_words = set(entity2.split())
            if e1_words and e1_words.issubset(e2_words):
                merges[entity2] = entity1
            elif e2_words and e2_words.issubset(e1_words):
                merges[entity1] = entity2
            else:
                stems1 = {w[:4] for w in e1_words if len(w) > 4}
                stems2 = {w[:4] for w in e2_words if len(w) > 4}
                shared = stems1 & stems2
                if shared and len(shared) / max(len(stems1), len(stems2)) > 0.5:
                    if len(entity1) <= len(entity2):
                        merges[entity2] = entity1
                    else:
                        merges[entity1] = entity2
    return merges


_PERSON_TITLES = {"dr", "mr", "mrs", "ms", "miss", "mme", "madame", "sir", "dame", "lord", "lady", "prof", "professor",
                  "president", "king", "queen", "saint", "st", "the"}
PRONOUNS = {"i", "we", "you", "he", "she", "it", "they", "him", "her", "them", "his", "hers", "its", "their", "theirs",
            "this", "that", "these", "those", "who", "which"}


def _name_tokens(name):
    """Comparable words of a personal name: lower-case, punctuation and titles removed, hyphenated parts split."""
    tokens = []
    for word in re.split(r"[\s,]+", name.casefold()):
        word = word.strip(".'\"()")
        if word and word not in _PERSON_TITLES:
            tokens.extend(part for part in [word, *word.split("-")] if part)
    return list(dict.fromkeys(tokens))


def _same_name_word(a, b):
    """Equal, an initial of the other ("w" and "warren"), or a close spelling ("maria" and "marie")."""
    if a == b:
        return True
    if len(a) == 1 or len(b) == 1:
        return a[0] == b[0]
    return SequenceMatcher(None, a, b).ratio() >= 0.8


def _person_names_conflict(a, b):
    """True when two personal names cannot be the same person: the shorter one has a word the longer lacks."""
    short, long = sorted((_name_tokens(a), _name_tokens(b)), key=len)
    if not short:
        return True
    return any(not any(_same_name_word(word, other) for other in long) for word in short)


# Predicates that say two names belong to one thing ("was born as", "renamed to", "nicknamed").
# English only: in other languages a relating claim keeps the names apart, which is the safe side.
_NAMING = re.compile(
    r"\b(known|referred to) as\b|\bnicknamed\b|\brenamed\b|\bborn as\b|\baka\b|\bshort for\b|\bstands for\b"
    r"|\babbreviat|\b(adopted|took|changed|assumed) (the|a|her|his|its|their) (new )?name\b"
    r"|\b(is|was|are|were|also|sometimes|often|commonly|later|formerly|now) called\b|\bcode-?named\b")
_NAMED_AFTER = re.compile(r"\bnamed (after|for)\b")


def _is_naming(predicate):
    predicate = predicate.casefold()
    return bool(_NAMING.search(predicate)) and not _NAMED_AFTER.search(predicate)


def merge_conflict(variant, standard, types, related):
    """Why a proposed merge of two names must not be applied, or ``None`` when it is safe.

    A model asked to tidy a name list sometimes groups things that merely belong together:
    relatives who share a surname, collaborators, a pronoun and whoever it last referred to.
    Applying such a group rewrites one entity's claims onto another, so anything doubtful is
    left as two entities.

    Args:
        types: ``{entity name: type}`` for the names that have one
        related: ``{(name, name): [predicates]}`` (case-folded names) for every extracted claim
            that connects two entities. A claim such as "is mother of" shows they are different;
            a naming claim such as "was born as" shows they are the same.
    """
    a, b = variant.casefold().strip(), standard.casefold().strip()
    if a == b:
        return None
    if a in PRONOUNS or b in PRONOUNS:
        return "a pronoun is not a name"
    predicates = list(related.get((a, b), ())) + list(related.get((b, a), ()))
    if predicates:
        if all(_is_naming(p) for p in predicates):
            return None  # the text itself says these are two names for one thing
        return "a claim relates them, so they are different things"
    kinds = {types.get(variant), types.get(standard)}
    if "person" in kinds and kinds <= {"person", None} and _person_names_conflict(variant, standard):
        return "the personal names differ"
    return None


def safe_merges(entity_mapping, triples):
    """``{variant: standard}`` from a model's ``{standard: [variants]}`` reply, without the unsafe merges."""
    types = _entity_types(triples)
    related = defaultdict(list)
    for t in triples:
        if not t.get("inferred"):
            related[(t["subject"].casefold(), t["object"].casefold())].append(t["predicate"])
    accepted, rejected = {}, []
    for standard, variants in entity_mapping.items():
        if not isinstance(standard, str) or not isinstance(variants, list):
            continue
        members = [v for v in dict.fromkeys(variants) if isinstance(v, str) and v != standard]
        kept = []
        for variant in members:
            reason = merge_conflict(variant, standard, types, related)
            if reason:
                rejected.append((variant, standard, reason))
            else:
                kept.append(variant)
        # Two names can each fit a short standard ("Curie") and still be different people.
        clash = next(((x, y, r) for i, x in enumerate(kept) for y in kept[i + 1:]
                      if (r := merge_conflict(x, y, types, related))), None)
        if clash:
            rejected.extend((v, standard, f"{clash[0]!r} and {clash[1]!r} would be merged: {clash[2]}") for v in kept)
            kept = []
        for variant in kept:
            accepted[variant] = standard
    return accepted, rejected


def _resolve_entities_with_llm(triples, config):
    """Ask the LLM to group variants of the same entity and apply the merges that pass :func:`merge_conflict`."""
    counts = _degrees(triples)
    entities = [e for e, _ in counts.most_common(100)]  # cap prompt size

    system_prompt = system_prompt_for("entity_resolution_system", config)
    user_prompt = prompt_factory.get_prompt("entity_resolution_user", "\n".join(sorted(entities)))

    try:
        response = LLMClient.from_config(config).complete(user_prompt, system_prompt)
        entity_mapping = extract_json_from_text(response, expect="object")
        if not entity_mapping:
            log.info("Could not extract valid entity mapping from LLM response")
            return triples

        entity_to_standard, rejected = safe_merges(entity_mapping, triples)
        for variant, standard in entity_to_standard.items():
            logger.debug("standardize (llm): %r -> %r", variant, standard)
        for variant, standard, reason in rejected:
            logger.debug("standardize (llm) kept apart: %r and %r (%s)", variant, standard, reason)
        if rejected:
            log.info(f"Kept {len(rejected)} proposed merges apart (different people, related entities or pronouns)")

        kept = []
        for triple in triples:
            renamed = False
            for side in ("subject", "object"):
                old = triple[side]
                triple[side] = entity_to_standard.get(old, old)
                if old != triple[side]:
                    triple[side + "_aliases"] = sorted(set(triple.get(side + "_aliases", [])) | {old})
                    renamed = True
            # "the laboratory was code-named Project Y" told us a name. Once Project Y is merged into
            # another name the sentence would read "was code-named Los Alamos National Laboratory".
            # The name survives as an alias, so the claim is dropped rather than left saying that.
            if renamed and not triple.get("inferred") and _is_naming(triple["predicate"]):
                continue
            kept.append(triple)
        if len(kept) < len(triples):
            log.info(f"Dropped {len(triples) - len(kept)} naming claims whose name was merged into another")
        triples[:] = kept
        log.info(f"Applied LLM-based entity standardization: {len(entity_to_standard)} names merged "
                 f"into {len(set(entity_to_standard.values()))} entities")
    except Exception as e:  # optional phase: never abort the run
        log.error(f"Error in LLM-based entity resolution: {e}")
    return triples


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #
def infer_relationships(triples, config):
    """Add inferred triples according to the ``[inference]`` config.

    Methods run in priority order (numbered names, LLM between communities, LLM within
    communities, transitive rules, lexical similarity). Candidates that would
    connect an already-connected node pair are dropped, and the total is capped
    at ``max_inferred_ratio`` × the number of extracted triples.
    """
    if not triples or len(triples) < 2:
        return triples

    log.info("Inferring additional relationships between entities...")
    inf_cfg = config.get("inference", {})
    valid_triples = _valid_triples(triples, "inference")
    if not valid_triples:
        log.error("No valid triples found for relationship inference")
        return []

    graph = defaultdict(set)
    all_entities = set()
    for t in valid_triples:
        graph[t["subject"]].add(t["object"])
        all_entities.update((t["subject"], t["object"]))
    degree = _degrees(valid_triples)

    candidates: dict[str, list] = {m: [] for m in INFERENCE_PRIORITY}
    language = config.get("extraction", {}).get("language", "auto")
    if inf_cfg.get("taxonomy", True):
        # Certain from the names and free, so it comes first: groups it joins need no model request.
        candidates["series"] = _infer_series(all_entities, valid_triples, part_of_predicate(language))
        for t in candidates["series"]:
            graph[t["subject"]].add(t["object"])

    communities = _identify_communities(graph)
    log.info(f"Identified {len(communities)} disconnected components in the graph")

    if inf_cfg.get("use_llm_for_inference", True):
        if inf_cfg.get("llm_bridge", True):
            grounded, unlinked = _infer_grounded_bridges(valid_triples, communities, degree, config)
            main = max(communities, key=len) if communities else set()
            candidates["llm_bridge"] = grounded + (
                _infer_bridges_with_llm(valid_triples, [main] + unlinked, degree, config) if unlinked else [])
        if inf_cfg.get("llm_hub", True):
            candidates["llm_hub"] = _infer_hub_relationships_with_llm(valid_triples, degree, config)
        candidates["llm_within"] = _infer_within_community_relationships(valid_triples, communities, config)
    if inf_cfg.get("taxonomy", True):
        candidates["taxonomy"] = _infer_taxonomy(all_entities, valid_triples, taxonomy_predicates(language),
                                                 head_first=head_first(language))
    if inf_cfg.get("apply_transitive", False):
        candidates["transitive"] = _apply_transitive_inference(valid_triples, graph, degree, inf_cfg)
    if inf_cfg.get("lexical", False):
        candidates["lexical"] = _infer_relationships_by_lexical_similarity(
            all_entities, valid_triples, min_word_length=int(inf_cfg.get("lexical_min_word_length", 5)))

    candidates = check_proposals(candidates, valid_triples, config)

    extracted_count = sum(1 for t in valid_triples if not t.get("inferred"))
    ratio = float(inf_cfg.get("max_inferred_ratio", 0.5))
    budget = int(extracted_count * ratio) if ratio >= 0 else None

    connected = {_pair_key(t["subject"], t["object"]) for t in valid_triples}
    accepted, dropped_dup, dropped_budget = [], 0, 0
    per_method = Counter()
    for method in INFERENCE_PRIORITY:
        for t in candidates[method]:
            if t["subject"] == t["object"]:
                continue
            key = _pair_key(t["subject"], t["object"])
            if key in connected:
                dropped_dup += 1
                continue
            if budget is not None and len(accepted) >= budget:
                dropped_budget += 1
                continue
            connected.add(key)
            accepted.append(t)
            per_method[method] += 1

    breakdown = ", ".join(f"{m}: {per_method[m]}" for m in INFERENCE_PRIORITY if candidates[m])
    log.info(f"Accepted {len(accepted)} inferred relationships ({breakdown or 'none'}); "
          f"dropped {dropped_dup} already-connected pairs"
          + (f", {dropped_budget} over the budget of {budget} ({ratio:g} x {extracted_count} extracted)"
             if dropped_budget else ""))

    result = _deduplicate_triples(valid_triples + accepted)
    result = [t for t in result if t["subject"] != t["object"]]
    normalize_predicates(result)
    return _deduplicate_triples(result)


def _identify_communities(graph):
    """Connected components of the (undirected view of the) graph, as a list of sets."""
    adjacency = defaultdict(set)
    for source, targets in graph.items():
        for target in targets:
            adjacency[source].add(target)
            adjacency[target].add(source)
    visited, communities = set(), []
    for node in sorted(adjacency):  # sorted for deterministic output
        if node in visited:
            continue
        component, queue = set(), deque([node])
        visited.add(node)
        while queue:
            current = queue.popleft()
            component.add(current)
            for neighbor in adjacency[current]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
        communities.append(component)
    return communities


def _transitive_group(predicate):
    normalized = _norm_pred(predicate)
    for canonical, members in TRANSITIVE_PREDICATE_GROUPS.items():
        if normalized in members:
            return canonical
    return None


def _apply_transitive_inference(triples, graph, degree, inf_cfg):
    """A -p-> B -p-> C  ⇒  A -p-> C (via B), for transitive predicate families only.

    Skips hub intermediates (degree above ``transitive_max_hub_degree``) because
    they connect everything to everything, and caps new edges per subject.
    """
    allowed = set(inf_cfg.get("transitive_predicate_groups", list(TRANSITIVE_PREDICATE_GROUPS)))
    max_hub = int(inf_cfg.get("transitive_max_hub_degree", 10))
    max_per_subject = int(inf_cfg.get("transitive_max_per_subject", 5))

    predicates = defaultdict(set)
    for t in triples:
        # Do not turn a denied, dated, or attributed premise into a timeless fact.
        if t.get("polarity", "positive") != "positive" or t.get("time") or t.get("attribution"):
            continue
        predicates[(t["subject"], t["object"])].add(t["predicate"])
    connected = {_pair_key(t["subject"], t["object"]) for t in triples}

    new_triples, per_subject, skipped_hubs = [], Counter(), 0
    for subj in sorted(graph):
        for mid in sorted(graph[subj]):
            groups1 = {_transitive_group(p) for p in predicates[(subj, mid)]} & allowed
            if not groups1:
                continue
            if degree.get(mid, 0) > max_hub:
                skipped_hubs += 1
                continue
            for obj in sorted(graph.get(mid, ())):
                if obj == subj or _pair_key(subj, obj) in connected:
                    continue
                groups2 = {_transitive_group(p) for p in predicates[(mid, obj)]}
                shared = groups1 & groups2
                if not shared or per_subject[subj] >= max_per_subject:
                    continue
                canonical = sorted(shared)[0]
                new_triples.append(_make_inferred(subj, canonical, obj, "transitive", via=mid))
                connected.add(_pair_key(subj, obj))
                per_subject[subj] += 1
    log.info(f"Transitive inference proposed {len(new_triples)} relationships"
          + (f" (skipped {skipped_hubs} paths through hub nodes)" if skipped_hubs else ""))
    return new_triples


def _deduplicate_triples(triples):
    """Remove exact duplicate triples, preferring extracted over inferred."""
    return merge_claims(triples)


def _llm_infer(config, system_prompt, user_prompt, method, context, known=None):
    """Shared LLM call + parsing for the LLM inference methods.

    ``known`` maps lower-cased entity names to the graph's canonical names; proposals are
    mapped onto them case-insensitively and proposals naming entities that are not in the
    graph are dropped (they would only add isolated nodes).
    """
    try:
        system_prompt += "\nPreserve negation, time, uncertainty and attribution in the context. Never convert a qualified claim to an unqualified fact. Include polarity, time and attribution fields when needed."
        response = LLMClient.from_config(config).complete(user_prompt, system_prompt)
        parsed = extract_json_from_text(response, expect="array")
    except Exception as e:  # optional phase: never abort the run
        log.error(f"Error in LLM-based relationship inference ({context}): {e}")
        return []
    if not parsed:
        log.info(f"Could not extract valid inferred relationships from LLM response ({context})")
        return []
    results, unknown = [], 0
    for t in parsed:
        if not (isinstance(t, dict) and all(isinstance(t.get(k), str) and t[k].strip() for k in REQUIRED_KEYS)):
            continue
        subject, obj = str(t["subject"]).strip(), str(t["object"]).strip()
        if known is not None:
            subject, obj = known.get(subject.lower()), known.get(obj.lower())
            if subject is None or obj is None:
                unknown += 1
                continue
        if subject != obj:
            qualifiers = {k: t[k] for k in ("polarity", "time", "attribution") if isinstance(t.get(k), str)}
            results.append(_make_inferred(subject, t["predicate"], obj, method, **qualifiers))
    if unknown:
        log.info(f"Ignored {unknown} proposed relationships naming entities not in the graph ({context})")
    return results


LLM_METHODS = ("llm_bridge", "llm_hub", "llm_within")
# A proposal with one of these predicates says nothing a reader can check or use.
VAGUE_PREDICATES = {"is", "are", "was", "were", "related to", "relates to", "is related to", "associated with",
                    "is associated with", "connected to", "is connected to", "linked to", "is linked to"}
_CHECK_BATCH = 10          # proposals per model request
_PASSAGES_PER_CLAIM = 4    # passages offered as possible support for one proposal


def _passage_index(triples):
    """``{entity: {passage id: passage}}`` from the evidence of the extracted claims an entity takes part in."""
    index = defaultdict(dict)
    for t in triples:
        if t.get("inferred"):
            continue
        for passage in t.get("evidence") or []:
            if isinstance(passage, dict) and isinstance(passage.get("text"), str) and passage["text"].strip():
                key = passage.get("id") or passage["text"]
                index[t["subject"]][key] = passage
                index[t["object"]][key] = passage
    return index


def _passages_for(claim, index):
    """The passages most likely to bear on a proposed claim: those about both entities first."""
    about_subject, about_object = index.get(claim["subject"], {}), index.get(claim["object"], {})
    subject, obj = claim["subject"].casefold(), claim["object"].casefold()
    ranked = ([k for k in about_subject if k in about_object]
              + [k for k, p in about_subject.items() if obj in p["text"].casefold()]
              + [k for k, p in about_object.items() if subject in p["text"].casefold()]
              + list(about_subject) + list(about_object))
    both = {**about_subject, **about_object}
    return [(key, both[key]) for key in dict.fromkeys(ranked)][:_PASSAGES_PER_CLAIM]


_NEARBY_CHARS = 600  # about three sentences: how far back a "she" or "its" usually reaches


def _mentions(passage, key, name, index):
    """True when a passage has something to do with an entity.

    Either a claim about the entity cites the passage, or the passage contains the name or one of
    its significant words, or the entity is discussed within a few sentences of it in the same
    document. The last case is what lets "Her laboratory notebooks are stored in ..." support a
    claim about Marie Curie, who is named only in the sentence before.
    """
    about = index.get(name, {})
    if key in about:
        return True
    text = passage["text"].casefold()
    if name.casefold() in text:
        return True
    words = [w for w in re.findall(r"\w+", name.casefold()) if len(w) >= 4 and w not in _PHRASE_BREAKERS]
    if any(re.search(rf"\b{re.escape(word)}", text) for word in words):
        return True
    start, document = passage.get("start"), passage.get("document_id")
    return isinstance(start, int) and bool(document) and any(
        other.get("document_id") == document and isinstance(other.get("start"), int)
        and abs(other["start"] - start) <= _NEARBY_CHARS for other in about.values())


def check_proposals(candidates, triples, config):
    """Keep only the model-proposed claims that the source passages support, and attach those passages.

    The proposing prompts ask for plausible links, and a model answering from general knowledge
    is sometimes wrong ("Henri Becquerel discovered radium"). Each proposal is therefore put to
    the model again with the passages about its two entities, and kept only when the model
    points at a passage that states or implies it. That passage becomes the claim's evidence.

    Proposals with a vague predicate are dropped first. Rule-based methods are not checked:
    they follow from names and from the graph. When no claim carries source passages there is
    nothing to check against, so proposals pass unchanged; ``inference.require_support = false``
    also skips the check.
    """
    candidates = dict(candidates)
    dropped_vague = 0
    for method in LLM_METHODS:
        kept = [t for t in candidates.get(method, []) if _norm_pred(t["predicate"]) not in VAGUE_PREDICATES]
        dropped_vague += len(candidates.get(method, [])) - len(kept)
        candidates[method] = kept
    if dropped_vague:
        log.info(f"Dropped {dropped_vague} proposed relationships with a vague predicate (\"is\", \"related to\")")
    if not config.get("inference", {}).get("require_support", True):
        return candidates
    index = _passage_index(triples)
    if not index:
        log.info("No source passages are stored with these claims; proposed relationships were not checked")
        return candidates

    connected = {_pair_key(t["subject"], t["object"]) for t in triples}
    pending = []  # (method, proposal, [(key, passage)])
    for method in LLM_METHODS:
        for proposal in candidates[method]:
            if proposal["subject"] == proposal["object"] or _pair_key(proposal["subject"], proposal["object"]) in connected:
                continue  # would be dropped anyway; do not spend a request on it
            if proposal.get("evidence"):
                # Proposed from passages it already cites: the check is a second opinion on those alone.
                pending.append((method, proposal, [(p.get("id") or p["text"], p) for p in proposal["evidence"]]))
                continue
            pending.append((method, proposal, _passages_for(proposal, index)))
    supported = {method: [] for method in LLM_METHODS}
    system_prompt = system_prompt_for("support_check_system", config)
    checkable = [item for item in pending if item[2]]
    for start in range(0, len(checkable), _CHECK_BATCH):
        batch = checkable[start:start + _CHECK_BATCH]
        labels = {}
        for _, _, offered in batch:
            for key, _ in offered:
                labels.setdefault(key, f"P{len(labels) + 1}")
        passages = {label: passage for _, _, offered in batch for key, passage in offered
                    for label in [labels[key]]}
        passages_text = "\n".join(f"[{label}] {passage['text']}" for label, passage in passages.items())
        claims_text = "\n".join(f"{n}. {p['subject']} | {p['predicate']} | {p['object']}"
                                for n, (_, p, _) in enumerate(batch, start=1))
        try:
            reply = LLMClient.from_config(config).complete(
                prompt_factory.get_prompt("support_check_user", passages_text, claims_text), system_prompt)
            parsed = extract_json_from_text(reply, expect="object") or {}
        except Exception as e:  # optional phase: an unchecked proposal is dropped, never the run
            log.error(f"Error checking proposed relationships against their sources: {e}")
            continue
        results = parsed.get("results") if isinstance(parsed, dict) else None
        for result in results if isinstance(results, list) else []:
            if not isinstance(result, dict) or result.get("supported") is not True:
                continue
            number, ids = result.get("claim"), result.get("source_ids")
            if not isinstance(number, int) or isinstance(number, bool) or not 1 <= number <= len(batch):
                continue
            method, proposal, offered = batch[number - 1]
            allowed = {labels[key]: key for key, _ in offered}  # only the passages offered for this claim count
            cited = [i for i in dict.fromkeys(ids)] if isinstance(ids, list) and all(isinstance(i, str) for i in ids) else []
            cited = [i for i in cited if i in allowed]
            if not cited or any(proposal is kept for kept in supported[method]):
                continue
            # The cited passages must have something to do with both entities; a passage about
            # neither end of the claim cannot be what supports it.
            if not all(any(_mentions(passages[i], allowed[i], proposal[side], index) for i in cited)
                       for side in ("subject", "object")):
                continue
            evidence = [dict(passages[i]) for i in cited]
            proposal.update(evidence=evidence, source=evidence[0]["text"], evidence_status="source-linked")
            supported[method].append(proposal)
    for method, proposal, _ in pending:
        if not any(proposal is kept for kept in supported[method]):
            log.debug(f"Unsupported ({method}): {proposal['subject']} | {proposal['predicate']} | {proposal['object']}")
    kept_total = sum(len(v) for v in supported.values())
    log.info(f"Checked {len(pending)} proposed relationships against their source passages: "
             f"kept {kept_total}, dropped {len(pending) - kept_total} without support")
    candidates.update(supported)
    return candidates


def _known_entities(triples):
    names = {}
    for t in triples:
        for name in (t["subject"], t["object"]):
            names.setdefault(name.lower(), name)
    return names


def _format_triples(triples, limit):
    def line(t):
        qualifiers = "; ".join(f"{k}={t[k]}" for k in ("polarity", "time", "attribution") if t.get(k))
        return f"{t['subject']} {t['predicate']} {t['object']}" + (f" [{qualifiers}]" if qualifiers else "")
    return "\n".join(line(t) for t in triples[:limit])


def _infer_bridges_with_llm(triples, communities, degree, config):
    """Ask the LLM to connect every isolated component to the largest one.

    Small components are batched several per call. Representatives are the
    highest-degree entities of each component.
    """
    if len(communities) <= 1:
        log.info("Only one connected component found, skipping LLM bridging")
        return []
    inf_cfg = config.get("inference", {})
    max_components = int(inf_cfg.get("max_bridge_components", 40))
    per_call = max(1, int(inf_cfg.get("bridge_groups_per_call", 5)))

    ordered = sorted(communities, key=len, reverse=True)
    main, others = ordered[0], ordered[1:1 + max_components]
    main_reps = sorted(main, key=lambda n: (-degree.get(n, 0), n))[:20]
    main_text = ", ".join(main_reps)
    system_prompt = system_prompt_for("bridge_inference_system", config)
    known = _known_entities(triples)

    new_triples = []
    for batch_start in range(0, len(others), per_call):
        batch = others[batch_start:batch_start + per_call]
        groups = []
        for i, comp in enumerate(batch, start=batch_start + 1):
            reps = sorted(comp, key=lambda n: (-degree.get(n, 0), n))[:5]
            comp_triples = [t for t in triples if t["subject"] in comp and t["object"] in comp]
            groups.append(f"Group {i}: {', '.join(reps)}\n  known: " + _format_triples(comp_triples, 6).replace("\n", "; "))
        user_prompt = prompt_factory.get_prompt("bridge_inference_user", main_text, "\n".join(groups))
        found = _llm_infer(config, system_prompt, user_prompt, "llm_bridge",
                           f"bridging groups {batch_start + 1}-{batch_start + len(batch)}", known)
        new_triples.extend(found)
    log.info(f"LLM bridging proposed {len(new_triples)} relationships for {len(others)} isolated components")
    return new_triples


_BRIDGE_PASSAGES = 8      # passages shown for one isolated group, neighbours included
_BRIDGE_CANDIDATES = 12   # entities from the rest of the graph offered as possible links


def _infer_grounded_bridges(triples, communities, degree, config):
    """Link isolated groups to the main graph from the passages they were extracted from.

    A group is usually isolated because the sentence that ties it to the rest named the other
    side with a pronoun or in the sentence before. So each group is shown to the model with its
    own passages, the passages next to them, and the main-graph entities those passages name or
    sit beside. A proposal must cite passages that between them name both entities; they become the
    claim's evidence, and :func:`check_proposals` then asks for a second opinion on those passages alone. Groups with no nearby main-graph entity are left to
    :func:`_infer_bridges_with_llm`. Returns ``(proposals, groups still unlinked)``.
    """
    index = _passage_index(triples)
    ordered = sorted(communities, key=lambda c: (-len(c), sorted(c)))
    if len(ordered) <= 1 or not index:
        return [], ordered[1:]
    inf_cfg = config.get("inference", {})
    main, others = ordered[0], ordered[1:1 + int(inf_cfg.get("max_bridge_components", 40))]
    per_call = max(1, int(inf_cfg.get("bridge_groups_per_call", 5)))
    by_document = defaultdict(dict)
    for passages in index.values():
        for key, passage in passages.items():
            if isinstance(passage.get("start"), int) and passage.get("document_id"):
                by_document[passage["document_id"]][key] = passage
    sequence = {doc: sorted(found.items(), key=lambda kv: kv[1]["start"]) for doc, found in by_document.items()}

    def context(group):
        own = {key: p for name in sorted(group) for key, p in index.get(name, {}).items()}
        shown = dict(list(own.items())[:_BRIDGE_PASSAGES // 2])
        for passage in list(shown.values()):  # the sentence before and after each one
            line = sequence.get(passage.get("document_id"), [])
            at = next((i for i, (_, p) in enumerate(line) if p is passage or p.get("id") == passage.get("id")), None)
            for i in ([] if at is None else (at - 1, at + 1)):
                if 0 <= i < len(line) and len(shown) < _BRIDGE_PASSAGES:
                    shown.setdefault(*line[i])
        # The opening sentence of a document usually says what it is about, and a group is often
        # tied to the rest only through that subject ("Apollo 12" to "the Apollo program").
        for document in dict.fromkeys(p.get("document_id") for p in own.values()):
            if sequence.get(document):
                shown.setdefault(*sequence[document][0])
        return shown

    def named_in(name, passage):
        return len(name) >= 3 and re.search(rf"(?<!\w){re.escape(name.casefold())}(?!\w)", passage["text"].casefold())

    def grounded(name, cited):
        """A cited passage names the entity in full, or is one a claim about it was drawn from."""
        return any(key in index.get(name, {}) or named_in(name, passage) for key, passage in cited)

    def candidates(shown):
        text = " ".join(p["text"] for p in shown.values()).casefold()
        scored = []
        for name in main:
            named = len(name) >= 3 and re.search(rf"(?<!\w){re.escape(name.casefold())}(?!\w)", text)
            beside = any(key in shown for key in index.get(name, {}))
            if named or beside:
                scored.append((0 if named else 1, -degree.get(name, 0), name))
        return [name for _, _, name in sorted(scored)[:_BRIDGE_CANDIDATES]]

    prepared, unlinked = [], list(ordered[1 + len(others):])
    for group in others:
        shown = context(group)
        offered = candidates(shown) if shown else []
        if offered:
            prepared.append((group, shown, offered))
        else:
            unlinked.append(group)

    known = _known_entities(triples)
    system_prompt = system_prompt_for("grounded_bridge_system", config)
    proposals = []
    for start in range(0, len(prepared), per_call):
        batch = prepared[start:start + per_call]
        labels, passages = {}, {}
        for _, shown, _ in batch:
            for key, passage in sorted(shown.items(), key=lambda kv: (kv[1].get("document_id") or "", kv[1].get("start") or 0)):
                if key not in labels:
                    labels[key] = f"P{len(labels) + 1}"
                    passages[labels[key]] = (key, passage)
        passages_text = "\n".join(f"[{label}] {passage['text']}" for label, (_, passage) in passages.items())
        groups_text = "\n".join(
            f"Group {n}:\n  entities: {'; '.join(sorted(group, key=lambda e: (-degree.get(e, 0), e))[:8])}\n"
            f"  candidates: {'; '.join(offered)}\n  passages: {', '.join(labels[k] for k in shown)}"
            for n, (group, shown, offered) in enumerate(batch, start=1))
        try:
            reply = LLMClient.from_config(config).complete(
                prompt_factory.get_prompt("grounded_bridge_user", passages_text, groups_text), system_prompt)
            parsed = extract_json_from_text(reply, expect="array") or []
        except Exception as e:  # optional phase: never abort the run
            log.error(f"Error linking isolated groups from their passages: {e}")
            parsed = []
        linked = set()
        for item in parsed:
            if not (isinstance(item, dict) and all(isinstance(item.get(k), str) and item[k].strip() for k in REQUIRED_KEYS)):
                continue
            subject, obj = known.get(item["subject"].strip().lower()), known.get(item["object"].strip().lower())
            ids = item.get("source_ids")
            if not subject or not obj or subject == obj or not isinstance(ids, list):
                continue
            home = next((n for n, (group, _, offered) in enumerate(batch)
                         if (subject in group and obj in offered) or (obj in group and subject in offered)), None)
            if home is None or _norm_pred(item["predicate"]) in VAGUE_PREDICATES:
                log.debug(f"Grounded link not between a group and its candidates: {subject} | {item['predicate']} | {obj}")
                continue
            allowed = {labels[key] for key in batch[home][1]}  # only this group's passages count
            cited = [i for i in dict.fromkeys(ids) if isinstance(i, str) and i in allowed]
            if not cited or not all(grounded(side, [passages[i] for i in cited]) for side in (subject, obj)):
                log.debug(f"Grounded link without passages naming both ends: {subject} | {item['predicate']} | {obj} {ids}")
                continue  # stricter than the usual check: a shared word or a nearby sentence is not enough
            evidence = [dict(passages[i][1]) for i in cited]
            qualifiers = {k: item[k] for k in ("polarity", "time", "attribution") if isinstance(item.get(k), str)}
            proposal = _make_inferred(subject, item["predicate"], obj, "llm_bridge", **qualifiers)
            proposal.update(evidence=evidence, source=evidence[0]["text"], evidence_status="source-linked")
            proposals.append(proposal)
            linked.add(home)
        unlinked.extend(group for n, (group, _, _) in enumerate(batch) if n not in linked)
    log.info(f"Proposed {len(proposals)} links for {len(ordered) - 1 - len(unlinked)} of {len(ordered) - 1} "
             f"isolated groups from their source passages")
    return proposals, unlinked


def _infer_hub_relationships_with_llm(triples, degree, config):
    """Ask the LLM for well-known relationships between the most central entities."""
    inf_cfg = config.get("inference", {})
    top_n = int(inf_cfg.get("hub_entities", 25))
    max_new = int(inf_cfg.get("hub_max_new", 25))
    hubs = [n for n, _ in sorted(degree.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]]
    if len(hubs) < 3:
        return []
    hub_set = set(hubs)
    existing = [t for t in triples if t["subject"] in hub_set and t["object"] in hub_set]
    user_prompt = prompt_factory.get_prompt(
        "hub_inference_user", "\n".join(hubs), _format_triples(existing, 60) or "(none)", max_new)
    found = _llm_infer(config, system_prompt_for("hub_inference_system", config), user_prompt, "llm_hub", "hub enrichment",
                       {h.lower(): h for h in hubs})[:max_new]
    log.info(f"LLM hub enrichment proposed {len(found)} relationships among the {len(hubs)} most central entities")
    return found


_NAMED_TYPES = {"person", "group", "organization", "place", "date"}


def _entity_types(triples):
    """Majority-vote entity type per node from subject_type/object_type (mirrors visualization.entity_types)."""
    votes = defaultdict(Counter)
    for t in triples:
        for name, key in ((t["subject"], "subject_type"), (t["object"], "object_type")):
            value = t.get(key)
            if isinstance(value, str) and value.strip():
                votes[name][value.strip().lower()] += 1
    return {name: counts.most_common(1)[0][0] for name, counts in votes.items()}


def _infer_taxonomy(entities, triples, predicates=("is a", "involves"), head_first=False):
    """Deterministic ``<modifier> <head>`` → ``is a`` ``<head>`` links, plus containment.

    ``quantum computing`` is a ``computing``; ``internet of things`` involves ``internet``.
    Only fires when the head/contained term already exists as an entity, so it never
    invents nodes. Nearly always true, hence enabled by default.
    """
    by_lower = {e.lower(): e for e in entities}
    connected = {_pair_key(t["subject"], t["object"]) for t in triples}
    types = _entity_types(triples)
    new_triples = []
    for entity in sorted(entities):
        words = entity.lower().split()
        if len(words) < 2 or types.get(entity) in _NAMED_TYPES:
            continue  # "nikola tesla" is not a kind of "tesla"; "great britain" is not a kind of "britain"
        linked = None
        # 1. The head noun phrase, if it is itself an entity: the longest suffix in English
        #    ("quantum computing" -> "computing"), the longest prefix in Romance languages
        #    ("palacio nazarí" -> "palacio"); never across a preposition/article.
        if head_first:
            heads = [(" ".join(words[:k]), False) for k in range(len(words) - 1, 0, -1)]
        else:
            heads = [(" ".join(words[k:]), any(w in _PHRASE_BREAKERS for w in words[:k])) for k in range(1, len(words))]
        for head, after_breaker in heads:
            # A head-first phrase may continue with a preposition ("moteur à vapeur" is a moteur).
            # In a head-last phrase nothing after a preposition or article is the head:
            # "developments in electronics" is not electronics, "remains of marie curie" is not a curie.
            if (head in by_lower and by_lower[head] != entity and not after_breaker
                    and types.get(by_lower[head]) not in _NAMED_TYPES):  # nothing "is a" person, place or organization
                linked = by_lower[head]
                if _pair_key(entity, linked) not in connected:
                    new_triples.append(_make_inferred(entity, predicates[0], linked, "taxonomy"))
                    connected.add(_pair_key(entity, linked))
                break
        # 2. Another entity appears as a whole phrase inside this one (not as its head).
        #    Longest first, so "remains of marie curie" involves "marie curie" and not also "curie".
        #    A possessive counts: "marie curie's laboratory notebooks" involves "marie curie".
        padded = " " + " ".join(re.sub(r"['’]s$", "", w) for w in words) + " "
        contained = []
        for other_lower, other in sorted(by_lower.items(), key=lambda kv: (-len(kv[0]), kv[0])):
            if other == entity or other == linked or len(other_lower) < 5 or f" {other_lower} " not in padded:
                continue
            if all(w in _PHRASE_BREAKERS for w in padded.replace(f" {other_lower} ", " ", 1).split()):
                continue  # "the curie" does not involve "curie"; it is the same words with an article
            if any(f" {other_lower} " in f" {longer} " for longer in contained):
                continue
            if types.get(other) in ("place", "organization", "date"):
                continue  # a place or date inside a name says where or when: "Chicago Pile-3" is not about Chicago
            contained.append(other_lower)
            if _pair_key(entity, other) not in connected:
                new_triples.append(_make_inferred(entity, predicates[1], other, "taxonomy"))
                connected.add(_pair_key(entity, other))
    log.info(f"Taxonomy rule proposed {len(new_triples)} relationships")
    return new_triples


# "Apollo program", "Project Gemini", "programme Apollo", "Apollo-Programm": a name plus a word for the whole it names.
_SERIES_WORD = (r"(?:programs?|programmes?|projects?|missions|series|programm|projekt|missionen|reihe|projets?|série|"
                r"programas?|proyectos?|misiones|serie|programma|progetto|missioni|projetos?|missões)")
_SERIES_FIELD = r"(?:space|spaceflight|lunar|spatial|spatiale|espacial|spaziale)"
_ARTICLE = r"(?:(?:the|die|das|der|le|la|les|el|los|las|il|lo|i|o|a|os|as) |l['’])"
_WHOLE_NAME_LAST = re.compile(rf"{_ARTICLE}?(?P<base>.+?)[ -](?:{_SERIES_FIELD} )?{_SERIES_WORD}", re.IGNORECASE)
_WHOLE_NAME_FIRST = re.compile(rf"{_ARTICLE}?{_SERIES_WORD} (?:{_SERIES_FIELD} )?(?:(?:de|du|del|do|da|di) )?(?P<base>.+)", re.IGNORECASE)
_NUMBERED_NAME = re.compile(r"(?P<base>.+?)[ -](?:\d{1,4}[A-Za-z]?|[IVXL]+)")
_PART_OF = {
    "spanish": "es parte de", "español": "es parte de", "portuguese": "faz parte de", "português": "faz parte de",
    "italian": "fa parte di", "italiano": "fa parte di", "french": "fait partie de", "français": "fait partie de",
    "german": "ist Teil von", "deutsch": "ist Teil von",
}


def part_of_predicate(language):
    return _PART_OF.get((language or "auto").strip().lower(), "is part of")


def _infer_series(entities, triples, predicate="is part of"):
    """Link a numbered name to the program, project or series it is named after.

    A text about the Apollo program seldom says that Apollo 11 belonged to it, because the name does.
    ``Apollo 11`` is part of the ``Apollo program``; ``Gemini 8`` is part of ``Project Gemini``. Only
    fires when both names are in the graph and share the same capitalised name, and never for a person,
    place or date ("Elizabeth II").
    """
    degree, types = _degrees(triples), _entity_types(triples)
    wholes = {}
    for entity in sorted(entities, key=lambda e: (-degree.get(e, 0), e)):
        name = entity.strip()
        match = _WHOLE_NAME_LAST.fullmatch(name) or _WHOLE_NAME_FIRST.fullmatch(name)
        # The best connected name wins when the text uses two ("Apollo program", "Apollo missions").
        if match and match["base"][:1].isupper() and types.get(entity) not in ("person", "place", "date"):
            wholes.setdefault(match["base"], entity)
    linked = []
    for entity in sorted(entities):
        match = _NUMBERED_NAME.fullmatch(entity.strip())
        whole = wholes.get(match["base"]) if match else None
        if whole and whole != entity and types.get(entity) not in ("person", "place", "date"):
            linked.append(_make_inferred(entity, predicate, whole, "taxonomy"))
    if linked:
        log.info(f"Series rule proposed {len(linked)} relationships")
    return linked


def _infer_within_community_relationships(triples, communities, config):
    """Ask the LLM about lexically related but unconnected pairs inside large components."""
    new_triples = []
    connected = {_pair_key(t["subject"], t["object"]) for t in triples}
    system_prompt = system_prompt_for("within_community_system", config)
    known = _known_entities(triples)

    for community in sorted(communities, key=len, reverse=True)[:3]:
        if len(community) < 5:
            continue
        members = sorted(community)
        words_index = defaultdict(list)
        for member in members:
            for word in set(member.casefold().split()):
                if len(word) >= 4 and word not in _LEXICAL_STOPWORDS:
                    words_index[word].append(member)
        pairs = []
        for group in words_index.values():
            for i, a in enumerate(group):
                for b in group[i + 1:]:
                    if _pair_key(a, b) not in connected and (a, b) not in pairs:
                        pairs.append((a, b))
                    if len(pairs) >= 10:
                        break
                if len(pairs) >= 10:
                    break
            if len(pairs) >= 10:
                break
        if not pairs:
            continue

        of_interest = {n for pair in pairs for n in pair}
        context = [t for t in triples if t["subject"] in of_interest or t["object"] in of_interest][:20]
        triples_text = _format_triples(context, len(context))
        pairs_text = "\n".join(f"{a} and {b}" for a, b in pairs)
        user_prompt = prompt_factory.get_prompt("within_community_user", pairs_text, triples_text)
        found = _llm_infer(config, system_prompt, user_prompt, "llm_within", "within community", known)
        new_triples.extend(found)
    log.info(f"Within-community LLM inference proposed {len(new_triples)} relationships")
    return new_triples


def _infer_relationships_by_lexical_similarity(entities, triples, min_word_length=5):
    """Connect entities that share a significant content word or contain one another.

    Opt-in: produces generic ``related to`` / ``is type of`` edges, which are weak
    evidence. Stop-words and very common domain words are ignored.
    """
    connected = {_pair_key(t["subject"], t["object"]) for t in triples}
    new_triples = []
    entities_list = sorted(entities)
    for i, e1 in enumerate(entities_list):
        e1_lower = e1.lower()
        e1_words = {w for w in e1_lower.split() if len(w) >= min_word_length and w not in _LEXICAL_STOPWORDS}
        for e2 in entities_list[i + 1:]:
            if _pair_key(e1, e2) in connected:
                continue
            e2_lower = e2.lower()
            e2_words = {w for w in e2_lower.split() if len(w) >= min_word_length and w not in _LEXICAL_STOPWORDS}
            shared = e1_words & e2_words
            if shared:
                main = max(shared, key=len)
                if e1_lower.startswith(main) and not e2_lower.startswith(main):
                    new_triples.append(_make_inferred(e2, "relates to", e1, "lexical"))
                elif e2_lower.startswith(main) and not e1_lower.startswith(main):
                    new_triples.append(_make_inferred(e1, "relates to", e2, "lexical"))
                else:
                    new_triples.append(_make_inferred(e1, "related to", e2, "lexical"))
            elif len(e1_lower) >= min_word_length and f" {e1_lower} " in f" {e2_lower} ":
                new_triples.append(_make_inferred(e2, "is type of", e1, "lexical"))
            elif len(e2_lower) >= min_word_length and f" {e2_lower} " in f" {e1_lower} ":
                new_triples.append(_make_inferred(e1, "is type of", e2, "lexical"))
            else:
                continue
            connected.add(_pair_key(e1, e2))
    log.info(f"Lexical similarity proposed {len(new_triples)} relationships")
    return new_triples
