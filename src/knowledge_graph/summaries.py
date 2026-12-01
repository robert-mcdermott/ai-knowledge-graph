"""Cited summaries of a theme or an entity, written by the model and stored in the workspace.

A summary is a few sentences that rest on extracted claims only, each sentence ending with the
numbers of the claims behind it. The numbers are kept with the claim ids they stand for, so the
page can open the passage behind every statement. A summary also records which claims the model
was shown: when those change (a document added, a claim rejected, two names merged) the summary is
reported as out of date instead of being silently wrong.

Summaries are never written as a side effect. They are asked for: ``generate-graph --summarize``,
the "Summarize" buttons of ``graph-serve``, or :func:`summarize` from code.
"""
from __future__ import annotations

import logging
import re
from collections import defaultdict
from datetime import UTC, datetime

from knowledge_graph.llm import LLMClient, LLMError, strip_reasoning
from knowledge_graph.prompts import prompt_factory, system_prompt_for
from knowledge_graph.query import GraphIndex, format_facts, parse_answer
from knowledge_graph.text_utils import detect_language
from knowledge_graph.workspace import WorkspaceError, claim_key, identity, projected_claims

log = logging.getLogger("knowledge_graph.summaries")

MAX_CLAIMS = 60       # claims shown to the model for one summary
MIN_CLAIMS = 3        # fewer than this and the claims are their own summary
MAX_TEXT = 1500       # characters kept of a summary
KINDS = ("theme", "entity")
_STORE = {"theme": "themes", "entity": "entities"}
_MARK = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")


def theme_members(graph_data):
    """``{theme key: {"id", "label", "members", "top"}}`` for the themes of a built graph.

    A theme is known by its most connected entity. Community numbers change whenever the graph
    does, so a stored summary follows that entity instead.
    """
    members = defaultdict(list)
    for node in graph_data["nodes"]:
        members[node.get("community")].append(node["id"])
    themes = {}
    for community in graph_data["meta"]["communities"]:
        if community.get("top"):
            themes[community["top"][0]] = {
                "id": community["id"], "top": community["top"], "members": set(members.get(community["id"], [])),
                "label": community.get("name") or community["top"][0]}
    return themes


def claims_for_theme(triples, members, limit=MAX_CLAIMS):
    """Extracted claims of a theme: those inside it first, the best connected and best sourced leading."""
    degree = defaultdict(int)
    for t in triples:
        degree[t["subject"]] += 1
        degree[t["object"]] += 1
    inside, edge = [], []
    for t in triples:
        if t.get("inferred"):
            continue
        ends = (t["subject"] in members) + (t["object"] in members)
        if ends == 2:
            inside.append(t)
        elif t["subject"] in members:
            edge.append(t)  # a date said of a member, or a link out of the theme
    rank = lambda t: (-(degree[t["subject"]] + degree[t["object"]]), -len(t.get("evidence", [])), t.get("id", ""))  # noqa: E731
    return (sorted(inside, key=rank) + sorted(edge, key=rank))[:limit]


def claims_for_entity(triples, name, limit=MAX_CLAIMS):
    """Extracted claims that name an entity, in the order the documents gave them."""
    return [t for t in triples if not t.get("inferred") and name in (t["subject"], t["object"])][:limit]


def basis_of(claims):
    """A fingerprint of the claims a summary was written from."""
    # An edited claim says something else under the same id, so its wording is part of the fingerprint.
    return identity("basis", sorted(t.get("id", "") + ("@" + identity("edit", claim_key(t)) if t.get("edited") else "")
                                    for t in claims))


def clean_summary(reply, numbering_ids):
    """``(text, cites)`` from a model's reply: valid citation marks renumbered from 1, the rest removed.

    ``numbering_ids`` maps the number the model was shown to a claim id. ``cites`` maps the new
    numbers (as strings) to claim ids. Raises ``LLMError`` when nothing in the reply is cited.
    """
    text, _ = parse_answer(strip_reasoning(reply or ""))
    text = re.sub(r"\s*\n+\s*", " ", text).strip().strip('"').strip()
    renumbered, cites = {}, {}

    def mark(match):
        kept = []
        for number in re.findall(r"\d+", match.group(1)):
            claim = numbering_ids.get(int(number))
            if claim is None:
                continue
            if claim not in renumbered:
                renumbered[claim] = str(len(renumbered) + 1)
                cites[renumbered[claim]] = claim
            kept.append(renumbered[claim])
        return "".join(f"[{n}]" for n in dict.fromkeys(kept))

    text = re.sub(r"\s+([.,;:])", r"\1", re.sub(r"[ \t]{2,}", " ", _MARK.sub(mark, text))).strip()
    if not cites:
        raise LLMError("The summary came back without citations, so it was not kept. Try again.")
    if len(text) > MAX_TEXT:
        text = text[:MAX_TEXT].rsplit(". ", 1)[0].rstrip(".") + "."
        cites = {n: c for n, c in cites.items() if f"[{n}]" in text}
    return text, cites


def subject_claims(workspace, graph_data, kind, key):
    """``(label, claims, top)`` for a theme or entity of a collection; raises when it cannot be summarized."""
    if kind not in KINDS:
        raise WorkspaceError("A summary is of a theme or an entity")
    triples = projected_claims(workspace)
    top = []
    if kind == "theme":
        theme = theme_members(graph_data).get(key)
        if theme is None:
            raise WorkspaceError("Unknown theme; reload the page")
        label, top, claims = theme["label"], theme["top"][:6], claims_for_theme(triples, theme["members"])
    else:
        label, claims = key, claims_for_entity(triples, key)
        if not claims and not any(key in (t["subject"], t["object"]) for t in triples):
            raise WorkspaceError("Unknown entity")
    if len(claims) < MIN_CLAIMS:
        raise WorkspaceError(f"There are too few extracted claims about this {kind} to summarize; read them directly.")
    return label, claims, top


def summary_config(workspace, config):
    """The configuration to write with: a collection that is clearly not in English is summarized in its own language."""
    if str(config.get("extraction", {}).get("language", "auto")).strip().lower() not in ("auto", ""):
        return config
    language = detect_language(" ".join(d.get("text", "")[:4000] for d in workspace.get("documents", [])[:5]))
    return dict(config, extraction=dict(config.get("extraction", {}), language=language)) if language else config


def summarize(workspace, graph_data, kind, key, config, client=None, refresh=False):
    """Ask the model for a cited summary of a theme or an entity; returns the record to store.

    Makes one model request and changes nothing; pass the result to :func:`store_summary`.
    ``refresh`` asks again even when the same request was answered before (the reply cache is skipped).
    """
    label, claims, top = subject_claims(workspace, graph_data, kind, key)
    index = GraphIndex.build(claims)
    facts_text, numbering = format_facts(index, range(len(claims)))
    client = client or LLMClient.from_config(config)
    user_prompt = prompt_factory.get_prompt("summary_user", kind, label, facts_text, ", ".join(top))
    system_prompt = system_prompt_for("summary_system", summary_config(workspace, config))
    if refresh and hasattr(client, "invalidate"):
        client.invalidate(user_prompt, system_prompt)
    reply = client.complete(user_prompt, system_prompt)
    try:
        text, cites = clean_summary(reply, {n: claims[i].get("id") for n, i in numbering.items()})
    except LLMError:
        if hasattr(client, "invalidate"):
            client.invalidate(user_prompt, system_prompt)  # an uncited reply must not be served from the cache
        raise
    return {"text": text, "cites": cites, "basis": basis_of(claims), "claims": len(claims), "label": label,
            "model": getattr(client, "model", None), "written": datetime.now(UTC).isoformat(timespec="seconds")}


def store_summary(workspace, kind, key, record):
    workspace.setdefault("summaries", {}).setdefault(_STORE[kind], {})[key] = record
    return record


def current_summaries(workspace, graph_data, triples=None):
    """Stored summaries that still have a subject in the graph, each marked ``stale`` when its claims changed.

    Returns ``{"themes": {key: summary}, "entities": {name: summary}}`` with citations to claims that
    no longer exist removed from ``cites``.
    """
    stored = workspace.get("summaries") or {}
    if not stored.get("themes") and not stored.get("entities"):
        return {"themes": {}, "entities": {}}
    triples = projected_claims(workspace) if triples is None else triples
    alive = {t.get("id") for t in triples}
    themes = theme_members(graph_data) if stored.get("themes") else {}
    result = {"themes": {}, "entities": {}}
    for kind, group in (("theme", "themes"), ("entity", "entities")):
        for key, record in (stored.get(group) or {}).items():
            if kind == "theme":
                if key not in themes:
                    continue
                claims = claims_for_theme(triples, themes[key]["members"])
            else:
                claims = claims_for_entity(triples, key)
                if not claims:
                    continue
            cites = {n: c for n, c in record.get("cites", {}).items() if c in alive}
            result[group][key] = {"text": record["text"], "cites": cites, "claims": record.get("claims"),
                                  "model": record.get("model"), "written": record.get("written"),
                                  "stale": record.get("basis") != basis_of(claims) or len(cites) < len(record.get("cites", {}))}
    return result


def summarize_themes(workspace, graph_data, config, client=None, limit=12, refresh=False, progress=None):
    """Write a summary for each of the largest themes that lacks a current one. Returns how many were written."""
    current = current_summaries(workspace, graph_data)["themes"]
    themes = sorted(theme_members(graph_data).items(), key=lambda item: item[1]["id"])[:limit]
    client = client or LLMClient.from_config(config)
    written = 0
    for key, theme in themes:
        if not refresh and key in current and not current[key]["stale"]:
            continue
        try:
            store_summary(workspace, "theme", key, summarize(workspace, graph_data, "theme", key, config, client, refresh))
        except WorkspaceError:
            continue  # too small to summarize
        except LLMError as e:
            log.warning(f"No summary for the theme {theme['label']!r}: {e}")
            continue
        written += 1
        if progress:
            progress(theme["label"])
    return written
