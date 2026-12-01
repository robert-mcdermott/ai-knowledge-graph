"""Check extracted claims against the passages they cite.

Extraction links every claim to a passage, but a link is not proof: a model can cite a real
passage for a claim the passage does not make. This module puts each claim back to the model
together with its passages and asks one question: do they say this? The verdict
("supported", "partly", "unsupported") and a one-line reason are stored in the workspace under
``checks``, keyed by claim id, with a fingerprint of the claim and passages they were made
against, so a verdict never outlives the text it judged.

The check is a second opinion from a model and can be wrong in both directions. Nothing is
removed: doubted claims are listed for a person to reject or keep.
"""
from __future__ import annotations

import logging
from datetime import UTC, datetime

from knowledge_graph.llm import LLMClient, LLMError, extract_json_from_text
from knowledge_graph.prompts import prompt_factory, system_prompt_for
from knowledge_graph.workspace import CHECK_VERDICTS, check_basis, claim_id, evidence_for

log = logging.getLogger("knowledge_graph.verification")

BATCH = 8            # claims per request
MAX_PASSAGES = 3     # passages shown for one claim
CONTEXT_SENTENCES = 3 # sentences before the first passage, shown so pronouns can be resolved
_VERDICT_WORDS = {"supported": "supported", "true": "supported", "yes": "supported",
                  "partly": "partly", "partially": "partly", "partial": "partly", "partly supported": "partly",
                  "unsupported": "unsupported", "not supported": "unsupported", "false": "unsupported", "no": "unsupported"}


def claim_line(t):
    line = f"{t['subject']} | {t['predicate']} | {t['object']}"
    notes = [f"{k}: {t[k]}" for k in ("time", "attribution") if t.get(k)]
    # Names that were merged into this one: the passage may use the earlier name.
    for side in ("subject", "object"):
        aliases = [a for a in (t.get(side + "_aliases") or []) if a and a != t[side]][:4]
        if aliases:
            notes.append(f'"{t[side]}" is also written: {", ".join(aliases)}')
    if t.get("polarity") in ("negative", "uncertain"):
        notes.append("negated" if t["polarity"] == "negative" else "stated as uncertain")
    return line + (f"  [{'; '.join(notes)}]" if notes else "")


def checkable(workspace):
    """Extracted claims that cite at least one passage, as ``(claim id, claim)`` pairs."""
    return [(claim_id(t), t) for t in workspace.get("claims", []) if any(e.get("text") for e in evidence_for(t))]


def pending_claims(workspace, refresh=False):
    """The claims that have no current verdict (all checkable claims with ``refresh``)."""
    checks = workspace.get("checks") or {}
    return [(cid, t) for cid, t in checkable(workspace)
            if refresh or cid not in checks or checks[cid].get("basis") != check_basis(t)]


def context_lookup(workspace, sentences=CONTEXT_SENTENCES, limit=600):
    """A function giving the sentences that come just before a passage in its document.

    The extractor read whole chunks, so "their daughter" or "that same year" in a cited sentence was
    clear to it. The checker needs the same lead-in to judge the claim fairly.
    """
    by_document = {d["id"]: sorted(d.get("passages") or [], key=lambda p: p.get("start", 0))
                   for d in workspace.get("documents", []) if d.get("id")}

    def before(passage):
        start = passage.get("start")
        if not isinstance(start, int):
            return ("", "")
        earlier = [p["text"] for p in by_document.get(passage.get("document_id"), []) if p.get("end", 0) <= start]
        lead = " ".join(" ".join(earlier[-sentences:]).split())[-limit:]
        # The opening sentence says what the document is about ("the complex", "the program").
        opening = " ".join(earlier[0].split())[:300] if len(earlier) > sentences else ""
        return (lead, opening)

    return before


def _ask(batch, config, client, before=None):
    """One request for a batch of ``(claim id, claim)``; returns ``{claim id: (verdict, reason)}``."""
    blocks = []
    for n, (_, t) in enumerate(batch, start=1):
        cited = [e for e in evidence_for(t) if e.get("text")][:MAX_PASSAGES]
        passages = "\n".join(f'  - "{" ".join(e["text"].split())}"' for e in cited)
        lead, opening = before(cited[0]) if before and cited else ("", "")
        blocks.append(f"Claim {n}: {claim_line(t)}\n" + (f'  The document begins: "{opening}"\n' if opening else "")
                      + (f'  Just before the passage: "{lead}"\n' if lead else "") + f"  Passages:\n{passages}")
    user_prompt = prompt_factory.get_prompt("claim_check_user", "\n\n".join(blocks))
    system_prompt = system_prompt_for("claim_check_system", {})  # verdict words stay in English
    reply = client.complete(user_prompt, system_prompt)
    parsed = extract_json_from_text(reply, expect="object") or {}
    results = parsed.get("results") if isinstance(parsed, dict) else None
    if not isinstance(results, list):
        if hasattr(client, "invalidate"):
            client.invalidate(user_prompt, system_prompt)
        raise LLMError("The check came back in a form that could not be read.")
    verdicts = {}
    for item in results:
        if not isinstance(item, dict):
            continue
        try:
            number = int(item.get("claim"))
        except (TypeError, ValueError):
            continue
        verdict = _VERDICT_WORDS.get(str(item.get("verdict", "")).strip().lower())
        if verdict and 1 <= number <= len(batch):
            reason = item.get("reason") if isinstance(item.get("reason"), str) else ""
            verdicts[batch[number - 1][0]] = (verdict, "" if verdict == "supported" else " ".join(reason.split())[:300])
    return verdicts


def check_claims(workspace, config, client=None, refresh=False, only=None, progress=None, cancel=None):
    """Check claims against their passages and store the verdicts in ``workspace["checks"]``.

    Only claims without a current verdict are sent, so a second run after adding a document
    checks the new claims alone. ``only`` limits the run to some claim ids. Verdicts whose claim
    no longer exists are removed. A failed request leaves its claims unchecked and the run goes on.

    Returns ``{"checked", "supported", "partly", "unsupported", "failed", "skipped"}``: counts for this
    run, where ``skipped`` is claims that cite no passage and so cannot be checked.
    """
    todo = pending_claims(workspace, refresh)
    if only is not None:
        wanted = set(only)
        todo = [(cid, t) for cid, t in todo if cid in wanted]
    current = {claim_id(t) for t in workspace.get("claims", [])}
    checks = {cid: c for cid, c in (workspace.get("checks") or {}).items() if cid in current}
    client = client or LLMClient.from_config(config)
    counts = {"checked": 0, "supported": 0, "partly": 0, "unsupported": 0, "failed": 0,
              "skipped": len(workspace.get("claims", [])) - len(checkable(workspace))}
    before = context_lookup(workspace)
    for start in range(0, len(todo), BATCH):
        if cancel is not None and cancel():
            break
        batch = todo[start:start + BATCH]
        try:
            verdicts = _ask(batch, config, client, before)
        except LLMError as e:
            log.warning(f"A batch of {len(batch)} claims could not be checked: {e}")
            counts["failed"] += len(batch)
            continue
        for cid, t in batch:
            if cid not in verdicts:
                counts["failed"] += 1
                continue
            verdict, reason = verdicts[cid]
            checks[cid] = {"verdict": verdict, "reason": reason, "basis": check_basis(t),
                           "model": getattr(client, "model", None),
                           "checked": datetime.now(UTC).isoformat(timespec="seconds")}
            counts["checked"] += 1
            counts[verdict] += 1
        if progress:
            progress(min(start + BATCH, len(todo)), len(todo))
    workspace["checks"] = checks
    return counts


def check_summary(triples):
    """How the current claims stand: counts by verdict, and how many extracted claims are unchecked."""
    extracted = [t for t in triples if not t.get("inferred")]
    summary = {v: sum(1 for t in extracted if (t.get("check") or {}).get("verdict") == v) for v in CHECK_VERDICTS}
    summary["checked"] = sum(summary[v] for v in CHECK_VERDICTS)
    summary["unchecked"] = len(extracted) - summary["checked"]
    summary["doubted"] = sum(1 for t in extracted if (t.get("check") or {}).get("verdict") in ("partly", "unsupported")
                             and not t["check"].get("confirmed"))
    return summary
