"""MCP server: let Claude and other agents query and grow local knowledge collections.

Run with ``graph-mcp --graphs out`` (needs the ``[mcp]`` extra). It serves the same ``.json``
collections ``generate-graph`` and ``graph-serve`` write, over stdio, as a small set of tools:
list collections, get an overview, search entities and claims, trace a path, read the source
passages behind a claim, and add a document.

The read tools make no model calls: retrieval is the same index ``graph-chat`` uses, and the
agent on the other end does the answering. Only ``kg_add_document`` calls the configured
model. :class:`Collections` holds the logic as plain methods so it can be tested and reused
without the MCP SDK; :func:`create_server` wraps it.
"""
# No ``from __future__ import annotations`` here: the SDK reads the tool functions' annotations
# at registration, and the ones defined inside create_server() must be real objects, not strings.
import argparse
import copy
import logging
import os
import sys
import threading
from collections import defaultdict
from typing import Annotated, Any

from knowledge_graph import __version__
from knowledge_graph.config import apply_defaults, load_config
from knowledge_graph.llm import LLMError
from knowledge_graph.logging_utils import configure_logging
from knowledge_graph.main import (
    InputError,
    RunContext,
    load_graph_meta,
    process_documents,
    read_input_text,
    update_collection,
)
from knowledge_graph.query import GraphIndex, match_entities, passage_search, retrieve_subgraph, shortest_path
from knowledge_graph.server import _SAFE_NAME, GraphStore
from knowledge_graph.suggestions import suggest_merges
from knowledge_graph.summaries import current_summaries
from knowledge_graph.visualization import build_graph_data, entity_types
from knowledge_graph.workspace import (
    WorkspaceError,
    apply_document_update,
    document_record,
    empty_workspace,
    evidence_for,
    load_workspace,
    origins_for,
    passage_chunks,
    preview_documents,
    projected_claims,
    set_correction,
)

log = logging.getLogger("knowledge_graph.mcp_server")

INSTRUCTIONS = """Knowledge collections built from the user's documents: entities, the claims that connect
them, and the source passage behind each extracted claim.

Start with kg_list_collections, then kg_get_overview for the themes and central entities of one
collection. Use kg_search_claims for a question in plain words, kg_search_entities to find an
entity by name, kg_get_entity for everything said about it, and kg_find_path to see how two
entities connect. kg_get_claim returns the full source passages for one claim.

Claims are either "extracted" (stated in a document; the linked passage shows where, but has not
been independently verified) or "inferred" (proposed by a rule or a model; treat as plausible, not
certain). An inferred claim with a passage was checked against it by a model, which can be wrong.
Say which kind you relied on, and quote the passage when accuracy matters.

When the server allows changes, kg_edit_claim corrects a claim's wording to match its passage,
kg_reject_claim removes a claim its passage does not support and
kg_merge_entities folds one name into another; both are reversible. Make such a correction only
when the user asks for it or agrees to it."""

SNIPPET_CHARS = 300


class ToolFailure(Exception):
    """A problem the calling agent can act on; the message says what to do next."""


class _Loaded:
    """One collection, indexed for retrieval. Rebuilt when its files change."""

    def __init__(self, path):
        self.workspace = load_workspace(path)
        self.triples = projected_claims(self.workspace)
        self.index = GraphIndex.build(self.triples)
        extracted = [t for t in self.triples if not t.get("inferred")]
        self.extracted_index = GraphIndex.build(extracted) if len(extracted) != len(self.triples) else self.index
        self.by_id = {t["id"]: t for t in self.triples}
        self.types = entity_types(self.triples)
        self.aliases = defaultdict(set)
        for t in self.triples:
            for side in ("subject", "object"):
                self.aliases[t[side]].update(t.get(side + "_aliases", []))
        self._graph = None
        self._summaries = None
        self._path = path

    @property
    def graph(self):
        """Communities and statistics, as the explorer shows them (computed on first use)."""
        if self._graph is None:
            names = load_graph_meta(self._path).get("community_names") or None
            self._graph = build_graph_data(self.triples, community_names=names)
        return self._graph

    def theme_of(self, name):
        """Name of the community an entity belongs to, when communities have been named."""
        node = next((n for n in self.graph["nodes"] if n["id"] == name), None)
        communities = {c["id"]: c for c in self.graph["meta"]["communities"]}
        return communities.get(node["community"], {}).get("name") if node else None


class Collections:
    """The operations behind the MCP tools, as plain methods that return JSON-ready dicts."""

    def __init__(self, graphs_dir, config=None, read_only=False, allow_dirs=()):
        self.config = config or apply_defaults({})
        # Folders a file may be read from by path; none by default, so an agent cannot read arbitrary files.
        self.allow_dirs = [os.path.realpath(d) for d in allow_dirs]
        self.can_extract = bool(config) and not read_only
        self.read_only = read_only
        self.store = GraphStore(graphs_dir, self.config)
        self._cache: dict[str, tuple[Any, _Loaded]] = {}
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- loading
    def _names(self):
        return [g["name"] for g in self.store.list_graphs()]

    def _path(self, collection):
        try:
            return self.store.path_for((collection or "").strip())
        except KeyError:
            names = self._names()
            hint = f"Available collections: {', '.join(names)}." if names else \
                f"There are no collections in {self.store.graphs_dir} yet."
            raise ToolFailure(f"No collection named {collection!r}. {hint}") from None

    def _load(self, collection) -> _Loaded:
        path = self._path(collection)
        stamp = self.store.fingerprint(path)
        with self._lock:
            cached = self._cache.get(path)
            if cached and cached[0] == stamp:
                return cached[1]
        try:
            loaded = _Loaded(path)
        except (WorkspaceError, OSError, ValueError) as e:
            raise ToolFailure(f"Collection {collection!r} could not be read: {e}") from e
        with self._lock:
            self._cache[path] = (stamp, loaded)
        return loaded

    def _resolve(self, loaded, name, role="entity"):
        """Canonical entity name for what the agent typed (case-insensitive, aliases accepted)."""
        wanted = (name or "").strip()
        found = loaded.index.names.get(wanted.casefold()) or loaded.index.names.get(wanted.lower())
        if found:
            return found
        close = [hit["entity"] for hit in self._search(loaded, wanted, 5)]
        hint = f" Closest names: {', '.join(close)}." if close else " Use kg_search_entities to find the exact name."
        raise ToolFailure(f"No {role} named {wanted!r} in this collection.{hint}")

    # ------------------------------------------------------------- formatting
    @staticmethod
    def _passages(t):
        return [{k: e[k] for k in ("document", "page", "start", "end", "text", "status") if e.get(k) not in (None, "")}
                for e in evidence_for(t)]

    def _claim(self, t, full=False):
        """A claim as the agent sees it: short by default, with every passage when ``full``."""
        claim = {"id": t["id"], "subject": t["subject"], "predicate": t["predicate"], "object": t["object"]}
        for key in ("time", "attribution"):
            if t.get(key):
                claim[key] = t[key]
        if t.get("polarity") in ("negative", "uncertain"):
            claim["polarity"] = t["polarity"]
        passages = self._passages(t)
        if t.get("inferred"):
            claim["kind"] = "inferred"
            claim["method"] = t.get("method", "unknown")
            if t.get("via"):
                claim["via"] = t["via"]
            if not passages:
                return claim
            claim["checked_against"] = "source passage"  # a model judged that the passage supports it
        else:
            claim["kind"] = "extracted"
            if t.get("edited"):  # a reviewer changed the wording; these are the extracted values
                claim["edited_from"] = t["edited"]
            if t.get("check"):  # a model's second opinion on whether the passage supports the claim
                claim["passage_check"] = t["check"]["verdict"]
                if t["check"].get("reason"):
                    claim["passage_check_reason"] = t["check"]["reason"]
        documents = list(dict.fromkeys([o.get("document") for o in origins_for(t) if o.get("document")]
                                       + [p["document"] for p in passages if p.get("document")]))
        if documents:
            claim["documents"] = documents
        if not t.get("inferred"):
            claim["evidence"] = "source-linked" if any(p.get("status") != "unverified" for p in passages) else "unverified"
        if full:
            claim["passages"] = passages
        elif passages:
            text = passages[0]["text"]
            claim["passage"] = text if len(text) <= SNIPPET_CHARS else text[:SNIPPET_CHARS].rstrip() + "…"
            if len(passages) > 1:
                claim["more_passages"] = len(passages) - 1
        return claim

    def _entity(self, loaded, name):
        entry = {"entity": name, "connections": loaded.index.degree.get(name, 0)}
        if loaded.types.get(name):
            entry["type"] = loaded.types[name]
        if loaded.aliases.get(name):
            entry["aliases"] = sorted(loaded.aliases[name])
        return entry

    def _summary(self, loaded, kind, key):
        """The stored summary of a theme or entity, as fields to add to a tool result (empty when there is none)."""
        if loaded._summaries is None:
            stored = loaded.workspace.get("summaries") or {}
            loaded._summaries = current_summaries(
                loaded.workspace, self.store.graph_data_for(loaded._path, loaded.triples), loaded.triples
            ) if stored.get("themes") or stored.get("entities") else {"themes": {}, "entities": {}}
        record = loaded._summaries["themes" if kind == "theme" else "entities"].get(key)
        if not record:
            return {}
        out = {"summary": record["text"], "summary_cites": record["cites"]}
        if record["stale"]:
            out["summary_out_of_date"] = True
        return out

    # ------------------------------------------------------------- read tools
    def list_collections(self):
        graphs = self.store.list_graphs()
        return {"graphs_dir": self.store.graphs_dir, "count": len(graphs),
                "collections": [{"name": g["name"], "entities": g["nodes"], "claims": g["triples"],
                                 "inferred_claims": g["inferred"], "documents": g["documents"],
                                 "modified": g["modified"]} for g in graphs]}

    def overview(self, collection):
        loaded = self._load(collection)
        meta = loaded.graph["meta"]
        themes = [dict({"name": c.get("name") or f"Community {c['id'] + 1}", "entities": c["size"], "central": c["top"][:5]},
                       **self._summary(loaded, "theme", (c["top"] or [""])[0]))
                  for c in sorted(meta["communities"], key=lambda c: -c["size"])]
        documents = [d["name"] for d in loaded.workspace.get("documents", [])] or [d for d in meta["documents"] if d]
        return {"collection": collection, "entities": meta["stats"]["nodes"],
                "extracted_claims": meta["stats"]["original_edges"], "inferred_claims": meta["stats"]["inferred_edges"],
                "documents": documents, "entity_types": {t["type"]: t["count"] for t in meta["types"]},
                "central_entities": [self._entity(loaded, n) for n in loaded.index.entities[:15]],
                "themes": themes}

    def _search(self, loaded, query, limit):
        q = query.casefold().strip()
        scored = {}

        def offer(name, score, match):
            if name not in scored or score < scored[name][0]:
                scored[name] = (score, match)

        if q:
            for lowered, name in loaded.index.names.items():
                match = "name" if lowered == name.casefold() else "alias"
                if lowered == q:
                    offer(name, 0, match)
                elif lowered.startswith(q):
                    offer(name, 1, match)
                elif q in lowered:
                    offer(name, 2, match)
            for name in match_entities(loaded.index, query, limit):
                offer(name, 3, "words")
            for i in passage_search(loaded.index, query)[:limit]:
                for side in ("subject", "object"):
                    offer(loaded.triples[i][side], 4, "mentioned in a related claim")
        ranked = sorted(scored, key=lambda n: (scored[n][0], -loaded.index.degree.get(n, 0), n))[:limit]
        return [dict(self._entity(loaded, n), match=scored[n][1]) for n in ranked]

    def search_entities(self, collection, query, limit=10):
        loaded = self._load(collection)
        results = self._search(loaded, query, limit)
        out = {"collection": collection, "query": query, "count": len(results), "entities": results}
        if not results:
            out["hint"] = "No entity matched. Try a shorter name, or kg_get_overview to see what the collection covers."
        return out

    def get_entity(self, collection, entity, limit=30, offset=0, extracted_only=False):
        loaded = self._load(collection)
        name = self._resolve(loaded, entity)
        claims = [t for t in loaded.triples if name in (t["subject"], t["object"])
                  and not (extracted_only and t.get("inferred"))]
        claims.sort(key=lambda t: bool(t.get("inferred")))  # stable: extracted first, document order kept
        page = claims[offset:offset + limit]
        out = dict(self._entity(loaded, name), collection=collection, total_claims=len(claims), offset=offset,
                   claims=[dict(self._claim(t), direction="outgoing" if t["subject"] == name else "incoming") for t in page])
        theme = loaded.theme_of(name)
        if theme:
            out["theme"] = theme
        if not offset:
            out.update(self._summary(loaded, "entity", name))
        out["has_more"] = offset + len(page) < len(claims)
        if out["has_more"]:
            out["next_offset"] = offset + len(page)
        return out

    def find_path(self, collection, source, target, extracted_only=False):
        loaded = self._load(collection)
        a, b = self._resolve(loaded, source, "source entity"), self._resolve(loaded, target, "target entity")
        index = loaded.extracted_index if extracted_only else loaded.index
        path = shortest_path(index, a, b) if a in index.adjacency and b in index.adjacency else None
        if not path:
            hint = "No connection within 6 steps" + (" using extracted claims only; try extracted_only=false." if extracted_only else ".")
            return {"collection": collection, "found": False, "source": a, "target": b, "hint": hint}
        steps = [{"from": u, "to": v, "claims": [self._claim(index.triples[i]) for i in index.by_pair[(u, v)]]}
                 for u, v in zip(path, path[1:], strict=False)]
        return {"collection": collection, "found": True, "length": len(path) - 1, "path": path, "steps": steps,
                "note": "A path shows that entities are connected. It does not show that one caused the other."}

    def search_claims(self, collection, query, limit=20, extracted_only=False):
        loaded = self._load(collection)
        index = loaded.extracted_index if extracted_only else loaded.index
        seeds = match_entities(index, query)
        nearby = retrieve_subgraph(index, seeds, hops=1, max_triples=limit * 3)
        hits = passage_search(index, query)
        near = set(nearby)
        # Claims that both mention the question's words and touch its entities come first.
        ordered = [i for i in hits if i in near] + [i for i in hits if i not in near] + nearby
        chosen = list(dict.fromkeys(ordered))[:limit]
        out = {"collection": collection, "query": query, "matched_entities": seeds, "count": len(chosen),
               "claims": [self._claim(index.triples[i]) for i in chosen]}
        if not chosen:
            out["hint"] = "Nothing matched. Try different words, or kg_get_overview to see what the collection covers."
        return out

    def get_claim(self, collection, claim_id):
        loaded = self._load(collection)
        t = loaded.by_id.get((claim_id or "").strip())
        if t is None:
            raise ToolFailure(f"No claim with id {claim_id!r}. Claim ids come from kg_search_claims, "
                              f"kg_get_entity and kg_find_path, and change if the claim is re-extracted.")
        return dict(self._claim(t, full=True), collection=collection)

    # ------------------------------------------------------------ write tools
    def _document(self, name, text):
        name, text = (name or "").strip(), text or ""
        if not name or "/" in name or "\\" in name:
            raise ToolFailure("Give the document a plain name without slashes, for example 'meeting-notes.md'.")
        if not text.strip():
            raise ToolFailure("The document text is empty.")
        return name, text

    def _existing(self, collection):
        """``(path, workspace)`` of an existing collection, or ``(None, empty workspace)`` for a new valid name."""
        collection = (collection or "").strip()
        try:
            path = self.store.path_for(collection)
        except KeyError:
            if not _SAFE_NAME.match(collection) or collection.endswith((".workspace", ".meta")):
                raise ToolFailure("A new collection name may use letters, digits, spaces, dots, dashes and "
                                  "underscores, and must start with a letter or digit.") from None
            return None, empty_workspace(collection)
        return path, load_workspace(path)

    def preview_document(self, collection, name, text):
        name, text = self._document(name, text)
        path, workspace = self._existing(collection)
        try:
            diff = preview_documents(workspace, [(name, text)])
        except WorkspaceError as e:
            raise ToolFailure(str(e)) from e
        change = next(k for k in ("added", "updated", "unchanged") if diff[k])
        chunking = self.config.get("chunking", {})
        chunks = len(passage_chunks(document_record(name, text)["passages"], chunking.get("chunk_size", 500),
                                    chunking.get("overlap", 50))) if change != "unchanged" else 0
        return {"collection": collection, "collection_exists": path is not None, "document": name, "change": change,
                "model_requests_for_extraction": chunks, "can_add": self.can_extract,
                "note": {"added": "New document.", "unchanged": "Identical to the stored document; adding it does nothing.",
                         "updated": "A document with this name exists with different text. Adding it replaces that "
                                    "document's claims; pass replace=true to kg_add_document."}[change]}

    def add_document(self, collection, name, text, replace=False, progress=None):
        if self.read_only:
            raise ToolFailure("This server was started with --read-only, so collections cannot be changed.")
        if not self.can_extract:
            raise ToolFailure("Adding a document needs a model. Start graph-mcp with --config pointing at a "
                              "config.toml that sets [llm] model and base_url.")
        name, text = self._document(name, text)
        with self.store.mutation_lock:
            path, workspace = self._existing(collection)
            try:
                diff = preview_documents(workspace, [(name, text)])
            except WorkspaceError as e:
                raise ToolFailure(str(e)) from e
            if diff["unchanged"]:
                return {"collection": collection, "document": name, "change": "unchanged",
                        "note": "Identical to the stored document; nothing was extracted or written."}
            if diff["updated"] and not replace:
                raise ToolFailure(f"{name!r} already exists in {collection!r} with different text. Pass replace=true "
                                  f"to replace its claims, or use a different document name to keep both.")
            run = RunContext(callback=(lambda s: progress(s["chunks_done"], s["chunks_total"])) if progress else None)
            try:
                if path is None:
                    # Same rule as the browser: collections keep names as extracted; merges are reviewed, not automatic.
                    scoped = copy.deepcopy(self.config)
                    scoped.setdefault("standardization", {})["enabled"] = False
                    triples = process_documents(scoped, [(name, text)], run=run)
                    if not triples:
                        raise ToolFailure("The model found no claims in this text, so no collection was created.")
                    updated, diff = apply_document_update(workspace, [(name, text)], triples, run=run.snapshot())
                    updated["inferred"] = [t for t in triples if t.get("inferred")]
                    self.store.save(collection, updated)
                else:
                    updated, diff = update_collection(workspace, [(name, text)], self.config, run=run)
                    self.store.save(collection, updated, workspace.get("revision", 0))
            except LLMError as e:
                raise ToolFailure(f"Extraction failed and nothing was written: {e} Calling again reuses the "
                                  f"chunks that already succeeded.") from e
            except WorkspaceError as e:
                raise ToolFailure(str(e)) from e
        active = projected_claims(updated)
        examples = [self._claim(t) for t in active if any(o.get("document") == name for o in origins_for(t))][:5]
        snapshot = run.snapshot()
        return {"collection": collection, "created_collection": path is None, "document": name,
                "change": "updated" if diff["updated"] else "added",
                "new_claims": diff.get("new_claims", 0), "removed_claims": diff.get("removed_claims", 0),
                "claims_now": sum(1 for t in active if not t.get("inferred")),
                "inferred_claims_now": sum(1 for t in active if t.get("inferred")),
                "entities_now": len({t[k] for t in active for k in ("subject", "object")}),
                "examples": examples,
                "run": {"chunks": snapshot["chunks_total"], "cache_hits": snapshot["cache_hits"],
                        "seconds": snapshot["elapsed_seconds"], "tokens": snapshot["usage"].get("total_tokens")}}


    # ------------------------------------------------------------ corrections
    def suggest_merges(self, collection, limit=10):
        loaded = self._load(collection)
        found = suggest_merges(loaded.workspace, limit=max(1, min(int(limit), 50)))
        return {"collection": collection, "count": len(found),
                "suggestions": [{"source": s["source"], "target": s["target"], "reason": s["reason"],
                                 "both_linked_to": s["shared"]} for s in found],
                "note": "Likely duplicates from names and shared links; no model was called. Merge with "
                        "kg_merge_entities(source, target) only when the passages show they are the same thing."}

    def _correct(self, collection, action, **body):
        if self.read_only:
            raise ToolFailure("This server was started with --read-only, so collections cannot be changed.")
        with self.store.mutation_lock:
            path = self._path(collection)
            try:
                workspace = load_workspace(path)
                set_correction(workspace, action, body)
                self.store.save(collection, workspace)
            except WorkspaceError as e:
                raise ToolFailure(str(e)) from e
        return self._load(collection)

    def edit_claim(self, collection, claim_id, fields=None, undo=False):
        claim_id = (claim_id or "").strip()
        if not undo and not fields:
            raise ToolFailure("Give at least one of subject, predicate, object, time or polarity, or undo=true.")
        try:
            after = self._correct(collection, "unedit", claim_id=claim_id) if undo else \
                self._correct(collection, "edit", claim_id=claim_id, fields=fields)
        except ToolFailure as e:
            if "Only an extracted claim" in str(e):
                raise ToolFailure(f"No extracted claim with id {claim_id!r}. Inferred claims cannot be edited; "
                                  f"reject them with kg_reject_claim instead.") from None
            raise
        shown = after.by_id.get(claim_id)
        out = {"collection": collection, "claim_id": claim_id, "status": "restored to the extracted wording" if undo else "edited",
               "claim": self._claim(shown) if shown else None,
               "note": "The extracted claim is kept; undo=true shows it again. An earlier passage check no longer applies."}
        if shown and shown.get("edited"):
            out["was"] = shown["edited"]
        return out

    def reject_claim(self, collection, claim_id, restore=False):
        claim_id = (claim_id or "").strip()
        before = self._load(collection)
        shown = before.by_id.get(claim_id)
        try:
            after = self._correct(collection, "restore" if restore else "reject", claim_id=claim_id)
        except ToolFailure as e:
            if "Unknown claim" in str(e):
                raise ToolFailure(f"No claim with id {claim_id!r}. Claim ids come from kg_search_claims, kg_get_entity "
                                  f"and kg_find_path.") from None
            raise
        shown = shown or after.by_id.get(claim_id)
        return {"collection": collection, "claim_id": claim_id, "status": "restored" if restore else "rejected",
                "claim": self._claim(shown) if shown else None, "claims_now": len(after.triples),
                "note": "The claim is kept in the workspace and can be brought back with restore=true." if not restore
                        else "The claim is active again."}

    def merge_entities(self, collection, source, target="", undo=False):
        loaded = self._load(collection)
        if undo:
            merges = loaded.workspace.get("overrides", {}).get("merges", {})
            match = next((name for name in merges if name.casefold() == (source or "").strip().casefold()), None)
            if match is None:
                raise ToolFailure(f"{source!r} is not merged into anything. Merged names: {', '.join(sorted(merges)) or 'none'}.")
            self._correct(collection, "unmerge", source=match)
            return {"collection": collection, "status": "unmerged", "source": match, "was_merged_into": merges[match]}
        source, target = self._resolve(loaded, source, "source entity"), self._resolve(loaded, target, "target entity")
        if source == target:
            raise ToolFailure("Source and target are the same entity.")
        after = self._correct(collection, "merge", source=source, target=target)
        return {"collection": collection, "status": "merged", "source": source, "target": target,
                "entity": self._entity(after, target),
                "note": f"Every claim about {source!r} now reads {target!r}; {source!r} is kept as an alias. "
                        f"Undo with undo=true and source={source!r}."}

    def read_file(self, path):
        """``(name, text)`` for a file inside one of the allowed folders."""
        if not self.allow_dirs:
            raise ToolFailure("Reading files by path is off. Start graph-mcp with --allow-dir DIR for each folder "
                              "documents may be read from.")
        real = os.path.realpath(os.path.expanduser((path or "").strip()))
        if not any(os.path.commonpath([real, allowed]) == allowed for allowed in self.allow_dirs):
            raise ToolFailure(f"{path!r} is outside the folders this server may read: {', '.join(self.allow_dirs)}.")
        if not os.path.isfile(real):
            raise ToolFailure(f"There is no file at {path!r}.")
        try:
            text = read_input_text(real)
        except InputError as e:
            raise ToolFailure(str(e)) from e
        return os.path.basename(real), text

    def preview_file(self, collection, path):
        name, text = self.read_file(path)
        return dict(self.preview_document(collection, name, text), characters=len(text))

    def add_file(self, collection, path, replace=False, progress=None):
        name, text = self.read_file(path)
        return self.add_document(collection, name, text, replace, progress)


def create_server(collections: Collections):
    """Build the MCP server around a :class:`Collections` instance."""
    try:
        import anyio
        from mcp.server.mcpserver import Context, MCPServer
        from mcp.server.mcpserver.exceptions import ToolError
        from mcp.types import ToolAnnotations
        from pydantic import Field
    except ImportError as e:
        raise SystemExit("graph-mcp needs the optional MCP dependency: pip install 'ai-knowledge-graph[mcp]'") from e

    server = MCPServer("knowledge_graph_mcp", title="AI Knowledge Graph", instructions=INSTRUCTIONS, version=__version__,
                       website_url="https://github.com/robert-mcdermott/ai-knowledge-graph")
    read = lambda title: ToolAnnotations(title=title, read_only_hint=True, destructive_hint=False,  # noqa: E731
                                         idempotent_hint=True, open_world_hint=False)

    def call(method, *args, **kwargs):
        try:
            return method(*args, **kwargs)
        except ToolFailure as e:
            raise ToolError(str(e)) from e

    Collection = Annotated[str, Field(description="Collection name, as returned by kg_list_collections.")]
    ExtractedOnly = Annotated[bool, Field(description="Leave out inferred claims; use only what the documents state.")]

    @server.tool(annotations=read("List knowledge collections"))
    def kg_list_collections() -> dict[str, Any]:
        """List the knowledge collections available, with their size. Call this first."""
        return call(collections.list_collections)

    @server.tool(annotations=read("Collection overview"))
    def kg_get_overview(collection: Collection) -> dict[str, Any]:
        """Summarize one collection: its documents, themes (communities of related entities), most
        connected entities, and entity types. Use it to see what a collection covers before searching.
        A theme may carry a stored `summary`: model-written sentences whose [n] marks are claim ids in
        `summary_cites` (open one with kg_get_claim). `summary_out_of_date` means the claims changed since."""
        return call(collections.overview, collection)

    @server.tool(annotations=read("Search entities"))
    def kg_search_entities(
        collection: Collection,
        query: Annotated[str, Field(description="A name, part of a name, or a few words, e.g. 'Curie' or 'radium research'.", min_length=1)],
        limit: Annotated[int, Field(description="Maximum entities to return.", ge=1, le=50)] = 10,
    ) -> dict[str, Any]:
        """Find entities by name, alias or related words. Returns exact names to pass to kg_get_entity
        and kg_find_path, best match first, with each entity's type and number of connections."""
        return call(collections.search_entities, collection, query, limit)

    @server.tool(annotations=read("Entity details"))
    def kg_get_entity(
        collection: Collection,
        entity: Annotated[str, Field(description="Entity name or alias (case-insensitive).", min_length=1)],
        limit: Annotated[int, Field(description="Maximum claims to return.", ge=1, le=100)] = 30,
        offset: Annotated[int, Field(description="Claims to skip, for paging.", ge=0)] = 0,
        extracted_only: ExtractedOnly = False,
    ) -> dict[str, Any]:
        """Everything the collection says about one entity: each claim it is the subject or object of,
        with dates, the first source passage, and whether the claim was extracted or inferred."""
        return call(collections.get_entity, collection, entity, limit, offset, extracted_only)

    @server.tool(annotations=read("Search claims"))
    def kg_search_claims(
        collection: Collection,
        query: Annotated[str, Field(description="A question or topic in plain words, e.g. 'Who isolated radium, and when?'", min_length=1)],
        limit: Annotated[int, Field(description="Maximum claims to return.", ge=1, le=100)] = 20,
        extracted_only: ExtractedOnly = False,
    ) -> dict[str, Any]:
        """Retrieve the claims most relevant to a question, with source passages. Matches entity names,
        aliases and the words of the source passages. Use the returned claims to answer the question
        and cite them; this tool does not write an answer itself."""
        return call(collections.search_claims, collection, query, limit, extracted_only)

    @server.tool(annotations=read("Find a connection"))
    def kg_find_path(
        collection: Collection,
        source: Annotated[str, Field(description="Entity name or alias to start from.", min_length=1)],
        target: Annotated[str, Field(description="Entity name or alias to reach.", min_length=1)],
        extracted_only: ExtractedOnly = False,
    ) -> dict[str, Any]:
        """Show how two entities are connected: the shortest chain of entities between them (up to 6
        steps) and the claims linking each pair along the way."""
        return call(collections.find_path, collection, source, target, extracted_only)

    @server.tool(annotations=read("Claim evidence"))
    def kg_get_claim(
        collection: Collection,
        claim_id: Annotated[str, Field(description="A claim id from another tool's result, e.g. 'claim_3f2a…'.", min_length=1)],
    ) -> dict[str, Any]:
        """Return one claim with every source passage that supports it: document, page, character
        offsets and full text. Use it to quote or check the evidence."""
        return call(collections.get_claim, collection, claim_id)

    @server.tool(annotations=read("Preview adding a document"))
    def kg_preview_document(
        collection: Annotated[str, Field(description="Existing collection, or a name for a new one.")],
        name: Annotated[str, Field(description="Document name; it identifies the document within the collection.")],
        text: Annotated[str, Field(description="The document's full text.")],
    ) -> dict[str, Any]:
        """Check what adding a document would do, without calling the model or writing anything: whether
        it is new, a changed version of a stored document, or identical, and how many model requests
        extraction would take."""
        return call(collections.preview_document, collection, name, text)

    @server.tool(annotations=read("Suggest duplicate entities"))
    def kg_suggest_merges(
        collection: Collection,
        limit: Annotated[int, Field(description="Most suggestions to return.", ge=1, le=50)] = 10,
    ) -> dict[str, Any]:
        """List pairs of entity names that are probably the same thing (one a shorter form of the other,
        a small spelling difference, or a claim saying one is called the other), best first, with the
        reason and what both are linked to. Makes no model call and changes nothing."""
        return call(collections.suggest_merges, collection, limit)

    if collections.allow_dirs:
        @server.tool(annotations=read("Preview adding a file"))
        def kg_preview_file(
            collection: Annotated[str, Field(description="Existing collection, or a name for a new one.")],
            path: Annotated[str, Field(description="Path of a .txt, .md, .pdf or .docx file inside a folder the server was started with.")],
        ) -> dict[str, Any]:
            """Check what adding a file would do, without calling the model or writing anything."""
            return call(collections.preview_file, collection, path)

    if not collections.read_only:
        change = lambda title: ToolAnnotations(title=title, read_only_hint=False, destructive_hint=False,  # noqa: E731
                                               idempotent_hint=True, open_world_hint=False)

        @server.tool(annotations=change("Reject or restore a claim"))
        def kg_reject_claim(
            collection: Collection,
            claim_id: Annotated[str, Field(description="Claim id from kg_search_claims, kg_get_entity or kg_find_path.")],
            restore: Annotated[bool, Field(description="Bring a rejected claim back instead of rejecting it.")] = False,
        ) -> dict[str, Any]:
            """Mark a claim as wrong so it leaves the graph, or restore one. The claim and its evidence stay
            in the workspace, so this can be undone. Use it when the source passage does not support the
            claim; read the passage with kg_get_claim first."""
            return call(collections.reject_claim, collection, claim_id, restore)

        @server.tool(annotations=change("Correct a claim's wording"))
        def kg_edit_claim(
            collection: Collection,
            claim_id: Annotated[str, Field(description="Claim id from kg_search_claims, kg_get_entity or kg_find_path.")],
            predicate: Annotated[str, Field(description="New predicate; leave empty to keep it.")] = "",
            object: Annotated[str, Field(description="New object; leave empty to keep it.")] = "",  # noqa: A002
            subject: Annotated[str, Field(description="New subject; leave empty to keep it.")] = "",
            time: Annotated[str | None, Field(description="New date as the passage writes it; \"\" removes the date; omit to keep it.")] = None,
            polarity: Annotated[str, Field(description="positive, negative or uncertain; leave empty to keep it.")] = "",
            undo: Annotated[bool, Field(description="Remove the edit and show the claim as it was extracted.")] = False,
        ) -> dict[str, Any]:
            """Correct what an extracted claim says so that it matches its source passage, or undo that.
            The extracted claim is kept in the workspace and the edit lies over it. Read the passage with
            kg_get_claim first, change as little as possible, and prefer kg_reject_claim when the passage
            does not make the claim at all."""
            fields = {k: v for k, v in (("subject", subject), ("predicate", predicate), ("object", object), ("polarity", polarity)) if v}
            if time is not None:
                fields["time"] = time
            return call(collections.edit_claim, collection, claim_id, fields, undo)

        @server.tool(annotations=change("Merge two entity names"))
        def kg_merge_entities(
            collection: Collection,
            source: Annotated[str, Field(description="The name to fold in (it becomes an alias).")],
            target: Annotated[str, Field(description="The name to keep. Not needed with undo=true.")] = "",
            undo: Annotated[bool, Field(description="Undo an earlier merge of `source`.")] = False,
        ) -> dict[str, Any]:
            """Say that two names are the same thing: every claim about `source` then reads `target`, and
            `source` is kept as an alias. Reversible with undo=true. kg_suggest_merges lists likely pairs."""
            return call(collections.merge_entities, collection, source, target, undo)

        if collections.allow_dirs:
            @server.tool(annotations=ToolAnnotations(title="Add a file", read_only_hint=False, destructive_hint=True,
                                                     idempotent_hint=True, open_world_hint=True))
            async def kg_add_file(
                collection: Annotated[str, Field(description="Existing collection, or a name for a new one.")],
                path: Annotated[str, Field(description="Path of a .txt, .md, .pdf or .docx file inside a folder the server was started with.")],
                ctx: Context,
                replace: Annotated[bool, Field(description="Allow replacing a stored document that has this file name but different text.")] = False,
            ) -> dict[str, Any]:
                """Read a file from an allowed folder, extract claims from it and add them to a collection.
                The document is named after the file. Sends the text to the user's configured model and can
                take a minute or more. If extraction fails, nothing is written."""
                def progress(done, total):
                    try:
                        anyio.from_thread.run(ctx.report_progress, done, total)
                    except Exception:  # progress is a courtesy; never fail the extraction over it
                        pass

                try:
                    return await anyio.to_thread.run_sync(lambda: collections.add_file(collection, path, replace, progress))
                except ToolFailure as e:
                    raise ToolError(str(e)) from e

        @server.tool(annotations=ToolAnnotations(title="Add a document", read_only_hint=False, destructive_hint=True,
                                                 idempotent_hint=True, open_world_hint=True))
        async def kg_add_document(
            collection: Annotated[str, Field(description="Existing collection, or a name for a new one.")],
            name: Annotated[str, Field(description="Document name, e.g. 'meeting-notes-2026-12-01.md'. Reusing a name updates that document.")],
            text: Annotated[str, Field(description="The document's full text.")],
            ctx: Context,
            replace: Annotated[bool, Field(description="Allow replacing a stored document that has this name but different text.")] = False,
        ) -> dict[str, Any]:
            """Extract claims from a document and add them to a collection (created if it does not exist).
            Sends the text to the user's configured model and can take a minute or more. Identical text is
            a no-op; a changed document with the same name needs replace=true and replaces that
            document's claims. If extraction fails, nothing is written."""
            def progress(done, total):
                try:
                    anyio.from_thread.run(ctx.report_progress, done, total)
                except Exception:  # progress is a courtesy; never fail the extraction over it
                    pass

            def work():
                return collections.add_document(collection, name, text, replace, progress)

            try:
                return await anyio.to_thread.run_sync(work)
            except ToolFailure as e:
                raise ToolError(str(e)) from e

    return server


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="graph-mcp", description="MCP server (stdio) that lets Claude and other agents query local knowledge collections")
    parser.add_argument("--graphs", default="out", metavar="DIR", help="Directory containing the .json collections (default: out)")
    parser.add_argument("--config", default="config.toml",
                        help="Configuration file; its [llm] section is only needed for kg_add_document")
    parser.add_argument("--read-only", action="store_true",
                        help="Do not offer the tools that change a collection (add a document or file, reject a claim, merge names)")
    parser.add_argument("--allow-dir", action="append", default=[], metavar="DIR",
                        help="A folder whose .txt, .md, .pdf and .docx files may be added by path (repeatable). "
                             "Without it, documents can only be passed as text")
    parser.add_argument("--check", action="store_true",
                        help="Print the collections found and the tools offered, then exit (does not start the server)")
    args = parser.parse_args(argv)

    # stdout carries the protocol, so everything else goes to stderr.
    configure_logging(logging.WARNING, stream=sys.stderr)
    config = load_config(args.config) if os.path.exists(args.config) else None
    if config is None and not args.read_only:
        print(f"graph-mcp: no usable configuration at {args.config}; serving read tools only "
              f"(kg_add_document will explain how to enable it).", file=sys.stderr)
    if config:
        # A client may start the server from any directory; keep the reply cache next to the config file.
        cache_dir = config["llm"].get("cache_dir")
        if cache_dir and not os.path.isabs(cache_dir):
            config["llm"]["cache_dir"] = os.path.join(os.path.dirname(os.path.abspath(args.config)), cache_dir)
    graphs_dir = os.path.abspath(args.graphs)
    os.makedirs(graphs_dir, exist_ok=True)
    collections = Collections(graphs_dir, config, read_only=args.read_only, allow_dirs=args.allow_dir)
    server = create_server(collections)
    if args.check:
        print(describe(collections, server))
        return
    server.run("stdio")


def describe(collections, server):
    """What a client would find on connecting: the collections and the tools, as text."""
    import asyncio

    from mcp import Client

    async def tool_names():
        async with Client(server) as client:
            return [tool.name for tool in (await client.list_tools()).tools]

    found = collections.list_collections()
    lines = [f"Collections in {found['graphs_dir']}: {found['count']}"]
    lines += [f"  {c['name']}: {c['entities']} entities, {c['claims']} claims, {c['documents']} documents"
              for c in found["collections"]]
    names = asyncio.run(tool_names())
    lines.append(f"Tools: {', '.join(names)}")
    if "kg_add_document" not in names:
        lines.append("kg_add_document is off (--read-only).")
    elif not collections.can_extract:
        lines.append("kg_add_document will ask for a configuration: no usable [llm] settings were found.")
    else:
        lines.append(f"kg_add_document uses {collections.config['llm']['model']}.")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
