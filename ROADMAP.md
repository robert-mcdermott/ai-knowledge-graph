# Roadmap

Where the project is going after 0.9. Each item is a checkbox so this file can be worked through
in order; tick items off as they land and move them to [CHANGELOG.md](CHANGELOG.md) at release.

The constraints that shaped earlier releases still hold: a small Python core, any
OpenAI-compatible model, collections stored as local files, and a portable offline HTML page.

## Where things stand (0.9)

Shipped: evidence-linked extraction, persistent collections with change previews, reversible
corrections, saved views and offline stories, extraction profiles, `graph-chat`, `graph-serve`,
and a five-sample gallery regenerated with source passages and dates.

Known gaps, in rough order of how much they limit people:

- **Collections do not resolve entities across documents.** Automatic standardization is off for
  collections, so "Marie Curie" in one file and "Mme Curie" in another stay separate until
  someone merges them by hand.
- **Very large graphs are slow to open.** Themes are grouped into circles once the layout is done,
  so the first view is readable, but the full layout is still computed first.
- **Retrieval is keyword-based**, in chat and in the MCP tools. It matches names, aliases and
  passage terms. A paraphrase that shares no word with the text can miss in a large collection, and chat detects "overview" questions with a
  fixed phrase list.
- **Communities created by an update are not named.** Corrections and updates keep the names of
  communities that still match, but make no model call to name new ones.
- **Checked inference is only as good as the checking model.** A model's proposal is now kept
  only when it cites a supporting passage, which removed the false claims from the samples. Some
  loose ones remain ("The Industrial Revolution triggered migration"), and dropping unsupported
  links left more of each graph disconnected (83 to 98 % of a sample is reachable from its hub,
  down from 96 to 100 %).
- **Inference is recomputed from scratch** whenever a document in a collection changes.
- **A linked passage is not a verified claim.** Extraction checks that the cited passage exists,
  not that it supports the claim.
- **The explorer's script and styles are dense.** `explorer.js.j2`, `workspace.css.j2`, and the
  library and job templates are written as long single lines.

## Current focus: quality, appearance and correctness

Publishing to PyPI and a Docker image are set aside for now. The priority is that what the
application shows is right and reads well.

- [x] Compare models and chunk sizes on a text read claim by claim; set defaults from the result
- [x] Stricter naming and predicate rules in the extraction prompt; merge reworded duplicate claims
- [x] Explorer: zoom-dependent labels, readable overview, own controls, shape key, relationship filter
- [x] Detect the language of a text, so a Spanish document is not extracted partly in English
      when `extraction.language` is left on "auto" (five languages; others still need the setting)
- [x] Reconnect small groups of entities honestly: links proposed from the group's own passages and
      their neighbours, then checked (Manhattan Project 40 groups to 20, Apollo 8 to 5)
- [ ] The groups still separate: coffee has 13 and the Industrial Revolutions 14, mostly pairs the
      text never ties to anything else; run the passage step again after the taxonomy rule
- [x] Merge claims that say the same thing with different objects across a chunk boundary
      ("was one of | first humans to leave Earth orbit" and "was among first humans to leave | Earth orbit"),
      when they cite the same passage
- [x] The same, when the two readings cite different passages ("about 75,000 residents" / "75,000 residents")
- [x] Library and review flow of `graph-serve` checked on the 640-entity collection: reject,
      restore and merge each save in well under a second and keep nearly all theme names
- [x] Browser flow tested against a live model: paste, preview, build, update, review and apply
- [x] A hand-written answer key and scorer for the Marie Curie text (`scripts/evaluate.py`)
- [x] A second answer key (Apollo Program), so a prompt or model change is scored on more than one text
- [ ] Answer keys for the remaining samples, one of them not in English
- [x] A question set that scores chat retrieval without a model (`scripts/evaluate_retrieval.py`)
- [x] Dates as values, not entities: a date said of an entity is listed on it instead of drawn as a node
- [x] A way to correct an entity's type in review
- [ ] Entity types the model gets wrong ("Apollo 11" as technology): fewer wrong in the first place

## Interface, for 0.13

From a walk through the library and graph pages in December 2026. Mocked up first, then built.

Graph page:

- [x] Toolbar with an order of importance: Explore, Ask, Review and Timeline in view with icons, the rest in one menu;
      one row on a phone
- [x] Chat as a full-height side panel, with questions suggested from the graph's themes and a copy button
- [x] No overlapping labels: when two collide the less connected one is hidden and shown on hover
- [x] A hover card with an entity's type, summary and main connections
- [x] A table view of the claims that sorts and filters, with their sources; also the base for comparing documents

Library page:

- [x] Rename, delete, download, search and sort collections; deleting asks first and moves the files to a trash folder
- [x] Cards that differ: a small preview of the graph and its main themes
- [x] A shorter form: one drop area for files, text or a link, with the other settings under "Options"

Both:

- [x] A tab icon, names for controls that screen readers use, keyboard focus kept in open panels, and less motion
      for people who ask for it

## Phase 1: three signature features

### 1. MCP server (`graph-mcp`)

Let Claude and other agents use a collection as a knowledge source.

- [x] `graph-mcp` entry point behind an `[mcp]` extra, serving one graphs directory over stdio
- [x] Read tools: list collections, overview, search entities, entity details, search claims,
      shortest path, claim evidence (reusing the pure functions in `query.py`)
- [x] Write tools: preview a document (no model call) and add one to a collection
- [x] Setup for Claude Code and Claude Desktop in the README and [docs/MCP.md](docs/MCP.md)
- [x] Tests against a fake model, in process and through an MCP client
- [x] Accept a file path for PDF and DOCX, limited to directories the user names at start-up (`--allow-dir`)
- [x] Corrections as tools: reject a claim, merge two names, list likely duplicates
- [ ] A set of evaluation questions over the sample collections to measure how well agents use the tools

### 2. Timeline and source reader

Most claims in the new samples carry a date (57 of 98 for Marie Curie). Use them.

- [x] Read a starting year from `time` values ("July 1895", "before 1894", "late 18th century"),
      keeping the original text
- [x] Time slider in the explorer that shows the graph up to a year, with play and pause
- [x] Finer than a year: months and days are read from dates, and the timeline steps by month when
      enough claims name one
- [x] Steps by day when several claims name a day
- [ ] Ranges with an end ("1965–1966" ends in 1966)
- [x] Source reader: the full document with each claim's passage highlighted, using the stored
      character offsets; clicking a passage lists its claims and selects them in the graph
- [x] Both work in the offline HTML page

### 3. Merge suggestions

Close the cross-document gap without giving up reversible, reviewed merges.

- [x] Candidate pairs from name similarity, shared neighbours and naming claims
- [ ] Optional embeddings from the configured endpoint's `/v1/embeddings`, stored in a sidecar,
      used for candidates when available
- [x] Review queue in the browser: merge or "keep separate"
- [x] Keyboard shortcuts for the queue
- [x] "Keep separate" decisions stored so a pair is not suggested again
- [ ] Reuse the embeddings for semantic entity search and chat retrieval

## Phase 2: reach and depth

- [ ] Publish to PyPI so `uvx --from ai-knowledge-graph graph-serve` works; add a Docker image (set aside for now)
- [x] Streaming chat answers, with the cited claims highlighted on the graph as they arrive
- [x] Cited, model-written summaries per entity and per community, stored in the workspace and
      marked out of date when their claims change
- [x] Offer "summarize all" in the browser
- [ ] Summaries of a document
- [x] Obsidian vault export (one note per entity with wikilinks and source passages)
- [x] Ingest a web page by URL (static pages; a page drawn by JavaScript is refused with a reason)
- [x] Make inference trustworthy: check each model-proposed claim against the passages about its
      entities, stop the taxonomy rule treating a word after a preposition as the head, and drop
      "is" and "related to" proposals
- [x] Give the bridging prompt the passages, so its proposals start from the text
- [ ] Do the same for the hub and within-community prompts, and try a quoted-span requirement for the check
- [x] Give each chunk the sentences before it and the document's opening sentence as context
- [ ] Outside material: on five web pages of different kinds the claim check still doubts about 4% of
      claims (under 1% on the examples). What remains is mostly conditions dropped from technical
      statements, roles reversed, and lists read as sentences; try a larger model, a repair pass
      that applies suggested fixes for review in bulk, and answer keys for two of these pages
- [ ] Carry the entity names seen so far into each chunk's prompt, so naming stays consistent
      at extraction time
- [ ] Recompute inference only for the part of the graph a document change touched
- [ ] Structured output (`json_schema`) where the endpoint supports it, to cut malformed chunks
      (the Ollama cloud models tried here ignore the schema, so it needs an endpoint that honours it to test)

## Phase 3: scale and health

- [x] Collapse communities into expandable super-nodes above a node-count threshold
- [ ] Group the themes of a very large graph before laying it out, so a 5,000-entity page opens quickly
- [ ] Typed data model (`Triple`, `Evidence`, `Workspace`) in place of plain dicts
- [ ] Move the explorer script and styles into readable source files
- [ ] Browser tests for search, path, filter, evidence, review and story export
- [ ] A small annotated evaluation corpus to compare models, prompts and profiles on claim
      accuracy and citation support
- [x] Optional check of whether a cited passage supports its claim (`--verify`), with the doubted
      claims listed for review
- [x] Let the check see the sentence that introduces a name used far from the passage
- [x] Edit a claim instead of only rejecting it, and let the model suggest the corrected wording
- [ ] Check inferred claims again after a merge or an edit changes what they rest on
- [x] Keep a server restart from losing jobs and pending previews

## Housekeeping

- [x] Shipped `config.toml`: `chunk_size` is 400 after the chunk-size comparison; `concurrency = 1`
      stays, with a comment, because local servers often rate-limit
- [x] The legacy shims `generate-graph.py`, `json_to_html.py` and `requirements.txt` stay, and the
      README says they exist for old instructions
- [x] Sample collections are tracked files: `graph-serve --read-only` serves them without allowing
      corrections, saved views or updates, and the README uses it

## Open issues and pull requests

| Item | Plan |
|---|---|
| #24 parallel Leiden | Optional extra if someone needs it; Louvain from networkx stays the default |
| #23 xllamacpp for valid JSON | Declined as a dependency; structured output (Phase 2) covers the need |
| #12 graphs for code projects | Out of scope for prompts aimed at prose; answer and close |
| #11 graph readability | Largely addressed by the 0.7 explorer; community collapsing (Phase 3) finishes it |
| #8 API cannot be requested | Ask for details; `generate-graph --check` now reports connection errors |
| #20 collaboration | Personal decision; no code action |
| PR #22 web interface | Superseded by `graph-serve`; close with thanks |
| PR #16 Gemini config example | Merge as documentation in `docs/CONFIGURATION.md` |

## History

The v0.7 improvement plan and the September 2026 product review that led to 0.9 were removed
from the tree when this file replaced them. Both remain in git history:
`git show 4b50d31:IMPROVEMENT_PLAN.md` and `git show 4b50d31:REVIEW_RECOMMENDATIONS.md`.
