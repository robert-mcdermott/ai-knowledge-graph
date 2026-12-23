# Changelog

## 0.13.0 — a new interface, checked claims, and summaries

### Added

- **A new graph page.** One row holds what matters most: **Explore**, **Ask**, **Review** and **Timeline**. Everything else moved into one menu behind the three dots, with its keyboard shortcut beside it. Explore is a full-height list of themes, with the open theme's summary. Every map control is still there, and physics has a button of its own beside the zoom.
- **Claims as a table.** Switch from **Map** to **Claims** (`v`) to read every claim in rows, with whether it was stated or inferred, its check result and its passage. Sort by any column; filter by words, theme, entity type, relationship, check result or document; download the rows you see as CSV. It works in the offline pages too.
- **Ask, beside the map.** Chat is a full-height panel that takes its width from the map instead of covering it. It suggests questions, before the first one and after each answer, made from the graph without a model request. Citations are numbered 1, 2, 3 in the order they appear, and each source shows its passage. **Copy answer** and **Save as story** are under every answer.
- **Hover card.** Rest the pointer on an entity to see its type, theme, summary and main connections.
- **A new library page.** Each collection has a card with a small drawing of its graph and its main themes. Search and sort the cards; rename, download or delete a collection from its card. Deleting asks first and moves the files to a `.trash` folder, so nothing is erased. The form for a new collection is one drop area and one field for text or a web link, with the rest under **Options**.
- **Phones.** The panels are tabs at the bottom and open as sheets, a selected entity stays visible above its sheet, and claims read as cards.
- **Easier to use without a mouse or with a screen reader.** Every control has a name, opening a panel moves the focus into it and closing returns it, `Esc` closes what is on top, and the pages do without animation when the system asks for less motion. Every page has a tab icon.
- **Chunks are read in context.** A chunk that begins "She bequeathed him the heirlooms" cannot say who she is, and the model either guessed or invented a placeholder ("unnamed woman"). Each chunk after the first now comes with the document's name, its opening sentence and the three sentences before the chunk, marked as context that may not be extracted from or cited. The text is taken from the document itself, so chunks are still extracted in parallel and cached replies stay valid for unchanged documents.
- **Extraction rules for claims that mislead when read alone.** Found by building graphs from web pages the examples never covered (a biography, a German article, an organisation's page, API documentation, a research article) and reading what the claim check doubted. The prompt now asks for claims that are true on their own: a sentence with three parts becomes two simple claims, with the receiver of a gift or prize as the subject, and a third part stays in the predicate only when nothing simpler is true ("introduced Ada to | Charles Babbage"), a restriction or condition stays in the predicate ("is the default search engine in Russia for"), what someone argued goes under `attribution` instead of being stated as fact, plans and invitations are not reported as done, fiction about a real person is not reported as fact, a date is given only when it dates that claim, and placeholder names are not invented. Every passage about something named is expected to give at least one claim. With gemma4, 91 to 98% of the expected facts in the Marie Curie text are now found, up from 76 to 84%, and 86 to 89% in the Apollo text, up from 79 to 81%. DeepSeek finds 96 to 100% and 97 to 98%. No run produced a known error. The Apollo answer key (`data/eval/apollo-program.json`) is new and was written before looking at any output.
- **Numbered names are linked to what they belong to.** A text about the Apollo program seldom says that Apollo 16 was part of it, so a mission could end up cut off from everything else. When both names are in the graph, "Apollo 16" is now linked to "Apollo program" as an inferred "is part of" relationship; "Gemini 8" and "Project Gemini", or "programme Apollo" and "Apollo-Programm" in the other detected languages, work the same way. It follows from the names, needs no model, and runs before the model's own inference so that step starts from fewer separate groups. Turn it off with `taxonomy = false`.
- **Chat answers appear as they are written.** In `graph-serve`, an answer now streams into the chat panel instead of arriving all at once, and each claim it cites is selected on the graph as the citation appears. When the answer is complete the view moves to the cited entities, opening their themes if they were grouped. Every number in a grouped citation such as "[2, 47, 50]" now links to its claim. A model or proxy that cannot stream still answers in one piece. New endpoint `POST /api/chat/{name}/stream` (one JSON object per line) and `LLMClient.stream()`.
- **Corrections for agents.** `graph-mcp` gains `kg_reject_claim` (reject or restore a claim), `kg_merge_entities` (fold one name into another, or undo it) and `kg_suggest_merges` (likely duplicates, no model call). They make the same reversible corrections as the Review panel and are not offered with `--read-only`. The server's instructions tell the agent to correct only when the user asks or agrees.
- **Files for agents.** `graph-mcp --allow-dir DIR` (repeatable) adds `kg_preview_file` and `kg_add_file`, so an agent can add a `.txt`, `.md`, `.pdf` or `.docx` file by path. Only files inside those folders are read; a path that leaves them through `..` or a symbolic link is refused.
- **Timeline by day.** When at least five claims name a day, the timeline steps through days: the Manhattan Project example shows 6, 8 and 9 August 1945 as separate steps. A claim dated only by its month or year appears at the end of it ("up to the end of July 1945"). With at least five months and fewer days it steps by month; otherwise by year.
- **Edit a claim.** Until now a wrong claim could only be rejected. In `graph-serve`, **Edit this claim** in a claim's evidence panel changes its subject, predicate, object, date or polarity. The extracted claim is kept: the edit lies over it in the workspace, the panel shows what each field was, the Review panel lists **Edited claims**, and **Undo edit** brings the extracted wording back. The claim keeps its id, so citations and saved views still point at it. An edit ends an earlier passage check of that claim, marks summaries that used it as out of date, and is what the next `--verify` checks. Agents get the same correction as `kg_edit_claim`.
- **Suggest a fix.** For a claim the check doubted, **Suggest a fix** asks the model how the claim should read to match its passage (one request) and shows the proposed wording with exactly which fields change and why. **Use this** applies it as an edit, **Edit first** opens the form with it filled in, and nothing changes until you choose. The model may also answer that the claim should be rejected or kept. New endpoint `POST /api/fix/{name}`.
- **Check claims against their passages.** A claim links to a passage, but a model can cite a real passage for something the passage does not say. `generate-graph --verify` (with a new graph, or `--collection X.json --verify` for a collection as it stands) puts each extracted claim back to the model with its passages, the sentences just before them and the document's opening sentence, and asks whether they say it. The verdict is "supported", "partly" or "not supported", with a one-line reason; names that were merged into the claim's entity are given to the checker so "Hanford" in a passage supports a claim about "Hanford Engineer Works". One request covers eight claims, only claims without a current verdict are sent, and a verdict is dropped when its claim or passage changes. Nothing is removed. Doubted claims are listed first in the Review panel as **Claims to read again**, each with its reason and **Reject** / **Keep**; the claim's evidence panel shows the verdict, and an entity's details mark doubted claims. In `graph-serve`, **Check all claims** runs the check in saved steps and **Check against the passage** checks one claim. Chat is told which facts are doubted, and `graph-mcp` returns `passage_check` with each claim. When a name the claim uses does not appear in the passage, the checker is also shown the earlier sentence that introduces it ("Coffea canephora, known as robusta"). On the six examples the check doubts 10 of 1,357 claims; they are stored with the examples so the gallery shows them. The check is a second opinion from a model and is wrong in both directions at times.
- **Summarize all themes from the browser.** The Explore panel in `graph-serve` offers **Summarize N themes** when some of the largest themes have no current summary.
- **Cited summaries.** A theme or an entity can now carry a few sentences that say what the claims about it add up to. Each sentence ends with numbers that open the claims behind it, and only extracted claims are used. `generate-graph --summarize` writes one for each of the largest themes (`max_themes` under `[summaries]`, default 12; one model request each), and `generate-graph --collection X.json --summarize` does the same for a collection as it stands, without reading any document again. In `graph-serve`, **Write a summary** appears on the theme cards of the Explore panel and in an entity's details, and **Rewrite** asks again. Summaries are stored in the workspace, shown in the offline page, written in the collection's language, and marked "may be out of date" once the claims they were written from change. A reply without valid citations is refused. The six example collections carry them.
- **Summaries elsewhere.** `kg_get_overview` and `kg_get_entity` return a stored summary with the claim ids it cites, and the Obsidian export puts it at the top of the entity's note and under each theme in the index.
- **A restart no longer loses jobs.** `graph-serve` keeps each job in `.jobs/` inside the graphs folder. An update waiting to be applied is still there after a restart and can be applied or discarded; a finished job's page still opens; and work that was cut short is reported as such with **Retry**, which reuses the cached passages. A read-only server keeps nothing.

### Fixed

- **Names no longer overlap on the map.** When two would collide, the better connected entity keeps its name and the other shows it in its hover card. Names are placed when the map comes to rest, which now takes seconds; before, a larger map drifted on indefinitely.
- **The map fits its space.** It is fitted again once the entities have settled and when a side panel opens, until you move it yourself.
- **Chat finds answers it used to miss.** Claims whose words matched a question were added after the claims around the entities it named, so the size limit cut them first: "How many people died in the Japanese cities?" was answered with "no information" although the claim was there. The two are now taken in turn. A passage that several claims come from is quoted once instead of once per claim, which leaves room for more of them, and a graph small enough to fit is sent whole. Defaults are now `max_context_tokens = 12000` and `max_triples = 300`. On 45 questions about the six examples the answer is among the retrieved facts for all 45, up from 40 (`scripts/evaluate_retrieval.py`, no model needed).
- **`graph-serve` answers only to its own names.** A web page could point its domain at 127.0.0.1 and then read collections and submit changes, because the server accepted any host name. It now answers to `localhost` and IP addresses; use `--allow-host NAME` for a machine name or a proxy.
- **Models that refuse a temperature work.** Leaving `temperature` out of the configuration still sent the default of 0.2, which recent Claude and GPT reasoning models reject. The client now repeats the request without it. `docs/CONFIGURATION.md` has the settings for Claude.
- **A year written as a number no longer fails a chunk.** A model that returned `"time": 1945` instead of `"1945"` made the whole chunk fail validation and, without `--continue-on-error`, stopped the run. Numbers in text fields are now read as text and empty optional fields are dropped. Found while building a graph from a web page.
- **Web pages no longer bring their reference sections.** The reader dropped reference lists by their markup but kept "See also", "Further reading", "External links", "Literatur", "Weblinks", "Einzelnachweise" and the like, which produced claims from bibliographies and link lists. A section under such a heading (English, German, French, Spanish, Italian, Portuguese) is now left out up to the next heading of the same level, also when the heading is numbered. Line breaks inside a paragraph, which are only how the HTML was wrapped, no longer split it.
- **Web pages with unclosed list items are read.** HTML lets an author leave out `</li>` and similar tags. Inside a menu the reader counted those items as still open and left out the rest of the page, so a page full of text could be refused as having "almost no readable text".
- **A date the text never mentions is not kept.** A model sometimes works out a year instead of reading it. When a claim's date names a year that was not in the text shown to the model, the claim is kept without the date.
- **A predicate that already denies is not also marked negative.** "will not bubble out of" with polarity "negative" said the opposite of the passage. When the predicate contains an explicit negation, in any of the six languages extraction detects, the polarity is set to positive.
- **The claim check reads attributed claims correctly.** A claim with an attribution is supported when the passage says that person said it.
- **A preposition before a date no longer makes a second claim.** "was formally abolished on | 15 August 1947" and "was formally abolished | 15 August 1947" are merged; "by", "until" and "since" still keep claims apart. Two duplicates removed from the Manhattan Project example.

## 0.12.0 — large graphs you can read, a timeline, and review tools

### Added

- **Read a web page.** `generate-graph --url https://…` and a new field in the `graph-serve` library add a web page as a document. The page is fetched with the standard library and reduced to the text a person would read: scripts, menus, headers, footers, forms, infoboxes, reference lists and hidden elements are dropped, and the `<article>` or `<main>` element is used when it holds most of the text. The document is named after the page title and site. Only public `http`/`https` addresses are read (loopback, private and link-local addresses are refused, including after a redirect), pages over 5 MB or with almost no readable text are refused with a reason, and PDFs are pointed to the file upload.
- **Read-only library.** `graph-serve --read-only` serves collections for exploring and chat but refuses corrections, saved views and document updates, and the pages do not offer them. The README now uses it for the sample collections, which are tracked files.
- **Themes as groups.** A large graph used to open as several hundred dots. Above 300 entities (`group_themes_above` under `[visualization]`; 0 turns it off) the explorer now opens with each theme drawn as one labelled circle, sized by how many entities it holds and linked to the themes it shares relationships with: the Manhattan Project example opens as 19 circles instead of 627 nodes. Click a circle to open that theme in place; **Group themes** (or `g`) regroups everything or opens everything, and each theme has an open/group link in the Communities panel. Nothing is removed from the data: searching for an entity, following a path or opening a link to an entity opens the themes involved, filters and the timeline update the circles' counts and links, and a saved view remembers which themes were grouped. Themes of fewer than four entities are left as they are. The button is available on smaller graphs too.
- **Obsidian vault export.** `--export obsidian` writes a folder of Markdown notes next to the HTML, one per entity, with its type, theme and aliases in the front matter, its relationships as wikilinks with dates, and the source passage quoted under each claim. An index note lists the themes. Names that cannot be file names are made safe and the link keeps the real name.
- **Isolated groups are linked from their source passages.** A group of entities often ends up cut off from the rest of the graph because the sentence that ties it in used a pronoun, or named the other side one sentence earlier. Inference now shows the model each isolated group together with its own passages, the sentences next to them and the document's opening sentence, and asks only for links those passages support. A link must cite passages that between them name both entities, and it then goes through the same second-opinion check as every other model proposal. Groups with no nearby entity fall back to the previous name-only step. `max_bridge_components` now defaults to 40.
- **Dates as values.** A date that is only ever the object of a claim ("died on 12 April 1945") is no longer drawn as a dead-end node. It is listed under **Dates** in the details of the entity it describes, with the same link to its source passage, and still appears in the source reader, chat citations and exports. A date stays a node when it is the only thing known about an entity or when other dates are related to it. Set `dates_as_values = false` under `[visualization]` to draw every date as before. The Manhattan Project example drops from 642 to 628 entities.
- **Correct an entity's type.** In `graph-serve`, the type shown at the top of an entity's details is now a menu. Choosing another type ("Apollo 11" is an event, not a technology) changes the entity's shape, the type filter and the exports. The extraction is left untouched: the correction is stored in the workspace, listed in the Review panel and can be undone there or from the same menu.
- **Possible duplicates.** A collection keeps names as they were extracted, so the same thing can appear under two names. The Review panel in `graph-serve` now lists likely pairs: one name a shorter form of the other, a small spelling difference, or a claim that says one is called the other. Each shows why it was suggested and what both are linked to. **Merge** applies the usual reversible merge; **Keep separate** records the decision in the workspace so the pair is not offered again. The panel reopens after each decision. No model is called, and pairs the merge guard would refuse (different types, different numbers such as "Apollo 1" and "Apollo 11", or two entities a claim relates) are never offered.
- **Timeline.** When at least five relationships carry a year, the explorer offers a Timeline button (or press `t`): a slider shows the graph as it stood up to a chosen date, and Play steps through it. Months and days are read from the dates ("6 August 1945", "2 de enero de 1492", "1945-08-06", "spring of 1945"), and when a good share of the dated claims name a month the timeline moves by month: the Manhattan Project example shows June, July and August 1945 as separate steps. Each notch of the slider is a month or year in which something happened, so a few late dates no longer squeeze the busy years into a sliver. Under the slider, a line says what the current step adds ("July 1945: Gadget was detonated at Trinity site"). A claim dated only by its year appears at the end of that year. Relationships with no year are left out unless "with undated" is ticked. A saved view remembers the date.
- **Review by keyboard.** In `graph-serve`, `r` opens the Review panel. One suggested pair is outlined: `m` merges it, `k` keeps it separate and `n` moves to the next pair and shows it in the graph.
- **Source reader.** In the explorer's Sources panel, **Read** opens a document's full text with every passage that a claim cites highlighted. Clicking a passage lists the claims drawn from it, and clicking a claim selects it in the graph. From a claim's evidence, **Show in the document** jumps to its passage. The text is stored in the page, so this works in the offline HTML too.

### Fixed

- **One statement read two ways is one claim.** Overlapping chunks could extract "Frank Borman | was one of | first humans to leave Earth orbit" and "Frank Borman | was among first humans to leave | Earth orbit" from the same sentence, drawing the statement twice and adding an entity that was only a longer phrase. Claims with the same subject and the same cited passage whose predicate and object read as the same words in the same order are now merged, keeping the object that other claims use. A different word anywhere ("supplies of uranium" / "supplies of thorium") keeps them apart. Claims from different passages are merged on a stricter reading that ignores only articles, auxiliaries and "about" before a number ("grew to | about 75,000 residents" and "grew to | 75,000 residents").

## 0.11.0 — accuracy, a clearer explorer and a larger example

### Evaluation

- `scripts/evaluate.py` scores a graph against a hand-written answer key, and `data/eval/marie-curie.json` is a key for the Marie Curie sample text: 55 expected facts, six known errors and two pairs of entities that must stay separate. The committed sample finds 54 of the 55 with no errors.

### Local app and languages

- A pasted passage can be given a name, so a second passage adds a document instead of replacing the first.
- Collections built or updated in the browser get names for their new themes (one model request, when `visualization.name_communities` is on). Corrections and saved views still make no model calls.
- The job page stops its timer when the work stops, says "1 chunk", and labels its counts "Relationships" and "Extracted claims".
- With `extraction.language = "auto"`, a document clearly written in Spanish, French, German, Portuguese or Italian is detected and extracted in that language.

### Changed and fixed

- The name rule no longer links a name to a place, organization or date inside it ("Chicago Pile-3" to "Chicago").
- When a code name or alias is merged into another name, the claim that only introduced it is dropped instead of reading "was code-named Los Alamos National Laboratory". The alias is kept on the entity.
- The explorer keeps your zoom and position when the window is resized.
- File-style collection names are shown as titles in the library and explorer ("manhattan-project" as "Manhattan Project").
- All six samples are regenerated with these rules and the surname merge.

### Explorer

- Labels follow the zoom level. With the whole graph on screen only the most connected entities are labelled, in a size that stays readable; zooming in brings the rest. Labels have a halo so they stay legible over edges.
- Relationship labels appear when you zoom in and around a selected entity (`edge_labels = "auto"`, the new default). `"all"`, `"selection"` and `"none"` still work.
- Plain zoom controls replace the library's navigation buttons, and edges are drawn lighter until selected.
- A key for the node shapes sits under the graph; click a type to hide or show it.
- The header shows the collection's title, and toolbar buttons toggle their panels and are lit while open.
- The entity panel shows counts for outgoing and incoming relationships and a filter box when there are many.
- Inferred relationships are labelled by what they mean ("inferred · checked", "from the name") with the method in the tooltip, and the evidence panel has a link back to the entity.
- The page says "entities" and "themes" where it said "nodes" and "communities" in the header.

### Extraction

- The prompt now asks for short noun-phrase names, the fullest name every time, a description in parentheses when two things share a name ("Bronisława (mother)"), short predicates that do not repeat the object, and no pointing phrases such as "this revolution".
- Claims about the same pair that differ only in wording ("was appointed professor at" and "appointed professor at") are merged, keeping the evidence of each.
- A name inside a predicate keeps its capitals.
- A chunk whose reply is cut off by the model's output limit is retried as two smaller chunks.
- The taxonomy rule no longer says something "is a" person, place or organization, and links a possessive name to its owner ("Marie Curie's laboratory notebooks" to "Marie Curie").
- A passage can support an inferred link to an entity it does not name, when that entity is discussed within a few sentences of it. "Her laboratory notebooks are stored at ..." now supports a link to Marie Curie; in 0.10.0 that link was dropped.
- "group" is an entity type, for several people together ("astronauts", "smallholder farmers"). An entity whose type is not in the list is typed "concept" instead of being left untyped.

### Defaults and samples

- The shipped `config.toml` uses 400-word chunks (was 100) and `deepseek-v4.1-flash:cloud` with `reasoning_effort = "low"`. `docs/CONFIGURATION.md` has the comparison behind this.
- The sample graphs are regenerated with that configuration.
- A sixth, larger example: the Manhattan Project, from eight documents of about 750 words each (about 640 entities and 850 relationships).
- A person named by surname alone is merged into the full name when exactly one person in the graph has that surname.

## 0.10.0 — MCP server and checked inference

### Added

- `graph-mcp`, an MCP server (the `[mcp]` extra) that lets Claude and other agents use collections: list them, get an overview, search entities and claims, trace a path, read the source passages behind a claim, preview a document, and add one. Read tools make no model calls. `--read-only` removes the write tool and `--check` prints what a client would see. See [docs/MCP.md](docs/MCP.md).

### Changed

- A relationship proposed by a model during inference is kept only when the model, shown the source passages about both entities, cites one that supports it. That passage is stored as the claim's evidence and shown in the explorer, in chat and in the MCP tools. Unsupported proposals are dropped, so graphs have fewer inferred edges and some small groups of entities are no longer linked to the main graph. `inference.require_support = false` restores the old behaviour. Checking costs about one model request per ten proposals.
- Proposals with a vague predicate ("is", "related to") are dropped.

### Fixed

- The taxonomy rule no longer treats a word that follows a preposition as the head of a phrase ("remains of Marie Curie is a Curie"), links a name to the same name with an article, or links a phrase to a part of a name it already links to.
- The sample graphs are regenerated: "Henri Becquerel discovered radium" and "University of Warsaw located in Bronisława" are gone, and every model-proposed claim cites a passage.
- Entity standardization no longer applies a model-proposed merge of different people, of a pronoun with a name, or of two entities that a claim relates to each other. In the 0.9.0 Marie Curie sample this had put her mother's and sister's claims on Marie Curie and Jacques Curie's on Pierre Curie. The merge prompt now asks only for spelling variants of the same thing.
- Claims whose subject or object is a bare pronoun are dropped at extraction, and the prompt asks for the name instead.
- Rejecting a claim, merging names, saving a view or applying an update in `graph-serve` no longer erases the collection's community names; a name is kept when its central entities are still together.
- A period after an initial or a common abbreviation ("J. Presper Eckert", "Dr.") no longer ends a source passage.
- The sample graphs and gallery are regenerated with these fixes.

## 0.9.0 — evidence and knowledge workspaces

### Added

- Versioned workspace sidecars with retained source documents, qualified claims, review decisions, views, and recent extraction run summaries.
- Incremental collections: preview additions/revisions/removals, extract changed documents, inspect proposed claim changes, and apply with revision conflict protection.
- Exact source passage IDs, multiple evidence records, PDF page offsets, and strict reference checking.
- Reversible claim rejection and entity merges in the local app.
- Community discovery cards, neighborhood focus/expansion, source and relationship filters, saved annotated views, URL view state, and offline story exports.
- General, research, and organizations extraction profiles, with optional custom types and preferred predicates.
- Unicode/alias and source-term retrieval, community-balanced overview context, inline chat citations, extracted-only retrieval, bounded history, and session isolation.
- Model connection checks, short extraction trials, progress/usage summaries, partial status, cancellation, and retries.

### Changed and fixed

- Preserve qualifiers in inference context, skip qualified premises in transitive rules, and label negative/dated relationships explicitly.
- Preserve full predicates and relationship qualifiers instead of shortening stored facts.
- Replace guessed source sentences with explicit source references; old citations are visibly unverified.
- Union evidence during deduplication, and keep differently qualified claims distinct.
- Preserve punctuation distinctions such as C++ versus C# during deterministic name normalization.
- Include endpoint identity in reply-cache keys and invalidate malformed extraction replies.
- Validate triples and workspace imports; render empty graphs and clear stale community metadata.
- Sample betweenness on large graphs and bound within-community inference candidate searches.
- Default the local library to `out/`; keep internal sidecars out of the library and invalidate cached pages/chat when workspace metadata changes.
- Keep source evidence and qualifiers in CSV, GraphML, and Cypher exports.
- Keep the original casing of entity names during standardization ("NASA" no longer becomes "nasa"); the most used spelling wins.
- Ask for one entity per subject and object, so a shared relationship no longer produces a combined "A, B and C" node.
- Lay out relationship rows so long names no longer overlap their status labels; show polarity only when a claim is negated or uncertain.
- Dark mode now covers native scrollbars and form controls, and the library, job and gallery pages follow the explorer's Dark/Light choice.
- On narrow screens panels open one at a time as bottom sheets.
- Regenerate the sample gallery with source passages and dates; the gallery page names the model recorded in each sample's sidecar.
- Run CI on every branch and with the PDF and DOCX extras installed.

### Compatibility

Existing flat triples files continue to work. When present, `.workspace.json` is authoritative. Collection creation/update preserves original entity names and uses manual review merges; automatic standardization remains available for ordinary single-run CLI generation. Jobs are local and in memory, and the server remains a personal, unauthenticated localhost application.

Source linkage and citation-number validation do not establish semantic entailment. Embedding retrieval, automatic evidence verification, generated narrative suggestions, and multi-user collaboration remain follow-on work.
