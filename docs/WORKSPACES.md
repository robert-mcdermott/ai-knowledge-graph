# Working with knowledge collections

A collection combines source documents, extracted claims, optional inferences, review decisions, and saved views. It lives in a JSON sidecar alongside the existing flat triples export. No service besides the optional local web app is needed.

## Add, revise, and remove sources

Start `graph-serve --graphs out --open`. Choose **New collection**, or **Add documents** from the three dots on a collection's card. Drop files, or paste text or a web link, and choose **Preview changes** to see which documents are added, changed, unchanged, or removed, plus how many passages will be read. This step makes no model calls.

For an existing collection, **Prepare update for review** extracts only added or changed documents. The resulting page shows claim counts and up to 20 added/removed examples. **Apply update** publishes the result; **Discard update** leaves the collection alone. If another edit changes the collection revision first, applying the stale update is refused.

A filename identifies a source within the collection. Upload a revised file with the same name to replace its evidence. Use a different name to add a different source. Pasted text is a source called `pasted text` unless you give it a name under **Options**. Pasting again under the same name updates that source; a new name adds one. Duplicate uploaded filenames are rejected. CLI directory input with duplicate basenames uses absolute paths as the names; keep paths stable, or give files unique names before import.

Removing a source deletes its evidence from claims. A claim remains if another source still supports it. Claims from legacy imports without identifiable source documents cannot be removed by removing a newly added document; reject those claims in Review instead. Existing inferences are discarded and, if enabled, recomputed after a document change.

Renaming a source is an add plus a remove. A content hash skips unchanged documents. Changing extraction settings does not force unchanged sources to be re-extracted: create a separate collection to compare profiles without replacing your original.

## Correct a claim or entity

Select an entity and open a source passage to inspect its claim. **Reject this claim** hides it from the active graph and future exports. **Review → Restore** brings it back. Rejection applies to the claim identity, including its polarity, time, and attribution; it also applies if that same claim appears again in a later document update.

A claim that is nearly right can be corrected instead. **Edit this claim** in the same panel changes its subject, predicate, object, date or polarity. The edit is stored under `overrides.edits` and lies over the extracted claim, which is kept: the panel shows what each field was, **Review → Edited claims** lists every edit, and **Undo edit** restores the extracted wording. The claim keeps its id, so saved views and citations still find it. An edit ends an earlier check of that claim and marks summaries that cited it as out of date. Inferred claims cannot be edited; reject them.

**Review → Merge entities** redirects one entity to a chosen existing name. The source name becomes a searchable alias. **Undo merge** restores the original identities. Merge cycles are rejected. These are explicit review operations; the app does not infer that two similarly named people are identical.

The Review panel also lists **possible duplicates**: pairs where one name is a shorter form of the other, the spelling differs slightly, or a claim says one is called the other. Each card gives the reason and the entities both are linked to; clicking a name shows the pair on the map. **Merge** applies the same reversible merge. **Keep separate** stores the pair under `overrides.separate` in the workspace so it is not suggested again. Suggestions come from the names and the graph only; no model is called and nothing is merged until you choose.

An entity's **type** can be corrected too. Select the entity and pick another type from the menu at the top of its details. The correction is stored under `overrides.types`, applies to every claim that mentions the entity, and is listed in the Review panel with **Undo**. The extracted claims keep the type the model gave them.

Collections preserve original extracted names and use these reversible merges. The ordinary single-run CLI still supports automatic entity standardization; that preprocessing is separate from the reversible review layer. Re-rendering preserves workspace decisions. Re-running ordinary generation to the same output also carries forward decisions and saved views, though a changed extraction may produce new claim IDs requiring a new review.

## Evidence and qualifiers

Each new source has a stable document ID and a content hash. Passages have IDs derived from the document, exact text, and start offset. Extraction receives local labels such as `P1`; returned labels are resolved to the retained passage records. Offsets count Unicode characters in extracted text, not bytes in the original file. PDF form feeds preserve physical page numbering, including blank pages. DOCX and plain text have page 1; they do not pretend to recover a Word document's print pagination.

A claim can include `time`, `polarity`, and `attribution`. These fields qualify that relationship. Profiles ask the model to retain them where appropriate; their absence does not establish timelessness or certainty.

- **Source linked:** the referenced passage exists in the supplied text.
- **Unverified:** the model omitted a valid reference, or a legacy graph supplied only a source snippet.
- **Inferred:** a model or rule proposed a connection; its inference method is retained separately. A model's proposal is kept only if the model, given the source passages about both entities, cites one that supports it. That passage is stored as the claim's evidence. Proposals with no supporting passage are dropped.

None of these labels independently proves the claim. The strict-reference option validates source linkage, not semantic entailment. A malformed triple or missing strict reference fails the whole affected chunk so a partially valid reply cannot silently look complete.

## Partial work, retries, and cancellation

Jobs show completed/total chunks, elapsed time, cache hits, extraction token usage when reported by the endpoint, and recent logs. Inference and optional community naming can add requests beyond the extraction token total. No dollar estimate is made without provider pricing.

A run that skips failed chunks is visibly partial, and affected documents retain a partial flag. Retry from the job page, or resubmit those documents to the collection. The document is processed again so successful and newly recovered evidence can be merged consistently; matching successful chunk requests reuse the cache when enabled. This is not a provider-side continuation of an interrupted request.

Cancellation stops further scheduled work and prevents publishing the result. An HTTP request already in flight may continue until its response or configured timeout; cancellation does not revoke a provider request or its usage. Jobs are kept in `.jobs/` inside the graphs folder, so a restart loses nothing that was finished: an update waiting to be applied can still be applied or discarded, and a finished job's page still opens. Work that was under way when the server stopped is shown as interrupted; **Retry** runs it again and takes the passages already read from the cache. The folder holds the text of documents that have not been applied yet; delete it to forget all jobs. A read-only server keeps no job records.

## Check claims against their passages

Every extracted claim cites a passage. That shows where the claim came from, not that the passage says it. The check asks the model a second time, with the claim and its passages in front of it:

```bash
uv run generate-graph --input notes.txt --output out/notes.html --verify    # with a new graph
uv run generate-graph --collection out/research.json --verify               # for a collection as it is
```

Each claim gets a verdict: **supported**, **partly** (the passage relates the two things but the claim changes something: a date, a direction, a stronger statement) or **not supported**, with a one-line reason. The checker also sees the three sentences before the passage and the document's opening sentence, so "their daughter" or "that same year" can be resolved, and it is told which names were merged into the claim's entities. One request covers eight claims. Run it again after adding documents: only claims without a current verdict are sent, and a verdict is dropped when its claim or its passage changes.

Nothing is removed. In `graph-serve`, the Review panel lists doubted claims first, under **Claims to read again**. Open one to read its passage, then **Reject** it, **Keep** it, or correct it: **Suggest a fix** asks the model how the claim should read to match the passage and shows which fields would change, and **Edit this claim** lets you write the correction yourself; a kept claim leaves the list and the evidence panel records that you kept it. **Check all claims** in the same panel runs the check from the browser in steps that each save, and **Check against the passage** in a claim's evidence checks that claim alone. The offline page shows the verdicts but cannot change them.

When a claim uses a name the passage does not, the checker is also given the earlier sentence that introduces that name. Expect a few false alarms all the same, and expect it to miss some errors. Chat is told which facts are doubted, and `graph-mcp` returns the verdict with each claim. Claims that cite no passage, and inferred claims, are not checked here; inferred claims have their own check when they are proposed.

## Summaries

A summary is a few sentences about a theme or an entity, written by your model from the extracted claims and nothing else. Every sentence ends with numbers; each opens the claim behind it, and from there its source passage. A reply that cites nothing is refused.

```bash
uv run generate-graph --input notes.txt --output out/notes.html --summarize    # with a new graph
uv run generate-graph --collection out/research.json --summarize               # for a collection as it is
```

Both write one summary for each of the largest themes (`max_themes` under `[summaries]`, default 12), one model request per theme. Run the second command again after adding documents: only themes whose claims changed are written again. In `graph-serve`, **Write a summary** on a theme card or in an entity's details writes one on request, and **Rewrite** replaces it.

Summaries are stored in the workspace and travel with the offline page. Each one remembers which claims it was written from. When those change (a document added or removed, a claim rejected, two names merged) the summary stays but is marked "may be out of date" until it is rewritten. A summary is a model's reading of the claims: the citations show where each sentence came from, not that it is right.

## Saved views and stories

A saved view contains a title, note, selected entity, source/relationship/community/type filters, neighborhood focus, path destination, and camera position. Views are stored in the workspace when served, or in browser storage for standalone pages. A view referring to a removed entity restores the remaining available context.

**Play story** presents the views in saved order. **Export HTML** includes those views and their notes with the graph, sources linked to claims, and embedded visualization assets. Model endpoints are removed from the exported page. The HTML contains the whole active graph even when the initial view is filtered; to export only visible claims, use **Visible claims (CSV)** or **(JSON)** in the menu behind the three dots.

Saved notes are plain text. HTML exports contain source evidence and review metadata; inspect them before sharing. Browser-only views can disappear if browser storage is cleared, so export stories you want to keep.

## Rename, download, delete

The three dots on a card in the library offer all three. **Rename** changes the title people see; the file and its address stay the same, so links and scripts keep working. **Download** gives a zip with a page that works offline and the collection's data files. To restore it, or to move it to another machine, put those files into a folder of collections. **Delete** asks first, then moves the files to a dated folder inside `.trash`, beside your other graphs. Nothing is erased: move the files back to restore the collection, or empty `.trash` yourself. A collection with an update in progress can be neither renamed nor deleted, and a `--read-only` library offers only the download.

## Storage and backup

Back up `collection.json`, `collection.workspace.json`, and `collection.meta.json` together. The workspace sidecar is authoritative. It retains extracted source text, original claims, review overrides, saved views, summaries, claim checks, and the latest 20 run summaries. The flat JSON remains compatible with other tools but is a projection of the workspace.

Writes replace each JSON file atomically. Browser updates render to a temporary file before publication. This is not a multi-file database transaction: if interrupted between file replacements, re-render the authoritative workspace to refresh derived files. Do not run two server processes or simultaneous CLI writers against the same collection; revision checks coordinate edits within one server process.

Copying just a flat JSON file imports a legacy graph. Copying its sidecar preserves the complete workspace. Use **Review** to change active claims rather than editing the projection directly. Unsupported schema versions and malformed workspaces are rejected.
