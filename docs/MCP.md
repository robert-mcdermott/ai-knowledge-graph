# Use a collection from Claude and other agents

`graph-mcp` is a [Model Context Protocol](https://modelcontextprotocol.io) server. It gives an agent such as Claude Code or Claude Desktop tools to search your collections, follow connections, read the source passage behind a claim, and add a document. It serves the same files `generate-graph` and `graph-serve` write, over stdio, on your machine.

The read tools make no model calls. The agent asks for claims and passages and writes the answer itself, so answers come from the agent's model while the facts come from your graph. Only `kg_add_document` uses the model in your `config.toml`.

## Set up

Install the extra:

```bash
uv sync --extra mcp
# Alternative: pip install -e ".[mcp]"
```

Check what a client would see, without starting the server:

```bash
uv run graph-mcp --graphs data/samples --read-only --check
```

It prints the collections found and the tools offered.

### Claude Code

Replace `/path/to/ai-knowledge-graph` with your checkout. `--directory` makes `out` and `config.toml` resolve inside it, whichever folder Claude Code is running in.

```bash
claude mcp add knowledge-graph -- uv run --directory /path/to/ai-knowledge-graph --extra mcp graph-mcp --graphs out
```

Add `--scope user` after `add` to have it in every project. To explore the examples first, use `--graphs data/samples --read-only`.

### Claude Desktop and other clients

Add the server to the client's MCP configuration (for Claude Desktop, `claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "knowledge-graph": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/ai-knowledge-graph", "--extra", "mcp",
               "graph-mcp", "--graphs", "out"]
    }
  }
}
```

### Options

| Option | Meaning |
|---|---|
| `--graphs DIR` | Directory of collections to serve. Default `out`. |
| `--config FILE` | Configuration file. Default `config.toml`. Only its `[llm]` section matters, and only for `kg_add_document`. |
| `--read-only` | Do not offer the tools that change a collection: `kg_add_document`, `kg_add_file`, `kg_reject_claim`, `kg_edit_claim`, `kg_merge_entities`. |
| `--allow-dir DIR` | A folder whose `.txt`, `.md`, `.pdf` and `.docx` files may be added by path. Repeatable. Without it, documents can only be passed as text. |

Without a usable configuration file the server still starts and serves the read tools.

## Tools

| Tool | What it returns |
|---|---|
| `kg_list_collections` | Every collection with its entity, claim and document counts. |
| `kg_get_overview` | One collection's documents, themes, most connected entities and entity types, with each theme's stored summary when there is one. |
| `kg_search_entities` | Entities matching a name, alias or a few words, best match first. |
| `kg_get_entity` | Every claim an entity is part of, with dates and the first source passage, and the entity's stored summary with the claim ids it cites. Paged. A claim that has been checked against its passage (`generate-graph --verify`) carries `passage_check` and, when doubted, `passage_check_reason`. |
| `kg_search_claims` | The claims most relevant to a question in plain words, with source passages. |
| `kg_find_path` | The shortest chain of entities between two entities, and the claims linking each step. |
| `kg_get_claim` | One claim with every supporting passage: document, page, character offsets, full text. |
| `kg_preview_document` | What adding a document would do, without calling the model or writing anything. |
| `kg_add_document` | Extracts claims from a document's text and adds them to a collection, creating it if needed. |
| `kg_preview_file`, `kg_add_file` | The same for a file given by path. Offered only with `--allow-dir`. |
| `kg_suggest_merges` | Pairs of names that are probably the same thing, with the reason. No model call. |
| `kg_reject_claim` | Removes a claim from the graph, or restores one. The claim stays in the workspace. |
| `kg_edit_claim` | Corrects a claim's subject, predicate, object, date or polarity to match its passage, or undoes that. The extracted claim stays in the workspace. |
| `kg_merge_entities` | Folds one name into another, keeping the old name as an alias, or undoes a merge. |

Each claim is marked `extracted` or `inferred`. An extracted claim says whether its evidence is `source-linked` or `unverified`. An inferred claim that a model proposed carries the passage it was checked against (`checked_against`); a rule-based one has none. Lists carry the first 300 characters of the first passage; `kg_get_claim` returns passages in full. Entity names are matched without regard to case, and aliases are accepted.

Things to try once it is connected:

- "What does my research collection say about radium, and where does it say it?"
- "How are Marie Curie and Albert Einstein connected in the marie-curie collection?"
- "Add these meeting notes to the project collection, then tell me what was new."

## Adding documents

`kg_add_document` takes a collection name, a document name and the document's text. It sends the text to the model in your configuration and can take a minute or more for a long document; it reports progress per chunk.

- Identical text is a no-op: nothing is extracted or written.
- A document name that already exists with different text is refused unless the agent passes `replace=true`. Replacing removes that document's old claims, except those another document still supports.
- If any chunk fails, nothing is written. Calling again reuses the chunks that already succeeded.
- A new collection is created when the name does not exist yet.

`kg_add_document` accepts text, not file paths. To let the agent add files directly, including PDFs and Word files, start the server with `--allow-dir` for each folder it may read from:

```bash
uv run graph-mcp --graphs out --allow-dir ~/Documents/research
```

`kg_add_file` then takes a path inside one of those folders and names the document after the file. A path outside them is refused, including one that reaches outside through `..` or a symbolic link.

As in the browser, collections keep entity names as extracted. Merging names across documents is a review step, in `graph-serve` or through the correction tools below.

## Corrections

Unless the server is read-only, the agent can make the same reversible corrections as the Review panel:

- `kg_reject_claim` takes a claim id and removes that claim from the graph; `restore=true` brings it back.
- `kg_edit_claim` takes a claim id and the fields to change; `undo=true` shows the extracted wording again. An edited claim carries `edited_from` with the extracted values.
- `kg_merge_entities` takes the name to fold in and the name to keep; `undo=true` with the folded name reverses it.
- `kg_suggest_merges` lists likely duplicates to consider. It changes nothing.

Nothing is deleted: rejected claims and merges are stored in the workspace and show up in the Review panel. The server's instructions tell the agent to make a correction only when you ask for it or agree to it.

## What the agent is told

The server's instructions tell the agent that a linked passage shows where a claim came from but has not been independently verified, that inferred claims are proposals, and that a path between two entities is a connection, not a cause. The same limits described in the [README](../README.md#understand-the-evidence) apply here.

## Safety

The server runs locally over stdio and has no network listener. It reads and writes only inside `--graphs`. Any agent you connect can read everything in those collections, including the stored source text, and, unless it is read-only, can send text to your configured model endpoint, add documents, reject claims and merge names. With `--allow-dir` it can also read the supported files in those folders. Use `--read-only` when you only want to ask questions.
