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
| `--read-only` | Do not offer `kg_add_document`. |

Without a usable configuration file the server still starts and serves the read tools.

## Tools

| Tool | What it returns |
|---|---|
| `kg_list_collections` | Every collection with its entity, claim and document counts. |
| `kg_get_overview` | One collection's documents, themes, most connected entities and entity types. |
| `kg_search_entities` | Entities matching a name, alias or a few words, best match first. |
| `kg_get_entity` | Every claim an entity is part of, with dates and the first source passage. Paged. |
| `kg_search_claims` | The claims most relevant to a question in plain words, with source passages. |
| `kg_find_path` | The shortest chain of entities between two entities, and the claims linking each step. |
| `kg_get_claim` | One claim with every supporting passage: document, page, character offsets, full text. |
| `kg_preview_document` | What adding a document would do, without calling the model or writing anything. |
| `kg_add_document` | Extracts claims from a document's text and adds them to a collection, creating it if needed. |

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

The tool accepts text, not file paths. The agent reads the file and passes its contents, so PDFs and Word files need `generate-graph --collection` or the browser.

As in the browser, collections keep entity names as extracted. Merging names across documents is a review step in `graph-serve`.

## What the agent is told

The server's instructions tell the agent that a linked passage shows where a claim came from but has not been independently verified, that inferred claims are proposals, and that a path between two entities is a connection, not a cause. The same limits described in the [README](../README.md#understand-the-evidence) apply here.

## Safety

The server runs locally over stdio and has no network listener. It reads and writes only inside `--graphs`. Any agent you connect can read everything in those collections, including the stored source text, and with `kg_add_document` can send text to your configured model endpoint and change collections. Use `--read-only` when you only want to ask questions.
