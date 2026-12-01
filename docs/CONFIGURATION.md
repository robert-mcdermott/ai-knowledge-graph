# Configuration reference

The system is configured with a TOML file (`config.toml` by default, or `--config other.toml`).
Every key except `model` and `base_url` is optional; the values shown are the defaults.

```toml
[llm]
model = "gemma3"                 # any model name your endpoint accepts
api_key = "sk-1234"              # or "env:OPENAI_API_KEY" to read it from the environment
base_url = "http://localhost:11434/v1/chat/completions"  # any OpenAI-compatible chat completions URL
max_tokens = 32768               # reasoning models need a large budget, see note below
temperature = 0.2                # omit for models that only accept the default (e.g. gpt-5)
#reasoning_effort = "low"        # passed through to servers/models that support it
#timeout = 300                   # seconds per request
#max_retries = 3                 # retries on 429/5xx/connection errors
#token_param = "auto"            # auto-switches to max_completion_tokens for newer OpenAI models
#json_mode = false               # request response_format = json_object
#concurrency = 4                 # chunks extracted in parallel
#cache_dir = ".kg-cache"         # cache successful replies ("" disables, or --no-cache)
#[llm.extra_body]                # arbitrary extra request fields, e.g. Ollama's think switch (keep last in [llm])
#think = false
#[llm.extra_headers]             # extra HTTP headers, e.g. OpenRouter attribution

[extraction]
profile = "general"               # general, research, organizations
strict_evidence = false           # reject chunks whose claims omit valid source IDs
#entity_types = ["person", "method", "dataset", "finding"]
#predicates = ["evaluated on", "reported", "limited by"]
language = "auto"                # e.g. "Chinese" to get entity names and predicates in Chinese

[chunking]
chunk_size = 500                 # target words (CJK characters count separately); preserve exact passage spans
overlap = 50                     # maximum tokens of trailing whole passages repeated in the next chunk

[standardization]
enabled = true                   # merge case / stop-word / plural variants of the same entity
use_llm_for_entities = true      # extra LLM pass that groups remaining variants (one call)
#merge_word_subsets = false      # aggressive merging by shared words ("steam engine factories" -> "steam engine")

[inference]
enabled = true                   # master switch
use_llm_for_inference = true     # master switch for the LLM methods below
#require_support = true          # keep a model's proposal only if a source passage supports it (extra requests)
#llm_bridge = true               # link every isolated group to the main graph, from the passages it came from
#max_bridge_components = 40      # ...for up to this many components, batched
#bridge_groups_per_call = 5
#llm_hub = true                  # well-known relationships among the most central entities
#hub_entities = 25
#hub_max_new = 25
#taxonomy = true                 # rule: "quantum computing" is a "computing" (deterministic)
apply_transitive = false         # rule: A->B->C => A->C for transitive predicate families only
#transitive_predicate_groups = ["is a", "part of", "located in", "led to"]
#transitive_max_hub_degree = 10  # never chain through nodes with more connections than this
#transitive_max_per_subject = 5
#lexical = false                 # rule: "related to" edges for names sharing a word (noisy)
#lexical_min_word_length = 5
#max_inferred_ratio = 0.5        # cap inferred edges at this fraction of extracted edges

[query]                          # used by the optional graph-chat command
hops = 2                         # neighbourhood radius around the entities a question mentions
max_triples = 150                # facts sent to the model per question
max_seed_entities = 8
max_context_tokens = 6000        # estimated token budget for retrieved facts
use_llm_for_entity_matching = true
history_turns = 3                # previous Q&A pairs kept for follow-up questions

[summaries]                      # used by generate-graph --summarize
max_themes = 12                  # the largest themes that get a cited summary, one model request each

[visualization]
edge_smooth = false              # or "dynamic", "continuous", "curvedCW", ... (true = "continuous")
name_communities = true          # ask the LLM for a short name per community (one call)
show_inferred = true             # whether inferred (dashed) relationships are visible when the page opens
theme = "light"                  # initial theme: "light" or "dark"
edge_labels = "auto"             # "auto" (shown when zoomed in or around a selection), "all", "selection" or "none"
title_case = true                # show "Steam Engine" for the entity "steam engine" (ids are unchanged)
collapse_parallel_edges = true   # draw one edge per node pair with a "+N" badge; all predicates stay in the tooltip
dates_as_values = true           # list a date ("died on 12 April 1945") on its entity instead of drawing it as a node
group_themes_above = 300         # above this many entities the page opens with each theme as one circle; 0 never groups
```

With `require_support` on, each relationship a model proposes is put to the model again with the source
passages about its two entities, about ten proposals per request, and dropped unless the model cites a
passage that supports it. Proposals with a vague predicate ("is", "related to") are always dropped. Set
it to `false` to keep general-knowledge links the documents do not state; they are then unchecked.

Rule-based inference (`apply_transitive`, `lexical`) is off by default because in testing it generated
roughly 70 % of all edges and hid the relationships actually found in the text. Local overrides such as
`config-*.toml` and `config.local.toml` are ignored by git.


Collections preserve extracted entity names and use reversible manual merges; automatic standardization settings apply to ordinary single-run generation. Inference is optional in both workflows.

Use `generate-graph --check` or **Check connection** to make a small uncached request. The check has a 30-second request timeout and no retries; a reasoning model may need a larger budget for actual extraction. Request limits and model parameters depend on your configured endpoint.

## Choosing a model and a chunk size

Both matter more for correctness than any other setting. These are results from one test, a 700-word
biography of Marie Curie run through Ollama, read claim by claim against the text:

| Model | Chunk size | Claims | Time | Expected facts found | What went wrong |
|---|---|---|---|---|---|
| `deepseek-v4.1-flash:cloud` | 400 words | 92 | 56 s | 53 of 55 | Nothing found. Told Marie Curie's mother and sister, both named Bronisława, apart. |
| `gemma4:31b-cloud` | 400 words | 59 | 13 s | 41 of 55 | Wrong claims such as "Marie Curie isolated Radium Institute in Paris". |
| `gemma4:31b-cloud` | 100 words | 106 | 22 s | 52 of 55 | Mother and sister merged into one person; "Curie" became one entity for the person and the unit of radioactivity. |

The "expected facts" column comes from `python scripts/evaluate.py <graph.json> data/eval/marie-curie.json`,
which scores a graph of `data/samples/marie-curie.txt` against a hand-written answer key: 55 facts a
careful reader would expect, six claims that would be wrong, and two pairs of entities that must stay
separate. Run it on your own model's output of that text before a large job. It measures coverage of
known facts and catches known mistakes; it does not prove the other claims are right.

- **Chunk size.** Use 300 to 500 words. In a 100-word chunk a surname or a pronoun often has nothing
  to refer to, so the model either invents a separate entity ("Curie") or attaches the claim to the
  wrong one. Larger chunks also produce fewer duplicate claims at chunk boundaries.
- **Reasoning models** such as DeepSeek need `reasoning_effort = "low"` and a large `max_tokens`, and
  can take a minute or more per chunk. Lower `concurrency` if the server rate-limits.
- **Smaller or faster models** are fine for a first look. Read the claims of a text you know before
  trusting a large run.

- **Text that is not in English.** With `extraction.language = "auto"`, a document that is clearly in
  Spanish, French, German, Portuguese or Italian is detected and extracted in that language. Set the
  language yourself for any other language, or when a text is short or mixed. Before detection was
  added, DeepSeek mixed English names and predicates into a graph of a Spanish text.

One text and two models is not a benchmark; it is the evidence behind the defaults in the shipped
`config.toml`.

Extraction profiles guide the model; they are not rigid ontologies. Custom entity types are accepted and shown with a default shape. Preferred predicates never truncate a more precise relationship.

The query context limit is a conservative estimate for retrieved facts, not a provider tokenizer count or a cap on total billed tokens. Conversation history and instructions add context. Run usage displays extraction tokens reported by the provider; inference and community naming may make additional calls.
