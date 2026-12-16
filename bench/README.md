# RouterBench

Does trimming the tool list help a small model pick the right tool? RouterBench measures it
with real MCP tool definitions, labelled prompts and four strategies:

| Strategy | What the model gets |
|---|---|
| `all_tools` | every tool, the baseline (it rarely fits an 8k context) |
| `flat_bm25` | toolsift with `strategy = "flat"`: BM25 over all tools |
| `two_step` | toolsift's default: pick 1-2 categories, then BM25 inside them |
| `semantic_top_k` | embeddings (all-MiniLM-L6-v2 via fastembed) and the same token budget |

Results: [results/README.md](results/README.md).

## Data

- `data/servers/*.json`: `tools/list` answers from 45 real MCP servers, collected by
  `collect_tools.py` with pinned versions and dummy credentials.
- `data/catalog_1000.json` (942 tools) and `data/catalog_100.json` (100 tools) are built by
  `build_catalogs.py`; rebuilding gives byte-identical files (a test checks this).
- `data/prompts.json`: 145 prompts (117 direct, 16 vague, 12 multi-turn) over 13 categories,
  each with the tools that would be a correct first call. 74 of them apply to catalog_100.

Each prompt sees the catalog in its own fixed shuffled order, so position can't help.

## Run it

Routing only, no model (a few minutes on a laptop):

```bash
uv sync --group bench
```

```bash
uv run python bench/run_all.py --offline
```

```bash
uv run python bench/report.py
```

### With models (an 8 GB GPU)

Start a separate Ollama server for the benchmark, so your everyday one isn't touched:

```bash
OLLAMA_HOST=127.0.0.1:11435 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 \
OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 ollama serve
```

Create aliases that fix sampling and context. For example, `qwen3-8b-8k.Modelfile`:

```
FROM qwen3:8b
PARAMETER num_ctx 8192
PARAMETER temperature 0
PARAMETER seed 42
```

Make four of them: `qwen3-8b-8k` (num_ctx 8192), `qwen3-8b-max` (14336), `llama3.1-8b-8k`
(8192, `FROM llama3.1:8b`) and `llama3.1-8b-max` (20480). `all_tools` also runs at the
larger `max` context, so the baseline gets its best chance.

```bash
OLLAMA_HOST=127.0.0.1:11435 ollama create qwen3-8b-8k -f qwen3-8b-8k.Modelfile
```

Then run the whole grid (20 runs, 2,190 rows; it resumes where it stopped and retries failures):

```bash
uv run python bench/run_all.py --plan
```

```bash
uv run python bench/run_all.py
```

```bash
uv run python bench/report.py
```

## What counts

- **Expected tool offered** (offline): an expected tool is in the list sent to the model.
  This is the most any model could get right with that strategy.
- **Correct** (online): the model's first real tool call names an expected tool. A call to
  `search_tools` isn't a real call; the harness follows it like the proxy does.
- **Truncated**: the request didn't fit the context, so Ollama cut the prompt.
- All rates come with 95% Wilson intervals. With about 100 prompts, gaps under ~10 points are
  noise.

The go/no-go rule, set before any model run: two_step must beat all_tools (at its best context)
by at least 20 points on catalog_1000, and may trail flat_bm25 by at most 5.
