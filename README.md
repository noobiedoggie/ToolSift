<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
    <img src="docs/assets/banner.svg" alt="toolsift: a pixel raccoon holding a sieve, beside the words only the tools your model needs" width="440">
  </picture>
</p>

<p align="center">
  A local OpenAI-compatible proxy that sends small models only the tools they need.
</p>

You connected a few MCP servers, and now your chat app sends every tool definition with every
message. A frontier model copes. An 8B model with an 8k context doesn't: 100 real MCP tools
are about 26,000 tokens, and 942 are about 452,000. The prompt gets cut, or the model drowns
in choices.

toolsift sits between your app and your model server (Ollama, LM Studio, llama.cpp, vLLM:
anything that speaks the OpenAI API). For each request it keeps the handful of tools that match
what you asked, shortens them to fit about 15% of the context, and adds one `search_tools` tool
so the model can ask for the rest. Your app gets normal answers; search round trips stay inside
the proxy.

<p align="center">
  <img src="docs/assets/serve.svg" alt="toolsift serve --verbose: each request goes from 942 tools and 452k tokens to 4 to 9 tools and about 1k tokens, routed in 15 to 24 ms" width="760">
</p>

## Quickstart

Not on PyPI yet. From a checkout of this repository, with [uv](https://docs.astral.sh/uv/):

```bash
uv tool install .
```

```bash
toolsift serve
```

Then point your app at `http://localhost:8484/v1` instead of your model server. Model names and
API keys stay the same; toolsift passes them through.

- **Open WebUI**: Admin Panel → Settings → Connections → OpenAI API, add `http://localhost:8484/v1`.
- **Cherry Studio**, or any app with an "OpenAI-compatible base URL" setting: put it there.

The backend defaults to Ollama at `http://localhost:11434/v1`. For LM Studio:

```bash
toolsift serve --backend http://localhost:1234/v1
```

Add `--verbose` for one line per request, as in the picture above.

## See what a prompt would get

```bash
toolsift route --dry-run "Create a GitHub issue for the login bug"
```

<p align="center">
  <img src="docs/assets/route.svg" alt="toolsift route: 100 tools and 26k tokens go to 9 tools and 986 tokens; github__create_issue ranks first" width="760">
</p>

Without `--tools` it uses a bundled catalog of 100 real MCP tools. Pass `--tools my_tools.json`
(an OpenAI `tools` array) to try your own.

## How it works

For every chat request that carries tools:

1. **Deny rules first.** Tools matching a `deny` pattern are removed and stay removed. A request
   whose `tool_choice` names a denied tool gets a 400.
2. **Budget.** 15% of the context, minus a 10% safety margin: 1,105 tokens at 8k. The context
   comes from your config, else Ollama's `num_ctx`, else 8,192.
3. **Categories.** Each tool is filed under one or two of 13 categories (git, files, email,
   calendar, …). The prompt picks one or two, or none when nothing stands out.
4. **Rank.** BM25 over tool names, descriptions and parameter names, chosen categories first.
   The newest message counts double; up to 3 earlier user messages add context.
5. **Fit.** Up to 8 tools, in their original order. If they don't fit, long descriptions are
   trimmed, then cut to their first sentence with parameter descriptions dropped. Schemas keep
   their structure.
6. **`search_tools`.** If any tool was left out, the model also gets `search_tools(query)`. When
   it calls it, toolsift searches and asks the model again with what it found, at most twice.
   Your app never sees `search_tools`, streaming or not.
7. **Fail open.** If routing fails or takes over 200 ms, the request goes out with every tool
   (minus denied ones) and an `x-toolsift-fallback` header.

`always_on` tools and the one named in `tool_choice` are always kept. Fields toolsift doesn't
touch are forwarded as they are, and requests without tools are forwarded byte for byte.

Response headers say what happened: `x-toolsift-tools: 942->9`, `x-toolsift-categories: git`,
`x-toolsift-search: 1`, `x-toolsift-fallback: timeout`.

## Configuration

`toolsift config --init` writes a commented file to your platform's config folder, and
`toolsift config` shows where it is and what's in effect. Every key is optional:

```toml
[server]
host = "127.0.0.1"
port = 8484
backend_url = "http://localhost:11434/v1"   # Ollama; LM Studio is http://localhost:1234/v1
timeout_s = 600

[routing]
enabled = true
context_length = 0          # 0 = read num_ctx from Ollama, else 8192
budget_share = 0.15         # share of the context the tool list may use
min_tools = 3
max_tools = 8
always_on = []              # glob patterns, e.g. ["time__*"]
deny = []                   # glob patterns; deny always wins
history_turns = 3
strategy = "two_step"       # or "flat"
category_threshold = 0.6
category_min_score = 0.0
max_search_rounds = 2
timeout_ms = 200            # slower routing forwards the original tools instead

[log]
enabled = false             # a local JSONL routing log; never leaves the machine
path = ""                   # empty = the platform's log folder

[stats]
enabled = false             # aggregate counters only, kept locally; v1 sends nothing
```

Environment variables override the file: `TOOLSIFT_<TABLE>_<KEY>`, for example
`TOOLSIFT_ROUTING_MAX_TOOLS=6`. A bad value stops startup and names the setting and its line.

## Privacy

- toolsift talks only to the backend you configure. There is no telemetry.
- It listens on 127.0.0.1 unless you change `host`.
- The routing log and stats are off by default and stay on your machine when on. The log
  records the model, tool names, counts and timings, never message text or tool arguments.
- Stats are counts only. `toolsift stats --preview` prints exactly what they hold.

## Does it help? RouterBench

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="bench/results/recall-dark.svg">
    <img alt="Share of prompts where an expected tool reaches the model, per strategy, for 100 and 942 tools" src="bench/results/recall-light.svg" width="640">
  </picture>
</p>

[RouterBench](bench/README.md) asks whether a right tool reaches the model at all: 145 labelled
prompts against real tool definitions from 45 MCP servers, every request held to an 8k context.

| Strategy | 100 tools | 942 tools |
|---|---|---|
| all tools, no proxy | doesn't fit (26k tokens) | doesn't fit (452k tokens) |
| flat BM25 | 79.7% | 74.5% |
| **two_step** (default) | **91.9%** | 72.4% |
| embeddings (all-MiniLM-L6-v2) | 85.1% | 80.7% |

What this does and doesn't show:

- With 100 tools, the default offers a right tool most often.
- With 942 tools it's level with flat BM25 (the confidence intervals overlap), and embeddings
  do better, mostly on vague prompts like "let everyone know I'm running late". They would add
  an 87 MB model download; that's an open question for a later version.
- This measures what the model is offered, not what it picks. Runs with Qwen3 8B and
  Llama 3.1 8B need an 8 GB GPU and haven't been done yet; [bench/README.md](bench/README.md)
  shows how.
- The category scoring was fixed after these prompts exposed a bug, so they are no longer a
  clean held-out test.

Full tables with intervals: [bench/results/README.md](bench/results/README.md).

## Known limits

- **The first request with a new tool list falls back.** Indexing ~1,000 tools takes 250–500 ms,
  over the 200 ms limit, so that request goes out with all tools. Later ones route in 10–25 ms.
  A busy CPU can also push routing past the limit. Raise `routing.timeout_ms` if you'd rather
  wait.
- **Token counts are estimates.** toolsift counts with tiktoken's `o200k_base`. Your model's
  tokenizer differs by a few percent, which the 10% margin is there to absorb.
- **Vague prompts are hard.** With 942 tools, prompts like "the machine is eating all its
  memory" get a right tool well under half the time; `search_tools` is the way back.
- **English only.** Tokenizing, stopwords and category keywords are English.

## Development

```bash
uv sync
```

```bash
uv run pytest
```

```bash
uv run ruff check && uv run ruff format --check && uv run pyright
```

## License

[Apache-2.0](LICENSE). The bundled demo catalog and the benchmark data are tool definitions
from MIT, Apache-2.0 and ISC licensed MCP servers; see
[src/toolsift/data/NOTICE.md](src/toolsift/data/NOTICE.md) and
[bench/collect_tools.py](bench/collect_tools.py).
