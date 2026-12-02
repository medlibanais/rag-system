# ragsys: cited answers over your company documents

Ask questions in plain language and get an answer **with the file it came from**, or an honest
"I couldn't find this" when the documents don't say.

![Demo: a new employee indexes the company docs and asks questions; every answer cites its source](docs/demo.gif)

<sub>Offline demo session (no API key needed). [MP4](docs/demo.mp4) · [animated replay](docs/demo.html) (open locally) · run it yourself: `python demo/demo.py`</sub>

| | |
|---|---|
| **Grounded** | Answers use only retrieved passages and carry `[n]` citations that map back to a file and character offset |
| **Honest** | Nothing relevant found → it says so and never calls the LLM; citations that point to no source are stripped |
| **Precise retrieval** | Dense search (top 20) → cross-encoder rerank → top 5 |
| **Pluggable storage** | Qdrant (server or embedded on disk) or FAISS (local files), same tests run against both |
| **Measured** | Retrieval hit rate / MRR / recall plus RAGAS faithfulness, relevancy, context precision and recall |
| **Bring your own key** | Each user supplies their own Anthropic key; none is bundled or stored |

## How it works

```mermaid
flowchart LR
    subgraph Ingest["Ingest (rag ingest)"]
        direction LR
        F["Files<br/>.md .txt .pdf"] --> C["Chunk<br/>800 chars, 120 overlap"]
        C --> E1["Embed<br/>bge-small"]
        E1 --> V[("Qdrant or FAISS")]
    end
    subgraph Ask["Ask (rag ask)"]
        direction LR
        Q["Question"] --> E2["Embed"]
        E2 --> S["Dense search<br/>top 20"]
        S --> R["Cross-encoder<br/>rerank, keep top 5"]
        R --> L["Claude<br/>sources only"]
        L --> A["Answer with<br/>[n] citations"]
    end
    V -.-> S
```

## Try it in 30 seconds (no API key, no downloads)

```bash
git clone https://github.com/medlibanais/rag-system && cd rag-system
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
python demo/demo.py                                   # the full scripted session
python demo/demo.py ask "What is the on-call stipend?"  # your own question
```

The demo runs the **real pipeline and CLI** (loading, chunking, Qdrant, retrieval, citation
handling, evaluation). Only two parts are simplified so it works offline: a word-matching embedder
instead of bge-small, and an extractive answerer that quotes the best sentence instead of Claude.
Expect correct sources but plainer wording than the real thing.

## Use it for real

```bash
pip install -e ".[eval,dev]"
export ANTHROPIC_API_KEY=sk-ant-...        # or just run `rag ask`: it asks, hidden input

rag ingest data/company_docs               # embedded Qdrant under .rag/, no server needed
rag ask "How many vacation days can I carry over?"
rag eval eval/company_docs.jsonl           # retrieval metrics + RAGAS
```

```
Up to 5 unused vacation days carry into the next year [1].

Sources:
  [1] hr/leave-policy.md (char 0)
```

* **Qdrant server:** `docker compose up -d`, then `RAG_QDRANT_URL=http://localhost:6333`
* **FAISS:** `--store faiss` or `RAG_STORE=faiss`
* **Your documents:** `rag ingest path/to/folder` (re-ingesting replaces changed files cleanly)

### Your own API key

Only `ask` and `eval` with RAGAS need a key; ingesting and `eval --no-ragas` work without one.
Set `ANTHROPIC_API_KEY` (environment or `.env`), or run `rag ask ...` in a terminal and paste it
when asked. It is kept in memory for that run only, never written to disk or logs. Create one at
[console.anthropic.com](https://console.anthropic.com) under Settings → API Keys.

## Configuration

All settings are environment variables (or a `.env` file). See [`.env.example`](.env.example).

| Variable | Default | Meaning |
|---|---|---|
| `RAG_STORE` | `qdrant` | `qdrant` or `faiss` |
| `RAG_QDRANT_URL` | unset | Qdrant server; unset means embedded on-disk Qdrant in `RAG_DATA_DIR` |
| `RAG_DATA_DIR` | `.rag` | Where local indexes live |
| `RAG_COLLECTION` | `company_docs` | Collection / index name |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `800` / `120` | Characters per chunk / overlap |
| `RAG_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Any FastEmbed model |
| `RAG_RERANKER_MODEL` | `Xenova/ms-marco-MiniLM-L-6-v2` | Empty string disables reranking |
| `RAG_CANDIDATES` / `RAG_TOP_K` | `20` / `5` | Recall pool / passages sent to the LLM |
| `RAG_MIN_SCORE` | unset | Drop passages scoring below this (lets it refuse off-topic questions) |
| `RAG_LLM_MODEL` / `RAG_LLM_EFFORT` | `claude-opus-5-5` / `medium` | Answer model and its effort level |

## Design decisions

| Concern | Choice | Why |
|---|---|---|
| Chunking | Recursive split on Markdown headings → paragraphs → sentences | Keeps sections intact; overlap protects facts that straddle a boundary |
| Chunk ids | `sha256(source, offset, text)` | Re-ingesting is an idempotent upsert; edited files replace their old chunks |
| Embeddings | `bge-small-en-v1.5` via FastEmbed (ONNX, CPU) | Strong quality per millisecond, no key or GPU |
| Retrieval | Dense top 20 → cross-encoder rerank → top 5 | Bi-encoders recall well; cross-encoders rank precisely |
| Generation | Claude Opus 5.5, cached system prompt, sources in XML tags | Grounded-only rules, prompt-injection guard, server-side refusal fallback |
| Citations | `[n]` markers mapped back to chunks; invalid ones stripped | A reader never sees a citation that points nowhere |
| Empty retrieval | Fixed "couldn't find this" reply, no LLM call | No hallucinated answers, no wasted tokens |
| Ingest safety | Embed everything first, then swap chunks in | A model failure can't leave a document half-replaced |

## Evaluation

* **Retrieval (deterministic, free):** source-level hit rate, MRR and recall against `expected_sources`.
* **RAGAS (LLM-judged):** faithfulness, response relevancy, context precision, context recall.

Cases are JSONL, one per line: `{"question", "reference", "expected_sources"}`. See
[`eval/company_docs.jsonl`](eval/company_docs.jsonl) (10 questions over the sample documents).

## Project layout

```
src/ragsys/
  loaders.py      .md / .txt / .pdf  ->  Document
  chunking.py     Document           ->  Chunk (stable ids, source offsets)
  embeddings.py   Embedder + Reranker seams, FastEmbed implementations
  stores/         VectorStore seam: qdrant_store.py, faiss_store.py
  retrieval.py    dense search + rerank
  generation.py   prompt, citation parsing, "no answer" handling
  llm.py          Anthropic client (cached system prompt, refusal fallback)
  pipeline.py     ingest() / ask()
  evaluation.py   retrieval metrics + RAGAS
  cli.py          rag ingest | ask | eval
data/company_docs/   sample policies (HR, finance, IT, engineering)
demo/                offline demo and replay generator
docs/                demo GIF, MP4 and HTML replay
tests/               67 tests
```

## Development

```bash
pytest                      # real-model tests auto-skip when models can't be downloaded
pytest -m models            # only the real embedding / reranker tests
ruff check . && mypy        # lint + strict typing
python demo/make_replay.py  # regenerate docs/demo.html (then re-record the GIF/MP4)
```

Tests sit at public seams: chunker, a vector-store contract run against both backends, retriever,
generator, pipeline, evaluation, CLI and the demo. Fakes are used only for the models (embedder,
reranker, LLM).

`graphify-out/` can hold a [Graphify](https://pypi.org/project/graphifyy/) knowledge graph of the
code; refresh it with `graphify update src`.

## Status

The full pipeline is tested end to end with stand-in models. The real embedding and reranking
models, live Claude answers and the RAGAS scores need network access and an API key, so run
`pytest -m models` and `rag eval eval/company_docs.jsonl` on your machine to see real numbers.
