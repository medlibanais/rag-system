# ragsys: cited answers over your company documents

[![CI](https://github.com/medlibanais/rag-system/actions/workflows/ci.yml/badge.svg)](https://github.com/medlibanais/rag-system/actions/workflows/ci.yml)

Ask a question in plain language. Get an answer **and the file it came from** or an honest
"I couldn't find this" when the documents don't say.

**[▶ Watch the 50-second demo](docs/demo.mp4)**: a new employee indexes the company docs and asks
questions. (Demo mode: real pipeline, simplified embedder and answerer, as noted in the video.)

```
$ rag ask "How many vacation days can I carry over?"

Up to 5 unused vacation days carry into the next calendar year [1].

Sources:
  [1] hr/leave-policy.md (char 0)

$ rag ask "What is the CEO's salary?"

I couldn't find this in the provided documents.
```

## At a glance

| | |
|---|---|
| **Grounded** | Answers use only retrieved passages; every claim carries a `[n]` citation that maps to a file and character offset |
| **Honest** | Nothing relevant found → it says so and never calls the LLM; citations pointing to no source are stripped |
| **Precise** | Dense search (top 20) → cross-encoder rerank → top 5 passages to the LLM |
| **Pluggable storage** | Qdrant (server or embedded on disk) or FAISS (local files), tested with one shared contract |
| **Measured** | Hit rate, MRR, recall, plus RAGAS faithfulness, relevancy, context precision and recall |
| **Bring your own key** | Each user supplies their own Anthropic key; none is bundled or stored |

## How it works

### 1. Indexing documents (`rag ingest`)

```mermaid
flowchart LR
    F["Files<br/>.md .txt .pdf"] --> L["Load"]
    L --> C["Chunk<br/>800 chars, 120 overlap<br/>stable ids"]
    C --> E["Embed<br/>bge-small"]
    E --> S[("Qdrant<br/>or FAISS")]
```

Re-running ingest on an edited file **replaces** its old chunks, so stale text never lingers.

### 2. Answering a question (`rag ask`)

```mermaid
sequenceDiagram
    actor U as User
    participant R as Retriever
    participant V as Vector store
    participant X as Reranker
    participant C as Claude
    U->>R: question
    R->>V: embed question, fetch top 20
    V-->>R: 20 candidate passages
    R->>X: score each passage against the question
    X-->>R: best 5
    alt nothing relevant
        R-->>U: "I couldn't find this" (no LLM call)
    else passages found
        R->>C: question + numbered sources
        C-->>R: answer with [1] [2] markers
        R-->>U: answer + source list (invalid markers removed)
    end
```

### 3. Measuring quality (`rag eval`)

```mermaid
flowchart LR
    T["10 test questions<br/>eval/company_docs.jsonl"] --> P["Run the pipeline"]
    P --> M1["Retrieval metrics<br/>hit rate, MRR, recall<br/>free, no LLM"]
    P --> M2["RAGAS, judged by Claude<br/>faithfulness, relevancy<br/>context precision / recall"]
```

## Quick start

```bash
git clone https://github.com/medlibanais/rag-system && cd rag-system
python -m venv .venv && . .venv/bin/activate
pip install -e ".[eval,dev]"

rag ingest data/company_docs              # embedded Qdrant under .rag/, no server needed
rag ask "How many vacation days can I carry over?"
rag eval eval/company_docs.jsonl          # retrieval metrics + RAGAS
rag eval eval/company_docs.jsonl --no-ragas   # retrieval metrics only, no API calls
```

* **Qdrant server:** `docker compose up -d`, then `RAG_QDRANT_URL=http://localhost:6333`
* **FAISS:** `--store faiss` or `RAG_STORE=faiss`
* **Your own documents:** `rag ingest path/to/folder`

### Your own API key

Only `ask` and `eval` with RAGAS need a key. Ingesting and `eval --no-ragas` work without one.

1. Create a key at [console.anthropic.com](https://console.anthropic.com) → Settings → API Keys.
2. Set `ANTHROPIC_API_KEY` (environment or `.env`), **or** just run `rag ask ...` in a terminal and
   paste it when asked (input is hidden).

The key stays in memory for that run only. It is never written to disk or logs.

## Configuration

Environment variables or a `.env` file ([`.env.example`](.env.example)).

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
| `RAG_MIN_SCORE` | unset | Drop passages scoring below this (helps it refuse off-topic questions) |
| `RAG_LLM_MODEL` / `RAG_LLM_EFFORT` | `claude-opus-5-5` / `medium` | Answer model and its effort level |

## Design decisions

| Concern | Choice | Why |
|---|---|---|
| Chunking | Recursive split on Markdown headings → paragraphs → sentences | Keeps sections intact; overlap protects facts that straddle a boundary |
| Chunk ids | `sha256(source, offset, text)` | Re-ingesting is an idempotent upsert |
| Embeddings | `bge-small-en-v1.5` via FastEmbed (ONNX, CPU) | Strong quality per millisecond, no key or GPU |
| Retrieval | Dense top 20 → cross-encoder rerank → top 5 | Bi-encoders recall well; cross-encoders rank precisely |
| Generation | Claude Opus 5.5, cached system prompt, sources in XML tags | Grounded-only rules, prompt-injection guard, server-side refusal fallback |
| Citations | `[n]` markers mapped back to chunks; invalid ones stripped | A reader never sees a citation that points nowhere |
| Empty retrieval | Fixed "couldn't find this" reply, no LLM call | No hallucinated answers, no wasted tokens |
| Ingest safety | Embed everything first, then swap chunks in | A model failure can't leave a document half-replaced |

## Project layout

```
src/ragsys/
  loaders.py      .md / .txt / .pdf  →  Document
  chunking.py     Document           →  Chunk (stable ids, source offsets)
  embeddings.py   Embedder + Reranker seams, FastEmbed implementations
  stores/         VectorStore seam: qdrant_store.py, faiss_store.py
  retrieval.py    dense search + rerank
  generation.py   prompt, citation parsing, "no answer" handling
  llm.py          Anthropic client (cached system prompt, refusal fallback)
  pipeline.py     ingest() / ask()
  evaluation.py   retrieval metrics + RAGAS
  cli.py          rag ingest | ask | eval
data/company_docs/   sample policies (HR, finance, IT, engineering)
eval/                10-question evaluation set
docs/demo.mp4        the demo video
tests/               65 tests
```

## Development

GitHub Actions runs Python 3.11 linting (`ruff check .`), strict typing (`mypy`), and the
65 deterministic tests (`pytest -m "not models"`) on pushes and pull requests. These tests
need no API keys. The three real embedding/reranker tests are intentionally excluded from
automatic CI because they download external model files; run them from **Actions → CI → Run
workflow** with **run_model_tests** enabled, or locally with `pytest -m models`.

```bash
pytest                  # real-model tests auto-skip when models can't be downloaded
pytest -m models        # only the real embedding / reranker tests
ruff check . && mypy    # lint + strict typing
```

Tests sit at public seams: chunker, a vector-store contract run against both backends, retriever,
generator, pipeline, evaluation and CLI. Fakes are used only for the models (embedder, reranker,
LLM).

## Status

The full pipeline is tested end to end with stand-in models. The real embedding and reranking
models, live Claude answers and RAGAS scores need network access and an API key. Run
`pytest -m models` and `rag eval eval/company_docs.jsonl` on your machine to see real numbers.
