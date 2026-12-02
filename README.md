# ragsys — cited answers over company documents

Retrieval-augmented generation in Python: chunk documents, embed them into **Qdrant** (or **FAISS**
locally), retrieve with a **cross-encoder reranker**, answer with **Claude** using verifiable `[n]`
source citations, and measure quality with **RAGAS** plus deterministic retrieval metrics.

```
files ─▶ load ─▶ chunk (LangChain splitter) ─▶ embed (bge-small, ONNX) ─▶ Qdrant | FAISS
question ─▶ embed ─▶ top-20 dense ─▶ rerank (MiniLM cross-encoder) ─▶ top-5 ─▶ Claude ─▶ answer + [n] sources
```

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[eval,dev]"

rag ingest data/company_docs            # embedded Qdrant under .rag/ (no server needed)
rag ask "How many vacation days can I carry over?"   # asks for your API key if not set
rag eval eval/company_docs.jsonl        # hit rate, MRR, recall + RAGAS metrics
rag eval eval/company_docs.jsonl --no-ragas   # retrieval metrics only, no API calls
```

### Your own API key

Each user brings their own Anthropic key; the app never ships one. Only `ask` and `eval` (with
RAGAS) need it — ingesting and `eval --no-ragas` work without a key.

* Set `ANTHROPIC_API_KEY` in the environment or a `.env` file, **or**
* just run `rag ask ...` in a terminal: it asks for the key with hidden input and keeps it in
  memory for that run only (never written to disk or logs).

Get a key at [console.anthropic.com](https://console.anthropic.com) → Settings → API Keys.

Use a Qdrant server with `docker compose up -d` and `RAG_QDRANT_URL=http://localhost:6333`,
or FAISS with `--store faiss` / `RAG_STORE=faiss`. All settings: `src/ragsys/config.py` (`RAG_*` env vars or `.env`).

Example output:

```
Up to 5 unused vacation days carry into the next year [1], and they expire on March 31 [1].

Sources:
  [1] hr/leave-policy.md (char N)
```

## Design decisions

| Concern | Choice | Why |
|---|---|---|
| Chunking | Recursive splitter on Markdown headings → paragraphs → sentences, 800 chars / 120 overlap | Keeps sections intact; overlap protects facts that straddle a boundary |
| Chunk ids | `sha256(source, offset, text)` | Re-ingesting is an idempotent upsert; edited files replace their old chunks |
| Embeddings | `BAAI/bge-small-en-v1.5` via FastEmbed (ONNX, CPU, no key) | Strong retrieval quality per millisecond; swap via `RAG_EMBEDDING_MODEL` |
| Retrieval | Dense top-20 → cross-encoder rerank → top-5 | Bi-encoders recall well; cross-encoders rank precisely |
| Generation | Claude Opus 5.5, cached system prompt, sources in XML tags | Grounded-only rules, prompt-injection guard, server-side refusal fallback |
| Citations | `[n]` markers mapped back to chunks; invalid markers stripped | A reader never sees a citation that points nowhere |
| No context | Returns "I couldn't find this…" without calling the LLM | No hallucinated answers on empty retrieval |
| Ingest safety | Embed everything, then swap chunks in the index | A model failure can't leave a document half-replaced |

## Evaluation

* **Retrieval (deterministic, free):** source-level hit rate, MRR and recall against `expected_sources`.
* **RAGAS (LLM-judged):** faithfulness, response relevancy, context precision, context recall.

Eval cases are JSONL: `{"question", "reference", "expected_sources"}` — see `eval/company_docs.jsonl`.

## Development

```bash
pytest                      # 65 tests; real-model tests auto-skip offline
pytest -m models            # only the real embedding/reranker tests
ruff check . && mypy        # lint + strict typing
```

Tests sit at public seams (chunker, vector-store contract run against both backends, retriever,
generator, pipeline, evaluation, CLI). Fakes are used only for models (embedder, reranker, LLM).

`graphify-out/` holds a [Graphify](https://pypi.org/project/graphifyy/) knowledge graph of the code
(`graph.html` to browse, `GRAPH_REPORT.md` for the summary). Refresh it with `graphify update src`.
