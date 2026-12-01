# Graph Report - src  (2026-12-01)

## Corpus Check
- 17 files · ~3,375 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 188 nodes · 425 edges · 11 communities (5 shown, 6 thin omitted)
- Extraction: 89% EXTRACTED · 11% INFERRED · 0% AMBIGUOUS · INFERRED: 46 edges (avg confidence: 0.92)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- cli.py
- models.py
- pipeline.py
- ScoredChunk
- chunking.py
- VectorStore
- llm.py
- FastEmbedEmbedder
- FaissStore
- QdrantStore

## God Nodes (most connected - your core abstractions)
1. `ScoredChunk` - 23 edges
2. `RAGPipeline` - 20 edges
3. `VectorStore` - 18 edges
4. `Chunk` - 17 edges
5. `Embedder` - 15 edges
6. `build_pipeline()` - 14 edges
7. `FaissStore` - 14 edges
8. `QdrantStore` - 14 edges
9. `Answer` - 13 edges
10. `Chunker` - 11 edges

## Surprising Connections (you probably didn't know these)
- `Chunker` --uses--> `Chunk`  [INFERRED]
  src/ragsys/chunking.py → src/ragsys/models.py
- `RAGPipeline` --uses--> `Chunker`  [INFERRED]
  src/ragsys/pipeline.py → src/ragsys/chunking.py
- `_default_factory()` --uses--> `RAGPipeline`  [INFERRED]
  src/ragsys/cli.py → src/ragsys/pipeline.py
- `ragas_metrics()` --uses--> `Embedder`  [INFERRED]
  src/ragsys/evaluation.py → src/ragsys/embeddings.py
- `build_pipeline()` --uses--> `Embedder`  [INFERRED]
  src/ragsys/factory.py → src/ragsys/embeddings.py

## Import Cycles
- None detected.

## Communities (11 total, 6 thin omitted)

### Community 0 - "cli.py"
Cohesion: 0.08
Nodes (13): _default_factory(), format_answer(), main(), _parser(), Settings, EvalCase, load_cases(), ragas_metrics() (+5 more)

### Community 1 - "models.py"
Cohesion: 0.15
Nodes (5): Chunk, chunk_from_payload(), chunk_to_payload(), validate_batch(), _int_id()

### Community 2 - "pipeline.py"
Cohesion: 0.17
Nodes (6): CrossEncoderReranker, Embedder, Reranker, AnswerGenerator, RAGPipeline, Retriever

### Community 3 - "ScoredChunk"
Cohesion: 0.13
Nodes (6): _Retriever, build_prompt(), LLM, _resolve_citations(), Citation, ScoredChunk

### Community 4 - "chunking.py"
Cohesion: 0.16
Nodes (6): chunk_id(), Chunker, _files(), load_documents(), _read(), Document

## Knowledge Gaps
- **6 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `ScoredChunk` connect `ScoredChunk` to `cli.py`, `models.py`, `pipeline.py`, `VectorStore`, `FastEmbedEmbedder`, `FaissStore`, `QdrantStore`?**
  _High betweenness centrality (0.154) - this node is a cross-community bridge._
- **Are the 8 inferred relationships involving `ScoredChunk` (e.g. with `_Retriever` and `AnswerGenerator`) actually correct?**
  _`ScoredChunk` has 8 INFERRED edges - model-reasoned connections that need verification._
- **Should `cli.py` be split into smaller, more focused modules?**
  _Cohesion score 0.08461538461538462 - nodes in this community are weakly interconnected._
- **Why does `RAGPipeline` connect `pipeline.py` to `cli.py`, `ScoredChunk`, `chunking.py`, `VectorStore`?**
  _High betweenness centrality (0.086) - this node is a cross-community bridge._
- **Are the 7 inferred relationships involving `RAGPipeline` (e.g. with `_default_factory()` and `Chunker`) actually correct?**
  _`RAGPipeline` has 7 INFERRED edges - model-reasoned connections that need verification._
- **Should `ScoredChunk` be split into smaller, more focused modules?**
  _Cohesion score 0.12857142857142856 - nodes in this community are weakly interconnected._
- **Why does `QdrantStore` connect `QdrantStore` to `cli.py`, `models.py`, `pipeline.py`, `ScoredChunk`?**
  _High betweenness centrality (0.086) - this node is a cross-community bridge._