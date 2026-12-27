# Hybrid search + reranking engine

Goal: compare vector, BM25, hybrid (RRF) and hybrid + reranker retrieval on the same
chunks, and report recall@5, MRR@10, p95 latency and zero-result queries.

## Stack
- Python, rank_bm25, the vector store and embedding model already in this repo
  (if none: Chroma with cosine distance, BAAI/bge-small-en-v1.5)
- Reranker: cross-encoder/ms-marco-MiniLM-L6-v2, run locally
- FastAPI. No Elasticsearch, no paid APIs unless I ask.

## Rules
- Read the existing code first and reuse it. Do not rewrite working parts.
- Both indexes are built from one file, data/chunks.jsonl, with stable chunk IDs.
- Never edit, drop or reword test questions or gold text to improve a score.
- Tune only on split="dev". Report final numbers on split="test".
- Every number in the README must come from a file in results/. Never invent one.
- If a simpler method wins or ties, say so.
- Fix random seeds and pin versions in requirements.txt.
- After a change to retrieval or eval code, run the tests with pytest.
- Never commit API keys or .env files.
