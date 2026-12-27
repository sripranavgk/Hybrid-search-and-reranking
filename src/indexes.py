"""Build and query both BM25 and Chroma vector indexes from data/chunks.jsonl only."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

from src.config import (
    BM25_PATH,
    CHROMA_DIR,
    CHUNKS_PATH,
    COLLECTION_NAME,
    EMBED_MAX_TOKENS,
    EMBED_MODEL_NAME,
    set_seed,
)
from src.tokenizer import tokenize


def load_chunks(chunks_path: Path = CHUNKS_PATH) -> list[dict[str, Any]]:
    """Load chunks deterministically from data/chunks.jsonl."""
    chunks: list[dict[str, Any]] = []
    with open(chunks_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            chunks.append(json.loads(line))
    return chunks


def check_token_limits(
    chunks_path: Path = CHUNKS_PATH,
    embed_model_name: str = EMBED_MODEL_NAME,
    max_tokens: int = EMBED_MAX_TOKENS,
) -> dict[str, Any]:
    """Count chunks in chunks.jsonl exceeding the embedding model token limit."""
    chunks = load_chunks(chunks_path)
    tokenizer = AutoTokenizer.from_pretrained(embed_model_name)
    over: list[dict[str, Any]] = []
    lengths: list[int] = []

    for ch in chunks:
        n_tok = len(tokenizer.encode(ch["text"], add_special_tokens=True))
        lengths.append(n_tok)
        if n_tok > max_tokens:
            over.append({"id": ch["id"], "doc": ch["doc"], "page": ch["page"], "tokens": n_tok})

    lengths_sorted = sorted(lengths)
    n = len(lengths_sorted)
    return {
        "total_chunks": len(chunks),
        "embed_model": embed_model_name,
        "max_tokens": max_tokens,
        "over_limit_count": len(over),
        "over_limit_chunks": over[:20],
        "token_min": lengths_sorted[0] if n else 0,
        "token_median": lengths_sorted[n // 2] if n else 0,
        "token_max": lengths_sorted[-1] if n else 0,
    }


def build_bm25_index(
    chunks_path: Path = CHUNKS_PATH, out_path: Path = BM25_PATH
) -> dict[str, Any]:
    """Build BM25Okapi index from chunks.jsonl only and persist to out_path."""
    chunks = load_chunks(chunks_path)
    tokenized_docs = [tokenize(ch["text"]) for ch in chunks]
    bm25 = BM25Okapi(tokenized_docs)
    vocab = set(bm25.idf.keys())

    payload = {
        "bm25": bm25,
        "chunks": chunks,
        "vocab": vocab,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as fh:
        pickle.dump(payload, fh)

    return {
        "bm25_path": str(out_path),
        "num_docs": len(chunks),
        "vocab_size": len(vocab),
    }


def build_vector_index(
    chunks_path: Path = CHUNKS_PATH,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
    embed_model_name: str = EMBED_MODEL_NAME,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Build persistent Chroma cosine index from chunks.jsonl only."""
    set_seed()
    chunks = load_chunks(chunks_path)
    ids = [ch["id"] for ch in chunks]
    texts = [ch["text"] for ch in chunks]
    metadatas = [{"doc": ch["doc"], "page": int(ch["page"])} for ch in chunks]

    model = SentenceTransformer(embed_model_name)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    try:
        client.delete_collection(name=collection_name)
    except Exception:
        pass
    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    insert_batch = 256
    for start in range(0, len(chunks), insert_batch):
        end = min(len(chunks), start + insert_batch)
        collection.add(
            ids=ids[start:end],
            documents=texts[start:end],
            metadatas=metadatas[start:end],
            embeddings=embeddings[start:end].tolist(),
        )

    return {
        "chroma_dir": str(chroma_dir),
        "collection_name": collection_name,
        "num_docs": collection.count(),
        "embed_model": embed_model_name,
        "embedding_dim": int(embeddings.shape[1]),
    }


def load_bm25_index(bm25_path: Path = BM25_PATH) -> dict[str, Any]:
    with open(bm25_path, "rb") as fh:
        return pickle.load(fh)


def load_vector_collection(
    chroma_dir: Path = CHROMA_DIR, collection_name: str = COLLECTION_NAME
) -> Any:
    client = chromadb.PersistentClient(path=str(chroma_dir))
    return client.get_collection(name=collection_name)


def search_bm25(
    query: str, bm25_bundle: dict[str, Any], top_k: int = 10
) -> tuple[list[tuple[dict[str, Any], float]], bool]:
    """Return (top_k [(chunk, score), ...], is_zero_result).

    is_zero_result is True when no tokenized query term appears in any chunk.
    """
    q_tokens = tokenize(query)
    vocab: set[str] = bm25_bundle["vocab"]
    if not q_tokens or not any(tok in vocab for tok in q_tokens):
        return [], True

    bm25: BM25Okapi = bm25_bundle["bm25"]
    chunks: list[dict[str, Any]] = bm25_bundle["chunks"]
    scores = bm25.get_scores(q_tokens)
    ranked_indices = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), chunks[i]["id"]))[:top_k]
    return [(chunks[i], float(scores[i])) for i in ranked_indices], False


def search_vector(
    query: str,
    collection: Any,
    embed_model: SentenceTransformer,
    top_k: int = 10,
) -> list[tuple[dict[str, Any], float]]:
    """Return top_k [(chunk, cosine_similarity), ...] from Chroma."""
    q_emb = embed_model.encode([query], normalize_embeddings=True, convert_to_numpy=True)
    res = collection.query(
        query_embeddings=q_emb.tolist(),
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    out: list[tuple[dict[str, Any], float]] = []
    for cid, doc_text, meta, dist in zip(
        res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        chunk = {"id": cid, "doc": meta["doc"], "page": int(meta["page"]), "text": doc_text}
        # Chroma cosine distance = 1 - cosine_similarity
        out.append((chunk, float(1.0 - dist)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build/check/query BM25 and Chroma indexes")
    parser.add_argument("--build", action="store_true", help="Build both BM25 and Chroma indexes")
    parser.add_argument("--build-bm25", action="store_true", help="Build BM25 index only")
    parser.add_argument("--build-vector", action="store_true", help="Build Chroma vector index only")
    parser.add_argument("--check-tokens", action="store_true", help="Check chunk token limits")
    parser.add_argument("--query", type=str, default=None, help="Quick BM25 query test")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    if args.build or args.build_bm25:
        info = build_bm25_index()
        print(f"BM25 index built: {info}")
    if args.build or args.build_vector:
        info = build_vector_index()
        print(f"Vector index built: {info}")
    if args.build or args.check_tokens:
        report = check_token_limits()
        print(
            f"Token check ({report['embed_model']}, limit={report['max_tokens']}): "
            f"total={report['total_chunks']} min={report['token_min']} "
            f"median={report['token_median']} max={report['token_max']} "
            f"over_limit={report['over_limit_count']}"
        )
        if report["over_limit_chunks"]:
            print("Sample chunks over limit:", report["over_limit_chunks"][:5])
    if args.query:
        bundle = load_bm25_index()
        hits, zero = search_bm25(args.query, bundle, top_k=args.top_k)
        print(f"BM25 query={args.query!r} zero_result={zero}")
        for rank, (ch, score) in enumerate(hits, start=1):
            first_line = ch["text"].splitlines()[0] if ch["text"] else ""
            print(f"  {rank}. [{score:.3f}] {ch['id']} ({ch['doc']} p{ch['page']}) | {first_line}")


if __name__ == "__main__":
    main()
