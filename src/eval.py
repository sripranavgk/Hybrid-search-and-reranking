"""Evaluate named retrieval setups over dev/test splits and save results/.

Metrics reported:
- recall@5: fraction of questions with >= 1 matching chunk in ranks 1..5
- MRR@10: mean reciprocal rank of first matching chunk in ranks 1..10 (0 if missed)
- p95 latency (ms): warmed up first, one query at a time, N repeats, incl. query embedding
- zero-result queries: for BM25, no tokenized query term appears in any chunk;
  for vector/hybrid/rerank, empty result list.

A result counts as a hit iff it matches any entry in the question's `golds`:
same doc, same subject code (null for scheme docs), and contains exact text span.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.config import (
    BM25_PATH,
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBED_MODEL_NAME,
    QUESTIONS_PATH,
    RESULTS_DIR,
    SEED,
    set_seed,
)
from src.indexes import (
    load_bm25_index,
    load_vector_collection,
    search_bm25,
    search_vector,
)
from src.validate_questions import chunk_matches_any_gold, get_chunk_code, load_jsonl

RetrieverFn = Callable[[str, int], tuple[list[tuple[dict[str, Any], float]], bool]]


def find_first_hit_rank(
    results: list[tuple[dict[str, Any], float]],
    golds: list[dict[str, Any]],
    max_k: int = 10,
) -> int | None:
    """Return 1-indexed rank of the first result matching any gold, else None."""
    for rank, (chunk, _score) in enumerate(results[:max_k], start=1):
        if chunk_matches_any_gold(chunk, golds):
            return rank
    return None


def compute_group_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute recall@5, MRR@10, and zero-result counts for a list of question records."""
    n = len(records)
    if n == 0:
        return {
            "n": 0,
            "hits_at_5": 0,
            "recall_at_5": 0.0,
            "mrr_at_10": 0.0,
            "zero_result_queries": 0,
            "zero_result_rate": 0.0,
        }

    hits_at_5 = sum(1 for r in records if r["hit_at_5"])
    mrr_sum = sum(r["rr_at_10"] for r in records)
    zero_count = sum(1 for r in records if r["zero_result"])
    return {
        "n": n,
        "hits_at_5": hits_at_5,
        "recall_at_5": round(hits_at_5 / n, 6),
        "mrr_at_10": round(mrr_sum / n, 6),
        "zero_result_queries": zero_count,
        "zero_result_rate": round(zero_count / n, 6),
    }


def compute_latency_stats(latencies_ms: list[float]) -> dict[str, float]:
    """Compute p50, p95, and mean latency in ms from individual query timings."""
    if not latencies_ms:
        return {"latency_p50_ms": 0.0, "latency_p95_ms": 0.0, "latency_mean_ms": 0.0}
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "latency_p50_ms": round(float(np.percentile(arr, 50)), 3),
        "latency_p95_ms": round(float(np.percentile(arr, 95)), 3),
        "latency_mean_ms": round(float(np.mean(arr)), 3),
    }


def compute_metrics(
    records: list[dict[str, Any]], latencies_ms: list[float]
) -> dict[str, Any]:
    """Aggregate overall metrics, latency stats, and per-type breakdown."""
    overall = compute_group_metrics(records)
    latency = compute_latency_stats(latencies_ms)
    by_type: dict[str, dict[str, Any]] = {}
    for qtype in ("meaning", "exact", "rare"):
        subset = [r for r in records if r["type"] == qtype]
        if subset:
            by_type[qtype] = compute_group_metrics(subset)
    return {
        **overall,
        **latency,
        "by_type": by_type,
    }


def build_retriever(
    setup: str,
    bm25_path: Path = BM25_PATH,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
    embed_model_name: str = EMBED_MODEL_NAME,
    bm25_weight: float | None = None,
    rrf_k: int = 60,
    candidates: int = 30,
    rerank_candidates_n: int | None = None,
) -> tuple[RetrieverFn, dict[str, Any]]:
    """Construct a (query, top_k) -> ([(chunk, score), ...], zero_result) function."""
    if setup == "bm25":
        bm25_bundle = load_bm25_index(bm25_path)

        def _bm25(query: str, top_k: int) -> tuple[list[tuple[dict[str, Any], float]], bool]:
            return search_bm25(query, bm25_bundle, top_k=top_k)

        return _bm25, {"bm25_path": str(bm25_path)}

    if setup == "vector":
        from sentence_transformers import SentenceTransformer

        set_seed(SEED)
        collection = load_vector_collection(chroma_dir, collection_name)
        embed_model = SentenceTransformer(embed_model_name)

        def _vector(query: str, top_k: int) -> tuple[list[tuple[dict[str, Any], float]], bool]:
            hits = search_vector(query, collection, embed_model, top_k=top_k)
            return hits, len(hits) == 0

        return _vector, {
            "chroma_dir": str(chroma_dir),
            "collection_name": collection_name,
            "embed_model": embed_model_name,
        }

    if setup == "hybrid":
        from sentence_transformers import SentenceTransformer

        from src.hybrid import load_selected_weight, rrf_fuse

        w_bm25 = load_selected_weight() if bm25_weight is None else bm25_weight
        set_seed(SEED)
        bm25_bundle = load_bm25_index(bm25_path)
        collection = load_vector_collection(chroma_dir, collection_name)
        embed_model = SentenceTransformer(embed_model_name)

        def _hybrid(query: str, top_k: int) -> tuple[list[tuple[dict[str, Any], float]], bool]:
            b_hits, _ = search_bm25(query, bm25_bundle, top_k=candidates)
            v_hits = search_vector(query, collection, embed_model, top_k=candidates)
            return rrf_fuse(b_hits, v_hits, bm25_weight=w_bm25, rrf_k=rrf_k, top_k=top_k)

        return _hybrid, {
            "bm25_weight": w_bm25,
            "vector_weight": round(1.0 - w_bm25, 1),
            "rrf_k": rrf_k,
            "candidates_per_retriever": candidates,
            "embed_model": embed_model_name,
        }

    if setup == "hybrid_rerank":
        from sentence_transformers import CrossEncoder, SentenceTransformer

        from src.config import RERANK_MODEL_NAME
        from src.hybrid import rrf_fuse
        from src.rerank import (
            FIXED_BM25_WEIGHT,
            load_selected_candidate_count,
            rerank_candidates,
        )

        w_bm25 = FIXED_BM25_WEIGHT if bm25_weight is None else bm25_weight
        cand_n = load_selected_candidate_count() if rerank_candidates_n is None else rerank_candidates_n
        set_seed(SEED)
        bm25_bundle = load_bm25_index(bm25_path)
        collection = load_vector_collection(chroma_dir, collection_name)
        embed_model = SentenceTransformer(embed_model_name)
        cross_encoder = CrossEncoder(RERANK_MODEL_NAME)
        seen_actual_counts: list[int] = []

        def _hybrid_rerank(query: str, top_k: int) -> tuple[list[tuple[dict[str, Any], float]], bool]:
            b_hits, _ = search_bm25(query, bm25_bundle, top_k=candidates)
            v_hits = search_vector(query, collection, embed_model, top_k=candidates)
            fused, zero = rrf_fuse(b_hits, v_hits, bm25_weight=w_bm25, rrf_k=rrf_k, top_k=cand_n)
            seen_actual_counts.append(len(fused))
            if zero:
                return [], True
            return rerank_candidates(query, fused, cross_encoder, top_k=top_k)

        return _hybrid_rerank, {
            "bm25_weight": w_bm25,
            "vector_weight": round(1.0 - w_bm25, 1),
            "rrf_k": rrf_k,
            "fusion_depth_per_retriever": candidates,
            "rerank_candidates": cand_n,
            "return_k": 5,
            "embed_model": embed_model_name,
            "rerank_model": RERANK_MODEL_NAME,
            "_actual_counts_ref": seen_actual_counts,
        }

    raise ValueError(f"Unknown setup: {setup!r}. Supported: bm25, vector, hybrid, hybrid_rerank")


def evaluate_setup(
    setup: str,
    split: str,
    retriever: RetrieverFn,
    questions: list[dict[str, Any]],
    top_k: int = 10,
    repeats: int = 3,
    warmup: int = 3,
    extra_meta: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run one named setup over questions from a split and return (summary, records)."""
    split_questions = [q for q in questions if q["split"] == split]
    if not split_questions:
        raise ValueError(f"No questions found for split={split!r}")

    # Warm up on first few queries (untimed).
    warmup_queries = [q["question"] for q in split_questions[: max(0, warmup)]]
    for wq in warmup_queries:
        retriever(wq, top_k)

    records: list[dict[str, Any]] = []
    all_latencies_ms: list[float] = []

    for q in split_questions:
        q_latencies: list[float] = []
        last_hits: list[tuple[dict[str, Any], float]] = []
        last_zero = False

        for _ in range(repeats):
            t0 = time.perf_counter()
            hits, zero_flag = retriever(q["question"], top_k)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            q_latencies.append(round(elapsed_ms, 3))
            all_latencies_ms.append(elapsed_ms)
            last_hits = hits
            last_zero = zero_flag

        first_hit_rank = None if last_zero else find_first_hit_rank(last_hits, q["golds"], max_k=top_k)
        hit_at_5 = first_hit_rank is not None and first_hit_rank <= 5
        rr_at_10 = (1.0 / first_hit_rank) if (first_hit_rank is not None and first_hit_rank <= 10) else 0.0

        top_rows: list[dict[str, Any]] = []
        for rank, (chunk, score) in enumerate(last_hits[:top_k], start=1):
            top_rows.append(
                {
                    "rank": rank,
                    "id": chunk["id"],
                    "doc": chunk["doc"],
                    "code": get_chunk_code(chunk),
                    "page": int(chunk["page"]),
                    "score": round(float(score), 6),
                    "is_hit": chunk_matches_any_gold(chunk, q["golds"]),
                }
            )

        records.append(
            {
                "id": q["id"],
                "type": q["type"],
                "split": q["split"],
                "question": q["question"],
                "first_hit_rank": first_hit_rank,
                "hit_at_5": hit_at_5,
                "rr_at_10": round(rr_at_10, 6),
                "zero_result": bool(last_zero),
                "median_latency_ms": round(float(np.median(q_latencies)), 3),
                "latencies_ms": q_latencies,
                "results": top_rows,
            }
        )

    metrics = compute_metrics(records, all_latencies_ms)
    summary: dict[str, Any] = {
        "setup": setup,
        "split": split,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "top_k": top_k,
        "repeats": repeats,
        "warmup": len(warmup_queries),
        "num_timed_runs": len(all_latencies_ms),
        **(extra_meta or {}),
        **metrics,
    }
    return summary, records


def save_eval_outputs(
    setup: str,
    split: str,
    summary: dict[str, Any],
    records: list[dict[str, Any]],
    results_dir: Path = RESULTS_DIR,
    prefix: str | None = None,
) -> tuple[Path, Path]:
    """Save summary JSON and per-question ranks JSONL to results_dir."""
    results_dir.mkdir(parents=True, exist_ok=True)
    stem = prefix or f"{setup}_{split}"
    summary_path = results_dir / f"{stem}_summary.json"
    ranks_path = results_dir / f"{stem}_ranks.jsonl"

    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with open(ranks_path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return summary_path, ranks_path


def print_summary(summary: dict[str, Any]) -> None:
    print(
        f"[{summary['setup']} / {summary['split']}] "
        f"n={summary['n']}  "
        f"recall@5={summary['recall_at_5']:.4f} ({summary['hits_at_5']}/{summary['n']})  "
        f"MRR@10={summary['mrr_at_10']:.4f}  "
        f"p95={summary['latency_p95_ms']:.2f}ms (p50={summary['latency_p50_ms']:.2f}ms)  "
        f"zero={summary['zero_result_queries']}"
    )
    for qtype, m in summary["by_type"].items():
        print(
            f"  {qtype:8s}: n={m['n']:2d}  recall@5={m['recall_at_5']:.4f} ({m['hits_at_5']}/{m['n']})  "
            f"MRR@10={m['mrr_at_10']:.4f}  zero={m['zero_result_queries']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a retrieval setup on dev/test split")
    parser.add_argument("--setup", required=True, choices=["bm25", "vector", "hybrid", "hybrid_rerank"])
    parser.add_argument("--split", required=True, choices=["dev", "test"])
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--bm25-weight", type=float, default=None)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--candidates", type=int, default=30)
    parser.add_argument("--rerank-candidates", type=int, default=None)
    args = parser.parse_args()

    set_seed(SEED)
    questions = load_jsonl(args.questions)
    retriever, meta = build_retriever(
        args.setup,
        bm25_weight=args.bm25_weight,
        rrf_k=args.rrf_k,
        candidates=args.candidates,
        rerank_candidates_n=args.rerank_candidates,
    )
    actual_counts_ref = meta.pop("_actual_counts_ref", None)
    summary, records = evaluate_setup(
        setup=args.setup,
        split=args.split,
        retriever=retriever,
        questions=questions,
        top_k=args.top_k,
        repeats=args.repeats,
        warmup=args.warmup,
        extra_meta=meta,
    )
    if actual_counts_ref is not None:
        from src.rerank import summarize_candidate_counts

        # Drop warmup calls; keep 1 count per unique query (last repeat matches all repeats).
        per_run = actual_counts_ref[args.warmup :]
        per_query = per_run[:: args.repeats] if args.repeats > 0 else per_run
        summary["actual_candidate_stats"] = summarize_candidate_counts(
            per_query, meta["rerank_candidates"]
        )
    summary_path, ranks_path = save_eval_outputs(
        args.setup, args.split, summary, records, results_dir=args.results_dir
    )
    print_summary(summary)
    print(f"Saved: {summary_path}")
    print(f"Saved: {ranks_path}")


if __name__ == "__main__":
    main()
