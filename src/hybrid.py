"""Hybrid search via weighted Reciprocal Rank Fusion (RRF).

Combines top-N candidates from BM25 and Chroma vector search:
    score(chunk) = sum(weight / (rrf_k + rank))   (1-indexed rank)

Tuned strictly on split="dev"; selected weight is saved to
results/hybrid_dev_grid.json and evaluated once on split="test".
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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
from src.validate_questions import load_jsonl

DEFAULT_RRF_K = 60
DEFAULT_CANDIDATES = 30
WEIGHT_GRID = [round(i * 0.1, 1) for i in range(11)]
GRID_PATH = RESULTS_DIR / "hybrid_dev_grid.json"


def rrf_fuse(
    bm25_results: list[tuple[dict[str, Any], float]],
    vector_results: list[tuple[dict[str, Any], float]],
    bm25_weight: float,
    rrf_k: int = DEFAULT_RRF_K,
    top_k: int = 10,
) -> tuple[list[tuple[dict[str, Any], float]], bool]:
    """Fuse BM25 and vector ranked lists via weighted RRF.

    Returns (top_k [(chunk, rrf_score), ...], is_zero_result).
    """
    if not (0.0 <= bm25_weight <= 1.0):
        raise ValueError(f"bm25_weight must be in [0, 1], got {bm25_weight}")

    vector_weight = 1.0 - bm25_weight
    scores: dict[str, float] = {}
    chunks_by_id: dict[str, dict[str, Any]] = {}

    if bm25_weight > 0.0:
        for rank, (chunk, _raw_score) in enumerate(bm25_results, start=1):
            cid = chunk["id"]
            chunks_by_id[cid] = chunk
            scores[cid] = scores.get(cid, 0.0) + bm25_weight / (rrf_k + rank)

    if vector_weight > 0.0:
        for rank, (chunk, _raw_score) in enumerate(vector_results, start=1):
            cid = chunk["id"]
            chunks_by_id[cid] = chunk
            scores[cid] = scores.get(cid, 0.0) + vector_weight / (rrf_k + rank)

    if not scores:
        return [], True

    ranked_ids = sorted(scores.keys(), key=lambda cid: (-scores[cid], cid))[:top_k]
    return [(chunks_by_id[cid], float(scores[cid])) for cid in ranked_ids], False


def select_best_weight(grid_rows: list[dict[str, Any]]) -> tuple[dict[str, Any], list[float]]:
    """Select best grid row by recall@5, then MRR@10, then closest to 0.5."""
    if not grid_rows:
        raise ValueError("grid_rows cannot be empty")

    best_pair = max((r["recall_at_5"], r["mrr_at_10"]) for r in grid_rows)
    tied = [r for r in grid_rows if (r["recall_at_5"], r["mrr_at_10"]) == best_pair]
    tied_weights = sorted(r["bm25_weight"] for r in tied)
    chosen = min(tied, key=lambda r: (abs(r["bm25_weight"] - 0.5), r["bm25_weight"]))
    return chosen, tied_weights


def load_selected_weight(grid_path: Path = GRID_PATH) -> float:
    """Read selected_bm25_weight from saved dev grid JSON."""
    payload = json.loads(grid_path.read_text(encoding="utf-8"))
    return float(payload["selected_bm25_weight"])


def run_dev_grid(
    questions_path: Path = QUESTIONS_PATH,
    results_dir: Path = RESULTS_DIR,
    bm25_path: Path = BM25_PATH,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
    embed_model_name: str = EMBED_MODEL_NAME,
    rrf_k: int = DEFAULT_RRF_K,
    candidates: int = DEFAULT_CANDIDATES,
    top_k: int = 10,
    repeats: int = 3,
    warmup: int = 3,
) -> dict[str, Any]:
    """Grid BM25 weight 0.0..1.0 on dev split only, save grid + winning dev eval."""
    from sentence_transformers import SentenceTransformer

    from src.eval import (
        compute_metrics,
        evaluate_setup,
        find_first_hit_rank,
        print_summary,
        save_eval_outputs,
    )

    set_seed(SEED)
    questions = load_jsonl(questions_path)
    dev_questions = [q for q in questions if q["split"] == "dev"]
    if not dev_questions:
        raise ValueError("No dev questions found")

    bm25_bundle = load_bm25_index(bm25_path)
    collection = load_vector_collection(chroma_dir, collection_name)
    embed_model = SentenceTransformer(embed_model_name)

    # Pre-fetch top-N candidates from both retrievers once for exact weight comparison.
    prefetched: list[tuple[dict[str, Any], list[tuple[dict[str, Any], float]], list[tuple[dict[str, Any], float]]]] = []
    for q in dev_questions:
        b_hits, _ = search_bm25(q["question"], bm25_bundle, top_k=candidates)
        v_hits = search_vector(q["question"], collection, embed_model, top_k=candidates)
        prefetched.append((q, b_hits, v_hits))

    grid_rows: list[dict[str, Any]] = []
    for w in WEIGHT_GRID:
        records: list[dict[str, Any]] = []
        for q, b_hits, v_hits in prefetched:
            fused, zero_flag = rrf_fuse(b_hits, v_hits, bm25_weight=w, rrf_k=rrf_k, top_k=top_k)
            first_rank = None if zero_flag else find_first_hit_rank(fused, q["golds"], max_k=top_k)
            hit_at_5 = first_rank is not None and first_rank <= 5
            rr_at_10 = (1.0 / first_rank) if (first_rank is not None and first_rank <= 10) else 0.0
            records.append(
                {
                    "id": q["id"],
                    "type": q["type"],
                    "hit_at_5": hit_at_5,
                    "rr_at_10": round(rr_at_10, 6),
                    "zero_result": zero_flag,
                }
            )
        metrics = compute_metrics(records, latencies_ms=[])
        grid_rows.append(
            {
                "bm25_weight": w,
                "vector_weight": round(1.0 - w, 1),
                "n": metrics["n"],
                "hits_at_5": metrics["hits_at_5"],
                "recall_at_5": metrics["recall_at_5"],
                "mrr_at_10": metrics["mrr_at_10"],
                "zero_result_queries": metrics["zero_result_queries"],
                "by_type": metrics["by_type"],
            }
        )

    chosen, tied_weights = select_best_weight(grid_rows)
    selected_w = chosen["bm25_weight"]

    grid_payload = {
        "split": "dev",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "rrf_k": rrf_k,
        "candidates_per_retriever": candidates,
        "top_k": top_k,
        "selection_rule": "max(recall@5, MRR@10), ties broken closest to 0.5",
        "selected_bm25_weight": selected_w,
        "selected_vector_weight": round(1.0 - selected_w, 1),
        "tied_best_weights": tied_weights,
        "grid": grid_rows,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    grid_path = results_dir / "hybrid_dev_grid.json"
    grid_path.write_text(json.dumps(grid_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # End-to-end warmed-up latency eval for the winning weight on dev.
    def _hybrid_retriever(query: str, k: int) -> tuple[list[tuple[dict[str, Any], float]], bool]:
        b_hits, _ = search_bm25(query, bm25_bundle, top_k=candidates)
        v_hits = search_vector(query, collection, embed_model, top_k=candidates)
        return rrf_fuse(b_hits, v_hits, bm25_weight=selected_w, rrf_k=rrf_k, top_k=k)

    dev_summary, dev_records = evaluate_setup(
        setup="hybrid",
        split="dev",
        retriever=_hybrid_retriever,
        questions=questions,
        top_k=top_k,
        repeats=repeats,
        warmup=warmup,
        extra_meta={
            "bm25_weight": selected_w,
            "vector_weight": round(1.0 - selected_w, 1),
            "rrf_k": rrf_k,
            "candidates_per_retriever": candidates,
            "embed_model": embed_model_name,
        },
    )
    summary_path, ranks_path = save_eval_outputs(
        "hybrid", "dev", dev_summary, dev_records, results_dir=results_dir
    )

    print("Dev RRF grid search (rrf_k=60, top-30 each):")
    for row in grid_rows:
        mark = " <-- SELECTED" if row["bm25_weight"] == selected_w else ""
        print(
            f"  w_bm25={row['bm25_weight']:.1f}  w_vec={row['vector_weight']:.1f}  "
            f"recall@5={row['recall_at_5']:.4f} ({row['hits_at_5']}/{row['n']})  "
            f"MRR@10={row['mrr_at_10']:.4f}  zero={row['zero_result_queries']}{mark}"
        )
    if len(tied_weights) > 1:
        print(f"Tied best weights on (recall@5, MRR@10): {tied_weights} -> chose {selected_w} (closest to 0.5)")
    print(f"Saved grid: {grid_path}")
    print_summary(dev_summary)
    print(f"Saved: {summary_path}")
    print(f"Saved: {ranks_path}")
    return grid_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid RRF dev grid search")
    parser.add_argument("--grid-dev", action="store_true", help="Run BM25 weight grid on dev split only")
    parser.add_argument("--rrf-k", type=int, default=DEFAULT_RRF_K)
    parser.add_argument("--candidates", type=int, default=DEFAULT_CANDIDATES)
    args = parser.parse_args()

    if args.grid_dev:
        run_dev_grid(rrf_k=args.rrf_k, candidates=args.candidates)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
