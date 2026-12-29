"""Local cross-encoder reranking over hybrid RRF candidates.

Uses cross-encoder/ms-marco-MiniLM-L6-v2 on top of Phase 4's fixed RRF fusion
(w_bm25=0.7, w_vec=0.3, rrf_k=60, top 30 from each retriever — never altered).
Compares candidate counts (20, 30, 50) strictly on split="dev", reporting the
actual available candidate count when fewer than requested exist.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src.config import (
    BM25_PATH,
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBED_MODEL_NAME,
    QUESTIONS_PATH,
    RERANK_MODEL_NAME,
    RESULTS_DIR,
    SEED,
    set_seed,
)
from src.hybrid import DEFAULT_CANDIDATES, DEFAULT_RRF_K, rrf_fuse
from src.indexes import (
    load_bm25_index,
    load_vector_collection,
    search_bm25,
    search_vector,
)
from src.validate_questions import load_jsonl

FIXED_BM25_WEIGHT = 0.7
FIXED_VECTOR_WEIGHT = 0.3
CANDIDATE_COUNTS = (20, 30, 50)
SWEEP_PATH = RESULTS_DIR / "rerank_dev_sweep.json"


def rerank_candidates(
    query: str,
    candidates: list[tuple[dict[str, Any], float]],
    cross_encoder: Any,
    top_k: int = 10,
) -> tuple[list[tuple[dict[str, Any], float]], bool]:
    """Score (query, chunk_text) pairs with cross_encoder and return top_k sorted.

    Returns (top_k [(chunk, rerank_score), ...], is_zero_result).
    """
    if not candidates:
        return [], True

    chunks = [ch for ch, _score in candidates]
    pairs = [(query, ch["text"]) for ch in chunks]
    scores = cross_encoder.predict(pairs, show_progress_bar=False)
    scored = [(ch, float(sc)) for ch, sc in zip(chunks, scores)]
    scored.sort(key=lambda pair: (-pair[1], pair[0]["id"]))
    return scored[:top_k], False


def select_best_candidate_count(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Pick by recall@5, then MRR@10, then fewest requested candidates."""
    if not rows:
        raise ValueError("rows cannot be empty")
    return max(
        rows,
        key=lambda r: (r["recall_at_5"], r["mrr_at_10"], -r["requested_candidates"]),
    )


def summarize_candidate_counts(actual_counts: list[int], requested: int) -> dict[str, Any]:
    """Summarize actual fused candidate counts passed to the cross-encoder."""
    if not actual_counts:
        return {
            "requested": requested,
            "min": 0,
            "median": 0.0,
            "mean": 0.0,
            "max": 0,
            "queries_below_requested": 0,
        }
    arr = np.asarray(actual_counts, dtype=np.float64)
    return {
        "requested": requested,
        "min": int(np.min(arr)),
        "median": round(float(np.median(arr)), 1),
        "mean": round(float(np.mean(arr)), 2),
        "max": int(np.max(arr)),
        "queries_below_requested": int(sum(1 for c in actual_counts if c < requested)),
    }


def load_selected_candidate_count(sweep_path: Path = SWEEP_PATH) -> int:
    payload = json.loads(sweep_path.read_text(encoding="utf-8"))
    return int(payload["selected_candidate_count"])


def run_dev_sweep(
    candidate_counts: tuple[int, ...] = CANDIDATE_COUNTS,
    bm25_weight: float = FIXED_BM25_WEIGHT,
    rrf_k: int = DEFAULT_RRF_K,
    fusion_depth: int = DEFAULT_CANDIDATES,
    top_k: int = 10,
    return_k: int = 5,
    repeats: int = 3,
    warmup: int = 3,
    questions_path: Path = QUESTIONS_PATH,
    results_dir: Path = RESULTS_DIR,
    bm25_path: Path = BM25_PATH,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
    embed_model_name: str = EMBED_MODEL_NAME,
    rerank_model_name: str = RERANK_MODEL_NAME,
) -> dict[str, Any]:
    """Compare rerank candidate counts (20, 30, 50) on dev split only."""
    from sentence_transformers import CrossEncoder, SentenceTransformer

    from src.eval import evaluate_setup, print_summary, save_eval_outputs

    set_seed(SEED)
    questions = load_jsonl(questions_path)
    dev_questions = [q for q in questions if q["split"] == "dev"]
    if not dev_questions:
        raise ValueError("No dev questions found")

    bm25_bundle = load_bm25_index(bm25_path)
    collection = load_vector_collection(chroma_dir, collection_name)
    embed_model = SentenceTransformer(embed_model_name)
    cross_encoder = CrossEncoder(rerank_model_name)

    # Record actual available fused candidate pool size (fusion_depth=30 from each retriever).
    available_counts: list[int] = []
    for q in dev_questions:
        b_hits, _ = search_bm25(q["question"], bm25_bundle, top_k=fusion_depth)
        v_hits = search_vector(q["question"], collection, embed_model, top_k=fusion_depth)
        fused_all, _ = rrf_fuse(
            b_hits, v_hits, bm25_weight=bm25_weight, rrf_k=rrf_k, top_k=fusion_depth * 2
        )
        available_counts.append(len(fused_all))

    sweep_rows: list[dict[str, Any]] = []
    eval_by_count: dict[int, tuple[dict[str, Any], list[dict[str, Any]]]] = {}

    for cand_n in candidate_counts:
        actual_used = [min(c, cand_n) for c in available_counts]
        cand_stats = summarize_candidate_counts(actual_used, cand_n)

        def _retriever(
            query: str, k: int, _cand_n: int = cand_n
        ) -> tuple[list[tuple[dict[str, Any], float]], bool]:
            b_hits, _ = search_bm25(query, bm25_bundle, top_k=fusion_depth)
            v_hits = search_vector(query, collection, embed_model, top_k=fusion_depth)
            fused, zero = rrf_fuse(
                b_hits, v_hits, bm25_weight=bm25_weight, rrf_k=rrf_k, top_k=_cand_n
            )
            if zero:
                return [], True
            return rerank_candidates(query, fused, cross_encoder, top_k=k)

        summary, records = evaluate_setup(
            setup="hybrid_rerank",
            split="dev",
            retriever=_retriever,
            questions=questions,
            top_k=top_k,
            repeats=repeats,
            warmup=warmup,
            extra_meta={
                "bm25_weight": bm25_weight,
                "vector_weight": round(1.0 - bm25_weight, 1),
                "rrf_k": rrf_k,
                "fusion_depth_per_retriever": fusion_depth,
                "rerank_candidates": cand_n,
                "actual_candidate_stats": cand_stats,
                "return_k": return_k,
                "embed_model": embed_model_name,
                "rerank_model": rerank_model_name,
            },
        )
        eval_by_count[cand_n] = (summary, records)
        sweep_rows.append(
            {
                "requested_candidates": cand_n,
                "actual_candidate_stats": cand_stats,
                "n": summary["n"],
                "hits_at_5": summary["hits_at_5"],
                "recall_at_5": summary["recall_at_5"],
                "mrr_at_10": summary["mrr_at_10"],
                "latency_p50_ms": summary["latency_p50_ms"],
                "latency_p95_ms": summary["latency_p95_ms"],
                "latency_mean_ms": summary["latency_mean_ms"],
                "zero_result_queries": summary["zero_result_queries"],
                "by_type": summary["by_type"],
            }
        )

    best = select_best_candidate_count(sweep_rows)
    selected_n = best["requested_candidates"]

    payload = {
        "split": "dev",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "bm25_weight": bm25_weight,
        "vector_weight": round(1.0 - bm25_weight, 1),
        "rrf_k": rrf_k,
        "fusion_depth_per_retriever": fusion_depth,
        "top_k_kept_for_mrr": top_k,
        "return_k": return_k,
        "embed_model": embed_model_name,
        "rerank_model": rerank_model_name,
        "available_fused_pool_stats": summarize_candidate_counts(available_counts, fusion_depth * 2),
        "selection_rule": "max(recall@5, MRR@10, -requested_candidates)",
        "selected_candidate_count": selected_n,
        "sweep": sweep_rows,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    sweep_path = results_dir / "rerank_dev_sweep.json"
    sweep_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    best_summary, best_records = eval_by_count[selected_n]
    summary_path, ranks_path = save_eval_outputs(
        "hybrid_rerank", "dev", best_summary, best_records, results_dir=results_dir
    )

    pool = payload["available_fused_pool_stats"]
    print(
        f"Available fused pool (fusion_depth={fusion_depth} each, 0.7/0.3 RRF): "
        f"min={pool['min']} median={pool['median']} mean={pool['mean']} max={pool['max']}"
    )
    print("Dev rerank candidate sweep:")
    for row in sweep_rows:
        st = row["actual_candidate_stats"]
        mark = " <-- SELECTED" if row["requested_candidates"] == selected_n else ""
        print(
            f"  cand={row['requested_candidates']:2d} (actual {st['min']}–{st['max']}, "
            f"mean={st['mean']:.1f}, <req={st['queries_below_requested']})  "
            f"recall@5={row['recall_at_5']:.4f} ({row['hits_at_5']}/{row['n']})  "
            f"MRR@10={row['mrr_at_10']:.4f}  p95={row['latency_p95_ms']:.2f}ms  "
            f"zero={row['zero_result_queries']}{mark}"
        )
    print(f"Saved sweep: {sweep_path}")
    print_summary(best_summary)
    print(f"Saved: {summary_path}")
    print(f"Saved: {ranks_path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-encoder reranker dev sweep")
    parser.add_argument("--sweep-dev", action="store_true", help="Compare 20, 30, 50 candidates on dev")
    args = parser.parse_args()
    if args.sweep_dev:
        run_dev_sweep()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
