"""Generate results/comparison.md directly from saved JSON files in results/."""

from __future__ import annotations

import json
from pathlib import Path

from src.config import RESULTS_DIR

SETUPS = ("bm25", "vector", "hybrid", "hybrid_rerank")


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def build_comparison_markdown(results_dir: Path = RESULTS_DIR) -> str:
    test_summaries = {s: _load(results_dir / f"{s}_test_summary.json") for s in SETUPS}
    dev_grid = _load(results_dir / "hybrid_dev_grid.json")
    rerank_sweep = _load(results_dir / "rerank_dev_sweep.json")

    lines: list[str] = [
        "# Retrieval Comparison (Held-Out `test` Split)",
        "",
        "Every number below is read directly from the summary JSON files in `results/`.",
        "Evaluation rules: a hit requires matching `doc`, subject `code` (`null` for scheme docs),",
        "and exact gold `text` span. Latencies are warmed up (3 untimed queries), one query at a",
        "time, 3 repeats per query, including query embedding (and reranking where applicable).",
        "",
        "## Overall Results (`split=\"test\"`, n = 30)",
        "",
        "| Setup | Recall@5 | MRR@10 | p95 Latency (ms) | p50 Latency (ms) | Zero-Result Queries | Source File |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]

    for s in SETUPS:
        m = test_summaries[s]
        lines.append(
            f"| `{s}` | {m['recall_at_5']:.4f} ({m['hits_at_5']}/{m['n']}) "
            f"| {m['mrr_at_10']:.4f} "
            f"| {m['latency_p95_ms']:.2f} "
            f"| {m['latency_p50_ms']:.2f} "
            f"| {m['zero_result_queries']} "
            f"| `results/{s}_test_summary.json` |"
        )

    lines.extend(
        [
            "",
            "## Breakdown by Question Type (`split=\"test\"`)",
            "",
            "| Type | `n` | `bm25` R@5 | `bm25` MRR@10 | `vector` R@5 | `vector` MRR@10 | `hybrid` R@5 | `hybrid` MRR@10 | `hybrid_rerank` R@5 | `hybrid_rerank` MRR@10 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for qtype in ("meaning", "exact", "rare"):
        n = test_summaries["bm25"]["by_type"][qtype]["n"]
        cells = [f"`{qtype}`", str(n)]
        for s in SETUPS:
            bt = test_summaries[s]["by_type"][qtype]
            cells.append(f"{bt['recall_at_5']:.4f} ({bt['hits_at_5']}/{bt['n']})")
            cells.append(f"{bt['mrr_at_10']:.4f}")
        lines.append("| " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "## Tuning Summary (`split=\"dev\"` Only, n = 20)",
            "",
            f"- **Hybrid RRF** (`results/hybrid_dev_grid.json`): top `{dev_grid['candidates_per_retriever']}` "
            f"from each retriever, `rrf_k={dev_grid['rrf_k']}`. Selected `w_bm25={dev_grid['selected_bm25_weight']}`, "
            f"`w_vec={dev_grid['selected_vector_weight']}` (tied best weights: `{dev_grid['tied_best_weights']}`).",
            f"- **Reranker** (`results/rerank_dev_sweep.json`): `{rerank_sweep['rerank_model']}` over fixed "
            f"`0.7 / 0.3` RRF (fusion depth `{rerank_sweep['fusion_depth_per_retriever']}` each, unchanged). "
            f"Selected **`{rerank_sweep['selected_candidate_count']}`** candidates.",
            "",
            "| Requested Candidates | Actual Pool (min–max, mean, `<req`) | Dev Recall@5 | Dev MRR@10 | Dev p95 (ms) | Zero-Result |",
            "|---:|---|---:|---:|---:|---:|",
        ]
    )

    for row in rerank_sweep["sweep"]:
        st = row["actual_candidate_stats"]
        mark = " **(selected)**" if row["requested_candidates"] == rerank_sweep["selected_candidate_count"] else ""
        lines.append(
            f"| {row['requested_candidates']}{mark} "
            f"| {st['min']}–{st['max']}, mean {st['mean']:.2f}, `<req`: {st['queries_below_requested']} "
            f"| {row['recall_at_5']:.4f} ({row['hits_at_5']}/{row['n']}) "
            f"| {row['mrr_at_10']:.4f} "
            f"| {row['latency_p95_ms']:.2f} "
            f"| {row['zero_result_queries']} |"
        )

    rerank_test_st = test_summaries["hybrid_rerank"].get("actual_candidate_stats")
    if rerank_test_st:
        lines.extend(
            [
                "",
                f"- On `test`, requesting `{rerank_test_st['requested']}` rerank candidates produced "
                f"actual pool sizes `{rerank_test_st['min']}–{rerank_test_st['max']}` "
                f"(mean `{rerank_test_st['mean']:.2f}`, `{rerank_test_st['queries_below_requested']}` queries below `{rerank_test_st['requested']}`).",
            ]
        )

    # Honest winner summary computed directly from test metrics.
    best_r5 = max(test_summaries[s]["recall_at_5"] for s in SETUPS)
    r5_winners = [s for s in SETUPS if test_summaries[s]["recall_at_5"] == best_r5]
    best_mrr_setup = max(SETUPS, key=lambda s: test_summaries[s]["mrr_at_10"])
    fastest_setup = min(SETUPS, key=lambda s: test_summaries[s]["latency_p95_ms"])

    lines.extend(
        [
            "",
            "## Honest Summary",
            "",
            f"- **Best `recall@5` on `test`:** {', '.join(f'`{s}`' for s in r5_winners)} (`{best_r5:.4f}`).",
            f"- **Best `MRR@10` on `test`:** `{best_mrr_setup}` (`{test_summaries[best_mrr_setup]['mrr_at_10']:.4f}`).",
            f"- **Fastest `p95` latency on `test`:** `{fastest_setup}` (`{test_summaries[fastest_setup]['latency_p95_ms']:.2f} ms`).",
            "- On a 30-question test split, **1 question equals ~3.3 percentage points of recall@5**.",
            "",
            "## Source Files",
            "",
            "- `results/bm25_test_summary.json`",
            "- `results/vector_test_summary.json`",
            "- `results/hybrid_test_summary.json`",
            "- `results/hybrid_rerank_test_summary.json`",
            "- `results/hybrid_dev_grid.json`",
            "- `results/rerank_dev_sweep.json`",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    out_path = RESULTS_DIR / "comparison.md"
    content = build_comparison_markdown(RESULTS_DIR)
    out_path.write_text(content, encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
