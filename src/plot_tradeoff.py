"""Plot recall@5 against p95 latency (log scale) from results/*_test_summary.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import RESULTS_DIR

SETUPS = [
    ("bm25", "BM25", "#2563eb", (0, 28)),
    ("vector", "Vector (bge-small)", "#059669", (12, -16)),
    ("hybrid", "Hybrid RRF (0.7/0.3)", "#d97706", (12, -26)),
    ("hybrid_rerank", "Hybrid + Rerank (cand=50)", "#dc2626", (-14, -18)),
]


def plot_tradeoff(
    results_dir: Path = RESULTS_DIR, out_path: Path | None = None
) -> Path:
    """Read held-out test summaries and save recall@5 vs log-p95 chart."""
    target = out_path or (results_dir / "tradeoff.png")
    points = []
    for key, label, color, offset in SETUPS:
        summary_path = results_dir / f"{key}_test_summary.json"
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        points.append(
            {
                "key": key,
                "label": label,
                "color": color,
                "offset": offset,
                "recall_at_5": data["recall_at_5"],
                "mrr_at_10": data["mrr_at_10"],
                "p95_ms": data["latency_p95_ms"],
                "hits_at_5": data["hits_at_5"],
                "n": data["n"],
            }
        )

    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=160)

    # Connect methods in order of complexity with a subtle dashed line.
    xs = [p["p95_ms"] for p in points]
    ys = [p["recall_at_5"] for p in points]
    ax.plot(xs, ys, linestyle="--", linewidth=1.2, color="#9ca3af", zorder=1)

    for p in points:
        ax.scatter(
            p["p95_ms"],
            p["recall_at_5"],
            s=120,
            color=p["color"],
            edgecolors="white",
            linewidths=1.5,
            zorder=3,
        )
        ha = "right" if p["key"] == "hybrid_rerank" else "left"
        ax.annotate(
            f"{p['label']}\nR@5={p['recall_at_5']:.2f} ({p['hits_at_5']}/{p['n']}) | p95={p['p95_ms']:.1f} ms",
            xy=(p["p95_ms"], p["recall_at_5"]),
            xytext=p["offset"],
            textcoords="offset points",
            fontsize=8.5,
            ha=ha,
            va="center",
            bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": p["color"], "alpha": 0.94},
            arrowprops={"arrowstyle": "-", "color": p["color"], "lw": 0.9},
        )

    ax.set_xscale("log")
    ax.set_xlim(5, 6000)
    ax.set_ylim(0.62, 0.96)
    ax.set_xlabel("p95 Latency (ms, log scale) — 1 query at a time, CPU, warmed up", fontsize=10)
    ax.set_ylabel("Recall@5", fontsize=10)
    ax.set_title("Recall@5 vs p95 Latency (Held-Out test Split, n = 30)", fontsize=12, fontweight="bold")
    ax.grid(True, which="major", linestyle="-", alpha=0.35)
    ax.grid(True, which="minor", linestyle=":", alpha=0.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=160)
    plt.close(fig)
    return target


def main() -> None:
    out = plot_tradeoff()
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
