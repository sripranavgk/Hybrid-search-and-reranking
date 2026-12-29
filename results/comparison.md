# Retrieval Comparison (Held-Out `test` Split)

Every number below is read directly from the summary JSON files in `results/`.
Evaluation rules: a hit requires matching `doc`, subject `code` (`null` for scheme docs),
and exact gold `text` span. Latencies are warmed up (3 untimed queries), one query at a
time, 3 repeats per query, including query embedding (and reranking where applicable).

## Overall Results (`split="test"`, n = 30)

| Setup | Recall@5 | MRR@10 | p95 Latency (ms) | p50 Latency (ms) | Zero-Result Queries | Source File |
|---|---:|---:|---:|---:|---:|---|
| `bm25` | 0.8000 (24/30) | 0.7062 | 8.47 | 5.88 | 0 | `results/bm25_test_summary.json` |
| `vector` | 0.7000 (21/30) | 0.6470 | 34.13 | 30.41 | 0 | `results/vector_test_summary.json` |
| `hybrid` | 0.8000 (24/30) | 0.6625 | 51.21 | 41.67 | 0 | `results/hybrid_test_summary.json` |
| `hybrid_rerank` | 0.9000 (27/30) | 0.7383 | 2708.53 | 2397.31 | 0 | `results/hybrid_rerank_test_summary.json` |

## Breakdown by Question Type (`split="test"`)

| Type | `n` | `bm25` R@5 | `bm25` MRR@10 | `vector` R@5 | `vector` MRR@10 | `hybrid` R@5 | `hybrid` MRR@10 | `hybrid_rerank` R@5 | `hybrid_rerank` MRR@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `meaning` | 15 | 0.7333 (11/15) | 0.5901 | 0.6667 (10/15) | 0.5817 | 0.7333 (11/15) | 0.5694 | 0.9333 (14/15) | 0.6350 |
| `exact` | 9 | 0.7778 (7/9) | 0.7037 | 0.5556 (5/9) | 0.6038 | 0.7778 (7/9) | 0.5926 | 0.7778 (7/9) | 0.7361 |
| `rare` | 6 | 1.0000 (6/6) | 1.0000 | 1.0000 (6/6) | 0.8750 | 1.0000 (6/6) | 1.0000 | 1.0000 (6/6) | 1.0000 |

## Tuning Summary (`split="dev"` Only, n = 20)

- **Hybrid RRF** (`results/hybrid_dev_grid.json`): top `30` from each retriever, `rrf_k=60`. Selected `w_bm25=0.7`, `w_vec=0.3` (tied best weights: `[0.7, 0.8]`).
- **Reranker** (`results/rerank_dev_sweep.json`): `cross-encoder/ms-marco-MiniLM-L6-v2` over fixed `0.7 / 0.3` RRF (fusion depth `30` each, unchanged). Selected **`50`** candidates.

| Requested Candidates | Actual Pool (min–max, mean, `<req`) | Dev Recall@5 | Dev MRR@10 | Dev p95 (ms) | Zero-Result |
|---:|---|---:|---:|---:|---:|
| 20 | 20–20, mean 20.00, `<req`: 0 | 0.9000 (18/20) | 0.7667 | 1222.95 | 0 |
| 30 | 30–30, mean 30.00, `<req`: 0 | 0.9000 (18/20) | 0.7667 | 2276.33 | 0 |
| 50 **(selected)** | 39–50, mean 48.20, `<req`: 11 | 0.9500 (19/20) | 0.7905 | 2669.37 | 0 |

- On `test`, requesting `50` rerank candidates produced actual pool sizes `38–50` (mean `47.23`, `19` queries below `50`).

## Honest Summary

- **Best `recall@5` on `test`:** `hybrid_rerank` (`0.9000`).
- **Best `MRR@10` on `test`:** `hybrid_rerank` (`0.7383`).
- **Fastest `p95` latency on `test`:** `bm25` (`8.47 ms`).
- On a 30-question test split, **1 question equals ~3.3 percentage points of recall@5**.

## Source Files

- `results/bm25_test_summary.json`
- `results/vector_test_summary.json`
- `results/hybrid_test_summary.json`
- `results/hybrid_rerank_test_summary.json`
- `results/hybrid_dev_grid.json`
- `results/rerank_dev_sweep.json`
