"""Unit tests for cross-encoder reranking helpers and selection rules."""

from __future__ import annotations

from src.rerank import (
    rerank_candidates,
    select_best_candidate_count,
    summarize_candidate_counts,
)


class _FakeCrossEncoder:
    def __init__(self, score_map: dict[str, float]) -> None:
        self.score_map = score_map
        self.last_pair_count = 0

    def predict(self, pairs, show_progress_bar=False):
        self.last_pair_count = len(pairs)
        return [self.score_map[text] for _q, text in pairs]


def _cand(cid: str, rrf_score: float = 0.01) -> tuple[dict, float]:
    return ({"id": cid, "doc": "d.pdf", "page": 1, "text": cid}, rrf_score)


def test_rerank_candidates_orders_by_score_and_ties_by_id() -> None:
    cands = [_cand("c_low"), _cand("c_tie_b"), _cand("c_top"), _cand("c_tie_a")]
    ce = _FakeCrossEncoder({"c_low": -1.0, "c_tie_b": 2.5, "c_top": 5.0, "c_tie_a": 2.5})

    ranked, zero = rerank_candidates("query", cands, ce, top_k=10)
    assert zero is False
    assert [ch["id"] for ch, _ in ranked] == ["c_top", "c_tie_a", "c_tie_b", "c_low"]


def test_rerank_candidates_handles_fewer_than_50_and_slices_top_10() -> None:
    cands = [_cand(f"c{i:02d}") for i in range(38)]
    score_map = {f"c{i:02d}": float(i) for i in range(38)}
    ce = _FakeCrossEncoder(score_map)

    ranked, zero = rerank_candidates("query", cands[:50], ce, top_k=10)
    assert zero is False
    assert ce.last_pair_count == 38
    assert len(ranked) == 10
    assert ranked[0][0]["id"] == "c37"

    stats = summarize_candidate_counts([38, 50, 44], requested=50)
    assert stats["min"] == 38
    assert stats["max"] == 50
    assert stats["queries_below_requested"] == 2


def test_rerank_candidates_empty() -> None:
    ce = _FakeCrossEncoder({})
    ranked, zero = rerank_candidates("query", [], ce, top_k=10)
    assert zero is True
    assert ranked == []


def test_select_best_candidate_count_prefers_fewest_on_tie() -> None:
    rows = [
        {"requested_candidates": 50, "recall_at_5": 0.90, "mrr_at_10": 0.85},
        {"requested_candidates": 30, "recall_at_5": 0.90, "mrr_at_10": 0.85},
        {"requested_candidates": 20, "recall_at_5": 0.90, "mrr_at_10": 0.80},
    ]
    assert select_best_candidate_count(rows)["requested_candidates"] == 30
