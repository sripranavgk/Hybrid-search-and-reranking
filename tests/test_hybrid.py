"""Unit tests for weighted Reciprocal Rank Fusion and dev grid selection."""

from __future__ import annotations

import math

import pytest

from src.hybrid import rrf_fuse, select_best_weight


def _c(cid: str) -> dict:
    return {"id": cid, "doc": "d.pdf", "page": 1, "text": f"Subject: X | Code: C1\n{cid}"}


def test_rrf_fuse_exact_math_and_dedup() -> None:
    bm25 = [(_c("a"), 10.0), (_c("b"), 8.0)]
    vec = [(_c("b"), 0.9), (_c("c"), 0.8)]

    fused, zero = rrf_fuse(bm25, vec, bm25_weight=0.4, rrf_k=60, top_k=10)
    assert zero is False
    scores = {ch["id"]: sc for ch, sc in fused}

    assert math.isclose(scores["a"], 0.4 / 61.0, rel_tol=1e-9)
    assert math.isclose(scores["b"], 0.4 / 62.0 + 0.6 / 61.0, rel_tol=1e-9)
    assert math.isclose(scores["c"], 0.6 / 62.0, rel_tol=1e-9)
    assert [ch["id"] for ch, _ in fused] == ["b", "c", "a"]


def test_rrf_fuse_endpoints() -> None:
    bm25 = [(_c("a"), 10.0)]
    vec = [(_c("b"), 0.9)]

    only_vec, _ = rrf_fuse(bm25, vec, bm25_weight=0.0, rrf_k=60, top_k=10)
    assert [ch["id"] for ch, _ in only_vec] == ["b"]

    only_bm25, _ = rrf_fuse(bm25, vec, bm25_weight=1.0, rrf_k=60, top_k=10)
    assert [ch["id"] for ch, _ in only_bm25] == ["a"]


def test_rrf_fuse_empty_and_invalid_weight() -> None:
    fused, zero = rrf_fuse([], [], bm25_weight=0.5, rrf_k=60, top_k=10)
    assert zero is True
    assert fused == []

    with pytest.raises(ValueError):
        rrf_fuse([], [], bm25_weight=1.5)


def test_select_best_weight_priority_and_tiebreak() -> None:
    rows = [
        {"bm25_weight": 0.2, "recall_at_5": 0.85, "mrr_at_10": 0.90},
        {"bm25_weight": 0.3, "recall_at_5": 0.90, "mrr_at_10": 0.70},
        {"bm25_weight": 0.4, "recall_at_5": 0.90, "mrr_at_10": 0.80},
        {"bm25_weight": 0.7, "recall_at_5": 0.90, "mrr_at_10": 0.80},
    ]
    chosen, tied = select_best_weight(rows)
    assert tied == [0.4, 0.7]
    # 0.4 is closer to 0.5 than 0.7 (0.1 vs 0.2)
    assert chosen["bm25_weight"] == 0.4
