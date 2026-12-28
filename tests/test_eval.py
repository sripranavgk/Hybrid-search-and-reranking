"""Unit tests for evaluation metrics, gold matching, latency stats, and zero-results."""

from __future__ import annotations

import math

import pytest

from src.config import BM25_PATH
from src.eval import compute_latency_stats, compute_metrics, evaluate_setup, find_first_hit_rank
from src.indexes import load_bm25_index, search_bm25


def _chunk(cid: str, doc: str, code: str | None, text: str, page: int = 1) -> dict:
    if code is None:
        hdr = f"Document: Scheme\n{text}"
    else:
        hdr = f"Subject: Demo | Code: {code}\n{text}"
    return {"id": cid, "doc": doc, "page": page, "text": hdr}


def test_recall_and_mrr_tiny_example() -> None:
    """Hand-made 4-question example with hits at ranks 1, 3, 8, and a zero-result miss.

    Expected:
      recall@5 = 2 / 4 = 0.5
      MRR@10   = (1/1 + 1/3 + 1/8 + 0) / 4 = 0.364583...
      zero     = 1
    """
    records = [
        {"id": "q1", "type": "meaning", "hit_at_5": True, "rr_at_10": 1.0, "zero_result": False},
        {"id": "q2", "type": "exact", "hit_at_5": True, "rr_at_10": 1.0 / 3.0, "zero_result": False},
        {"id": "q3", "type": "rare", "hit_at_5": False, "rr_at_10": 1.0 / 8.0, "zero_result": False},
        {"id": "q4", "type": "meaning", "hit_at_5": False, "rr_at_10": 0.0, "zero_result": True},
    ]
    metrics = compute_metrics(records, latencies_ms=[10.0, 20.0, 30.0, 40.0])

    assert metrics["n"] == 4
    assert metrics["hits_at_5"] == 2
    assert math.isclose(metrics["recall_at_5"], 0.5, rel_tol=1e-6)
    expected_mrr = (1.0 + 1.0 / 3.0 + 1.0 / 8.0 + 0.0) / 4.0
    assert math.isclose(metrics["mrr_at_10"], expected_mrr, rel_tol=1e-5)
    assert metrics["zero_result_queries"] == 1
    assert math.isclose(metrics["zero_result_rate"], 0.25, rel_tol=1e-6)
    assert metrics["by_type"]["meaning"]["recall_at_5"] == 0.5
    assert metrics["by_type"]["exact"]["hits_at_5"] == 1
    assert metrics["by_type"]["rare"]["hits_at_5"] == 0


def test_find_first_hit_rank_enforces_doc_code_and_text() -> None:
    golds = [{"doc": "a.pdf", "code": "CS101", "text": "exact span"}]
    results = [
        (_chunk("c1", "b.pdf", "CS101", "exact span"), 0.9),  # wrong doc
        (_chunk("c2", "a.pdf", "CS999", "exact span"), 0.8),  # wrong code
        (_chunk("c3", "a.pdf", "CS101", "different text"), 0.7),  # wrong text
        (_chunk("c4", "a.pdf", "CS101", "contains exact span here"), 0.6),  # hit!
    ]
    assert find_first_hit_rank(results, golds, max_k=10) == 4
    assert find_first_hit_rank(results[:3], golds, max_k=10) is None


def test_evaluate_setup_end_to_end_tiny_retriever() -> None:
    questions = [
        {
            "id": "q1",
            "question": "first",
            "type": "meaning",
            "split": "dev",
            "golds": [{"doc": "d1.pdf", "code": "C1", "text": "alpha"}],
        },
        {
            "id": "q2",
            "question": "second",
            "type": "exact",
            "split": "dev",
            "golds": [{"doc": "d2.pdf", "code": "C2", "text": "beta"}],
        },
        {
            "id": "q3",
            "question": "third",
            "type": "rare",
            "split": "dev",
            "golds": [{"doc": "d3.pdf", "code": "C3", "text": "gamma"}],
        },
        {
            "id": "q4",
            "question": "fourth",
            "type": "meaning",
            "split": "dev",
            "golds": [{"doc": "d4.pdf", "code": "C4", "text": "delta"}],
        },
    ]

    wrong = (_chunk("w", "x.pdf", "XX", "nope"), 0.1)
    table = {
        "first": ([(_chunk("h1", "d1.pdf", "C1", "alpha"), 1.0)], False),
        "second": ([wrong, wrong, (_chunk("h2", "d2.pdf", "C2", "beta"), 0.5)], False),
        "third": ([wrong] * 7 + [(_chunk("h3", "d3.pdf", "C3", "gamma"), 0.2)], False),
        "fourth": ([], True),
    }

    def fake_retriever(query: str, top_k: int):
        res, zero = table[query]
        return res[:top_k], zero

    summary, records = evaluate_setup(
        setup="fake",
        split="dev",
        retriever=fake_retriever,
        questions=questions,
        top_k=10,
        repeats=2,
        warmup=1,
    )
    assert summary["recall_at_5"] == 0.5
    assert math.isclose(summary["mrr_at_10"], (1.0 + 1 / 3 + 1 / 8) / 4.0, rel_tol=1e-5)
    assert summary["zero_result_queries"] == 1
    assert summary["num_timed_runs"] == 8
    assert [r["first_hit_rank"] for r in records] == [1, 3, 8, None]


def test_latency_stats() -> None:
    stats = compute_latency_stats([float(i) for i in range(1, 101)])
    assert stats["latency_p50_ms"] == pytest.approx(50.5, abs=0.01)
    assert stats["latency_p95_ms"] == pytest.approx(95.05, abs=0.01)
    assert stats["latency_mean_ms"] == pytest.approx(50.5, abs=0.01)


@pytest.mark.skipif(not BM25_PATH.exists(), reason="indexes/bm25.pkl not built")
def test_bm25_zero_result_on_oov_query() -> None:
    bundle = load_bm25_index(BM25_PATH)
    hits, is_zero = search_bm25("zzzzqwertynonexistenttokenxyz", bundle, top_k=5)
    assert is_zero is True
    assert hits == []
