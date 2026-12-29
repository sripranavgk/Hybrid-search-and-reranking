"""Unit tests for the FastAPI search endpoint and tradeoff chart generator."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from src.api import SearchState, create_app
from src.config import RESULTS_DIR
from src.plot_tradeoff import plot_tradeoff


class _FakeCollection:
    def query(self, query_embeddings, n_results, include):
        return {
            "ids": [["c1", "c2"]],
            "documents": [
                [
                    "Subject: Social Network Analysis | Code: BAD714D\nPageRank and SimRank",
                    "Subject: Operating Systems | Code: BCS303\nDeadlock prevention",
                ]
            ],
            "metadatas": [[{"doc": "714aiml.pdf", "page": 2}, {"doc": "2aimlsyll.pdf", "page": 10}]],
            "distances": [[0.15, 0.30]],
        }


class _FakeEmbedModel:
    def encode(self, texts, normalize_embeddings=True, convert_to_numpy=True):
        import numpy as np

        return np.zeros((len(texts), 4), dtype=np.float32)


class _FakeCrossEncoder:
    def predict(self, pairs, show_progress_bar=False):
        return [1.0 + idx * 0.5 for idx in range(len(pairs))]


def _make_state() -> SearchState:
    c1 = {
        "id": "c1",
        "doc": "714aiml.pdf",
        "page": 2,
        "text": "Subject: Social Network Analysis | Code: BAD714D\nPageRank and SimRank",
    }
    c2 = {
        "id": "c2",
        "doc": "2aimlsyll.pdf",
        "page": 10,
        "text": "Subject: Operating Systems | Code: BCS303\nDeadlock prevention",
    }
    return SearchState(
        bm25_bundle={"chunks": [c1, c2], "vocab": {"pagerank", "simrank"}},
        collection=_FakeCollection(),
        embed_model=_FakeEmbedModel(),
        cross_encoder=_FakeCrossEncoder(),
        bm25_weight=0.7,
        rrf_k=60,
        fusion_depth=30,
        rerank_candidates_n=50,
        doc_count=2,
    )


def test_health_endpoint() -> None:
    app = create_app(state_override=_make_state())
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["doc_count"] == 2
    assert body["bm25_weight"] == 0.7
    assert body["rerank_candidates"] == 50


@pytest.mark.parametrize("mode", ["bm25", "vector", "hybrid", "rerank"])
def test_search_all_modes(mode: str) -> None:
    state = _make_state()
    app = create_app(state_override=state)
    fake_bm25 = ([(state.bm25_bundle["chunks"][0], 9.5), (state.bm25_bundle["chunks"][1], 3.1)], False)

    with patch("src.api.search_bm25", return_value=fake_bm25), TestClient(app) as client:
        resp = client.get("/search", params={"q": "BAD714D SimRank", "mode": mode, "top_k": 2})

    assert resp.status_code == 200
    body = resp.json()
    assert body["mode"] == mode
    assert body["zero_result"] is False
    assert isinstance(body["latency_ms"], float)
    assert len(body["results"]) == 2
    first = body["results"][0]
    assert set(first.keys()) == {"rank", "id", "score", "source", "text"}
    assert set(first["source"].keys()) == {"doc", "code", "page"}


def test_search_validation_rejects_bad_inputs() -> None:
    app = create_app(state_override=_make_state())
    with TestClient(app) as client:
        assert client.get("/search", params={"q": "   ", "mode": "bm25"}).status_code == 422
        assert client.get("/search", params={"q": "test", "mode": "invalid"}).status_code == 422
        assert client.get("/search", params={"mode": "bm25"}).status_code == 422


@pytest.mark.skipif(
    not (RESULTS_DIR / "hybrid_rerank_test_summary.json").exists(),
    reason="Phase 5 test summaries not present",
)
def test_plot_tradeoff_writes_png(tmp_path: Path) -> None:
    out = tmp_path / "tradeoff.png"
    written = plot_tradeoff(results_dir=RESULTS_DIR, out_path=out)
    assert written.exists()
    assert written.stat().st_size > 10_000
