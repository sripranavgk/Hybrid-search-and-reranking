"""FastAPI service exposing GET /search?q=&mode=vector|bm25|hybrid|rerank.

Models and indexes are loaded once at application startup (lifespan) and reused
across requests. Retrieval delegates directly to src.indexes, src.hybrid, and
src.rerank so API results match offline evaluation.
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Literal

from fastapi import FastAPI, Query, Request

from src.config import (
    BM25_PATH,
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBED_MODEL_NAME,
    RERANK_MODEL_NAME,
    SEED,
    set_seed,
)
from src.hybrid import DEFAULT_CANDIDATES, DEFAULT_RRF_K, load_selected_weight, rrf_fuse
from src.indexes import (
    load_bm25_index,
    load_vector_collection,
    search_bm25,
    search_vector,
)
from src.rerank import load_selected_candidate_count, rerank_candidates
from src.validate_questions import get_chunk_code

SearchMode = Literal["vector", "bm25", "hybrid", "rerank"]


@dataclass
class SearchState:
    bm25_bundle: dict[str, Any]
    collection: Any
    embed_model: Any
    cross_encoder: Any
    bm25_weight: float
    rrf_k: int
    fusion_depth: int
    rerank_candidates_n: int
    doc_count: int


def load_search_state() -> SearchState:
    """Load BM25, Chroma, embedding model, reranker, and tuned dev parameters."""
    from sentence_transformers import CrossEncoder, SentenceTransformer

    set_seed(SEED)
    bm25_bundle = load_bm25_index(BM25_PATH)
    collection = load_vector_collection(CHROMA_DIR, COLLECTION_NAME)
    embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    cross_encoder = CrossEncoder(RERANK_MODEL_NAME)
    bm25_weight = load_selected_weight()
    rerank_n = load_selected_candidate_count()
    return SearchState(
        bm25_bundle=bm25_bundle,
        collection=collection,
        embed_model=embed_model,
        cross_encoder=cross_encoder,
        bm25_weight=bm25_weight,
        rrf_k=DEFAULT_RRF_K,
        fusion_depth=DEFAULT_CANDIDATES,
        rerank_candidates_n=rerank_n,
        doc_count=len(bm25_bundle["chunks"]),
    )


def run_search(
    state: SearchState, query: str, mode: SearchMode, top_k: int = 5
) -> tuple[list[tuple[dict[str, Any], float]], bool]:
    """Dispatch a search request using the shared retrieval functions."""
    if mode == "bm25":
        return search_bm25(query, state.bm25_bundle, top_k=top_k)

    if mode == "vector":
        hits = search_vector(query, state.collection, state.embed_model, top_k=top_k)
        return hits, len(hits) == 0

    b_hits, _ = search_bm25(query, state.bm25_bundle, top_k=state.fusion_depth)
    v_hits = search_vector(query, state.collection, state.embed_model, top_k=state.fusion_depth)

    if mode == "hybrid":
        return rrf_fuse(
            b_hits,
            v_hits,
            bm25_weight=state.bm25_weight,
            rrf_k=state.rrf_k,
            top_k=top_k,
        )

    if mode == "rerank":
        fused, zero = rrf_fuse(
            b_hits,
            v_hits,
            bm25_weight=state.bm25_weight,
            rrf_k=state.rrf_k,
            top_k=state.rerank_candidates_n,
        )
        if zero:
            return [], True
        return rerank_candidates(query, fused, state.cross_encoder, top_k=top_k)

    raise ValueError(f"Unsupported mode: {mode!r}")


def create_app(state_override: SearchState | None = None) -> FastAPI:
    """Create FastAPI app; accepts optional state_override for unit tests."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if state_override is not None:
            app.state.search = state_override
        else:
            app.state.search = load_search_state()
        yield

    app = FastAPI(
        title="Hybrid Search + Reranking Engine",
        description="Compare BM25, vector, hybrid (RRF), and hybrid + cross-encoder reranking.",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health(request: Request) -> dict[str, Any]:
        st: SearchState = request.app.state.search
        return {
            "status": "ok",
            "doc_count": st.doc_count,
            "bm25_weight": st.bm25_weight,
            "vector_weight": round(1.0 - st.bm25_weight, 1),
            "rrf_k": st.rrf_k,
            "fusion_depth": st.fusion_depth,
            "rerank_candidates": st.rerank_candidates_n,
            "embed_model": EMBED_MODEL_NAME,
            "rerank_model": RERANK_MODEL_NAME,
        }

    @app.get("/search")
    def search(
        request: Request,
        q: str = Query(..., min_length=1, description="Search query string"),
        mode: SearchMode = Query("rerank", description="Retrieval mode"),
        top_k: int = Query(5, ge=1, le=20, description="Number of results to return"),
    ) -> dict[str, Any]:
        st: SearchState = request.app.state.search
        cleaned_q = q.strip()
        if not cleaned_q:
            from fastapi import HTTPException

            raise HTTPException(status_code=422, detail="Query parameter 'q' must not be blank.")

        t0 = time.perf_counter()
        hits, zero_flag = run_search(st, cleaned_q, mode=mode, top_k=top_k)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        formatted = []
        for rank, (chunk, score) in enumerate(hits[:top_k], start=1):
            formatted.append(
                {
                    "rank": rank,
                    "id": chunk["id"],
                    "score": round(float(score), 6),
                    "source": {
                        "doc": chunk["doc"],
                        "code": get_chunk_code(chunk),
                        "page": int(chunk["page"]),
                    },
                    "text": chunk["text"],
                }
            )

        return {
            "query": cleaned_q,
            "mode": mode,
            "latency_ms": latency_ms,
            "zero_result": bool(zero_flag),
            "results": formatted,
        }

    return app


app = create_app()
