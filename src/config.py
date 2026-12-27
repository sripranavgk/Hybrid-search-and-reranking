"""Project configuration and reproducibility helpers."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np

SEED = 42

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
INDEXES_DIR = ROOT_DIR / "indexes"
RESULTS_DIR = ROOT_DIR / "results"

CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
QUESTIONS_PATH = DATA_DIR / "questions.jsonl"
CHROMA_DIR = INDEXES_DIR / "chroma"
BM25_PATH = INDEXES_DIR / "bm25.pkl"

COLLECTION_NAME = "syllabus_chunks"

EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBED_MAX_TOKENS = 512
CHUNK_TARGET_TOKENS = 380
CHUNK_OVERLAP_TOKENS = 40

RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"


def set_seed(seed: int = SEED) -> None:
    """Fix random seeds across stdlib, NumPy, and PyTorch (when installed)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
