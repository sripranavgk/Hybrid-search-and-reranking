"""Tests validating data/questions.jsonl schema, counts, and raw-text gold matches."""

from __future__ import annotations

import pytest

from src.config import CHUNKS_PATH, QUESTIONS_PATH
from src.validate_questions import chunk_matches_gold, get_chunk_code, validate_questions


def test_chunk_code_and_gold_matching_rules() -> None:
    syllabus_chunk = {
        "id": "x_p01_c00",
        "doc": "DSDV_Syllabus.pdf",
        "page": 1,
        "text": "Subject: Digital System Design using Verilog | Code: BEC654A\nExamples-4-to-1 Multiplexer",
    }
    scheme_chunk = {
        "id": "s_p01_c00",
        "doc": "aimlsch.pdf",
        "page": 1,
        "text": "Document: B.E. AI & ML Scheme\nVII SEMESTER",
    }

    assert get_chunk_code(syllabus_chunk) == "BEC654A"
    assert get_chunk_code(scheme_chunk) is None

    assert chunk_matches_gold(
        syllabus_chunk, {"doc": "DSDV_Syllabus.pdf", "code": "BEC654A", "text": "4-to-1 Multiplexer"}
    )
    assert not chunk_matches_gold(
        syllabus_chunk, {"doc": "DSDV_Syllabus.pdf", "code": "BAD703", "text": "4-to-1 Multiplexer"}
    )
    assert not chunk_matches_gold(
        syllabus_chunk, {"doc": "6etscyll.pdf", "code": "BEC654A", "text": "4-to-1 Multiplexer"}
    )
    assert chunk_matches_gold(
        scheme_chunk, {"doc": "aimlsch.pdf", "code": None, "text": "VII SEMESTER"}
    )
    assert not chunk_matches_gold(
        scheme_chunk, {"doc": "aimlsch.pdf", "code": "BAD703", "text": "VII SEMESTER"}
    )


@pytest.mark.skipif(
    not QUESTIONS_PATH.exists() or not CHUNKS_PATH.exists(),
    reason="data/questions.jsonl or data/chunks.jsonl not present",
)
def test_questions_jsonl_valid_and_no_missing_same_code_duplicates() -> None:
    report = validate_questions(QUESTIONS_PATH, CHUNKS_PATH)
    assert report["errors"] == [], f"Validation errors: {report['errors']}"
    assert report["warnings"] == [], f"Missing same-code duplicates: {report['warnings']}"
    assert report["total_questions"] == 50
    assert report["docs_covered_count"] == report["total_docs_in_corpus"]
