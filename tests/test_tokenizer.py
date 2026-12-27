"""Unit tests for the BM25 tokenizer and Phase 1 chunk integrity."""

from __future__ import annotations

import json

import pytest

from src.config import CHUNKS_PATH
from src.tokenizer import tokenize


class TestTokenizer:
    def test_lowercase(self) -> None:
        assert tokenize("Neural Networks AND Backpropagation") == [
            "neural",
            "networks",
            "and",
            "backpropagation",
        ]

    def test_hyphenated_code_whole_and_parts(self) -> None:
        tokens = tokenize("Course CS-301 covers trees.")
        assert "cs-301" in tokens
        assert "cs" in tokens
        assert "301" in tokens
        assert "course" in tokens
        assert "trees" in tokens

    def test_alphanumeric_code_whole_and_parts(self) -> None:
        tokens = tokenize("21AI71")
        assert "21ai71" in tokens
        assert "21" in tokens
        assert "ai" in tokens
        assert "71" in tokens

    def test_dotted_paren_code_whole_and_parts(self) -> None:
        tokens = tokenize("See section 4.2(b) for details.")
        assert "4.2(b)" in tokens
        assert "4.2" in tokens
        assert "4" in tokens
        assert "2" in tokens
        assert "b" in tokens

    @pytest.mark.parametrize(
        ("raw", "expected_subset"),
        [
            ("BAD714D", {"bad714d", "bad", "714", "d"}),
            ("BCS755A", {"bcs755a", "bcs", "755", "a"}),
            ("BEC654A", {"bec654a", "bec", "654", "a"}),
            ("BIKS609", {"biks609", "biks", "609"}),
            ("22OB2.4", {"22ob2.4", "22ob2", "22", "ob", "2", "4"}),
            ("L:T:P:S", {"l:t:p:s", "l", "t", "p", "s"}),
            ("7.9.2", {"7.9.2", "7", "9", "2"}),
        ],
    )
    def test_real_syllabus_codes(self, raw: str, expected_subset: set[str]) -> None:
        tokens = set(tokenize(raw))
        assert expected_subset.issubset(tokens)

    def test_plain_words_not_duplicated(self) -> None:
        assert tokenize("network") == ["network"]
        assert tokenize("algorithm") == ["algorithm"]

    def test_empty_and_punctuation_only(self) -> None:
        assert tokenize("") == []
        assert tokenize("   --- ... () :  ") == []

    def test_preserves_multiplicity_across_occurrences(self) -> None:
        tokens = tokenize("CS-301 and CS-301")
        assert tokens.count("cs-301") == 2


@pytest.mark.skipif(not CHUNKS_PATH.exists(), reason="data/chunks.jsonl not built yet")
class TestChunksFile:
    def test_schema_unique_ids_and_subject_prefix(self) -> None:
        rows = []
        with open(CHUNKS_PATH, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))

        assert len(rows) > 0
        seen_ids: set[str] = set()
        for row in rows:
            assert set(row.keys()) == {"id", "doc", "page", "text"}
            assert row["id"] not in seen_ids
            seen_ids.add(row["id"])
            assert isinstance(row["page"], int) and row["page"] >= 1
            assert row["text"].strip()
            first_line = row["text"].splitlines()[0]
            assert first_line.startswith(("Subject: ", "Document: "))
