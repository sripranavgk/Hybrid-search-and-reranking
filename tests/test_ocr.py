"""Unit tests for OCR post-processing fixes."""

from __future__ import annotations

from src.ocr import clean_ocr_text


def test_clean_ocr_text_fixes_known_confusions() -> None:
    raw = (
        "Theo\n"
        "l. Lecture method\n"
        "Module-I\n"
        "Stimulus Block (Test Bench) with exam le.\n"
        "RBT Level: LI, L2, L3\n"
        "(Textl: 5.1, 5.2 )\n"
        "Examples-4-to-l Multiplexer\n"
        "Examples (Text 1: 8.1, 8.2, 8.201, 8.2.2, 8.3, 803.1, 8.3.2)\n"
    )
    cleaned = clean_ocr_text(raw)
    assert "Theory" in cleaned
    assert "1. Lecture method" in cleaned
    assert "Module-1" in cleaned
    assert "with example." in cleaned
    assert "RBT Level: L1, L2, L3" in cleaned
    assert "(Text1: 5.1, 5.2 )" in cleaned
    assert "4-to-1 Multiplexer" in cleaned
    assert "8.2.1" in cleaned
    assert "8.3.1" in cleaned
    for bad in ("Module-I", "RBT Level: LI", "Textl", "4-to-l", "8.201", "803.1", "exam le"):
        assert bad not in cleaned
    assert "\nTheo" not in cleaned
    assert "\nl. " not in cleaned


def test_clean_ocr_text_preserves_normal_text() -> None:
    normal = "Theory exams use Section 1.2 and 8.00 marks with a real example."
    assert clean_ocr_text(normal) == normal
