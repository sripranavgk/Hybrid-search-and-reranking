"""Validate data/questions.jsonl against raw data/chunks.jsonl and emit questions_review.md.

Never touches the BM25 or Chroma indexes. Duplicate detection compares chunks
only within the same subject code (null for scheme documents).
"""

from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path
from typing import Any

from src.config import CHUNKS_PATH, QUESTIONS_PATH, ROOT_DIR

REVIEW_PATH = ROOT_DIR / "questions_review.md"

_SUBJECT_HEADER_RE = re.compile(r"^Subject:\s*.*?\s*\|\s*Code:\s*(.+?)\s*$")
_WS_RE = re.compile(r"\s+")

EXPECTED_TOTAL = 50
EXPECTED_SPLITS = {
    ("meaning", "dev"): 10,
    ("meaning", "test"): 15,
    ("exact", "dev"): 6,
    ("exact", "test"): 9,
    ("rare", "dev"): 4,
    ("rare", "test"): 6,
}


def get_chunk_code(chunk: dict[str, Any]) -> str | None:
    """Extract subject code from a chunk's header line, or None for scheme docs."""
    text = chunk.get("text", "")
    if not text:
        return None
    first_line = text.splitlines()[0]
    match = _SUBJECT_HEADER_RE.match(first_line)
    return match.group(1).strip() if match else None


def normalize_ws(text: str) -> str:
    """Collapse whitespace and lowercase for duplicate-span comparison."""
    return _WS_RE.sub(" ", text).strip().lower()


def chunk_matches_gold(chunk: dict[str, Any], gold: dict[str, Any]) -> bool:
    """Return True iff chunk matches gold's doc, subject code, and exact text span."""
    return (
        chunk["doc"] == gold["doc"]
        and get_chunk_code(chunk) == gold["code"]
        and gold["text"] in chunk["text"]
    )


def chunk_matches_any_gold(chunk: dict[str, Any], golds: list[dict[str, Any]]) -> bool:
    return any(chunk_matches_gold(chunk, g) for g in golds)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def find_same_code_matches(
    chunks: list[dict[str, Any]], code: str | None, span: str
) -> list[dict[str, Any]]:
    """Find all chunks sharing the same subject code containing normalized span."""
    norm_span = normalize_ws(span)
    matches: list[dict[str, Any]] = []
    for ch in chunks:
        if get_chunk_code(ch) != code:
            continue
        if norm_span in normalize_ws(ch["text"]):
            matches.append(ch)
    return matches


def validate_questions(
    questions_path: Path = QUESTIONS_PATH, chunks_path: Path = CHUNKS_PATH
) -> dict[str, Any]:
    """Validate schema, counts, exact chunk matches, and same-code duplicates."""
    chunks = load_jsonl(chunks_path)
    questions = load_jsonl(questions_path)

    errors: list[str] = []
    warnings: list[str] = []
    seen_ids: set[str] = set()
    type_split_counts: collections.Counter[tuple[str, str]] = collections.Counter()
    docs_covered: set[str] = set()
    multi_doc_count = 0
    detailed: list[dict[str, Any]] = []

    if len(questions) != EXPECTED_TOTAL:
        errors.append(f"Expected {EXPECTED_TOTAL} questions, got {len(questions)}")

    for idx, q in enumerate(questions, start=1):
        expected_keys = {"id", "question", "golds", "type", "split"}
        if set(q.keys()) != expected_keys:
            errors.append(f"Question #{idx} has invalid keys: {sorted(q.keys())}")
            continue

        qid = q["id"]
        if not isinstance(qid, str) or not qid.strip():
            errors.append(f"Question #{idx} has invalid id: {qid!r}")
            continue
        if qid in seen_ids:
            errors.append(f"Duplicate question id: {qid}")
        seen_ids.add(qid)

        qtext = q["question"]
        if not isinstance(qtext, str) or not qtext.strip():
            errors.append(f"{qid}: empty question text")

        qtype = q["type"]
        qsplit = q["split"]
        type_split_counts[(qtype, qsplit)] += 1

        golds = q["golds"]
        if not isinstance(golds, list) or not golds:
            errors.append(f"{qid}: golds must be a non-empty list")
            continue

        gold_details: list[dict[str, Any]] = []
        gold_docs: set[str] = set()
        seen_gold_keys: set[tuple[str, str | None, str]] = set()
        code_spans: list[tuple[str | None, str]] = []

        for g_idx, g in enumerate(golds):
            if set(g.keys()) != {"doc", "code", "text"}:
                errors.append(f"{qid} gold[{g_idx}]: invalid keys {sorted(g.keys())}")
                continue
            doc, code, text = g["doc"], g["code"], g["text"]
            if not isinstance(doc, str) or not doc.strip():
                errors.append(f"{qid} gold[{g_idx}]: invalid doc {doc!r}")
                continue
            if code is not None and (not isinstance(code, str) or not code.strip()):
                errors.append(f"{qid} gold[{g_idx}]: invalid code {code!r}")
                continue
            if not isinstance(text, str) or not text.strip():
                errors.append(f"{qid} gold[{g_idx}]: invalid text {text!r}")
                continue

            gkey = (doc, code, text)
            if gkey in seen_gold_keys:
                errors.append(f"{qid}: duplicate gold entry {gkey}")
            seen_gold_keys.add(gkey)

            matched_chunks = [ch for ch in chunks if chunk_matches_gold(ch, g)]
            if not matched_chunks:
                errors.append(
                    f"{qid} gold[{g_idx}]: no exact chunk match for doc={doc!r}, "
                    f"code={code!r}, text={text!r}"
                )
            else:
                docs_covered.add(doc)
                gold_docs.add(doc)
                code_spans.append((code, text))

            gold_details.append(
                {
                    "doc": doc,
                    "code": code,
                    "text": text,
                    "pages": sorted({ch["page"] for ch in matched_chunks}),
                    "chunk_ids": [ch["id"] for ch in matched_chunks],
                }
            )

        if len(gold_docs) > 1:
            multi_doc_count += 1

        # Same-code duplicate check only (ignore other subjects completely).
        checked_norms: set[tuple[str | None, str]] = set()
        for code, span in code_spans:
            if code is None:
                continue
            key = (code, normalize_ws(span))
            if key in checked_norms:
                continue
            checked_norms.add(key)
            all_same_code_hits = find_same_code_matches(chunks, code, span)
            hit_docs = {ch["doc"] for ch in all_same_code_hits}
            listed_docs = {g["doc"] for g in golds if g["code"] == code}
            missing_docs = sorted(hit_docs - listed_docs)
            if missing_docs:
                warnings.append(
                    f"{qid}: same-code ({code}) match for {span!r} also found in "
                    f"{missing_docs} but missing from golds"
                )

        detailed.append(
            {
                "id": qid,
                "type": qtype,
                "split": qsplit,
                "question": qtext,
                "golds": gold_details,
            }
        )

    for key, expected in EXPECTED_SPLITS.items():
        actual = type_split_counts.get(key, 0)
        if actual != expected:
            errors.append(f"Split count mismatch for {key}: expected {expected}, got {actual}")

    extra_keys = set(type_split_counts.keys()) - set(EXPECTED_SPLITS.keys())
    if extra_keys:
        errors.append(f"Unexpected (type, split) pairs: {sorted(extra_keys)}")

    all_docs = {ch["doc"] for ch in chunks}
    uncovered_docs = sorted(all_docs - docs_covered)

    return {
        "total_questions": len(questions),
        "type_split_counts": {f"{t}/{s}": c for (t, s), c in sorted(type_split_counts.items())},
        "docs_covered_count": len(docs_covered),
        "total_docs_in_corpus": len(all_docs),
        "uncovered_docs": uncovered_docs,
        "multi_doc_questions": multi_doc_count,
        "errors": errors,
        "warnings": warnings,
        "detailed": detailed,
    }


def write_review_markdown(report: dict[str, Any], out_path: Path = REVIEW_PATH) -> None:
    """Write human-readable questions_review.md from validation report."""
    lines: list[str] = [
        "# Phase 2 Questions Review",
        "",
        "Review all 50 questions before running Phase 3 baselines.",
        "A retrieved chunk counts as a **hit** if it matches any entry in `golds`: "
        "same `doc`, same subject `code` (`null` for scheme documents), and contains the exact `text` span.",
        "",
        "## Summary",
        "",
        f"- **Total questions:** {report['total_questions']}",
        f"- **PDFs covered:** {report['docs_covered_count']} / {report['total_docs_in_corpus']}",
        f"- **Questions with multi-file `golds`:** {report['multi_doc_questions']}",
        f"- **Validation errors:** {len(report['errors'])}",
        f"- **Same-code duplicate warnings:** {len(report['warnings'])}",
        "",
        "| Type | `dev` | `test` | Total |",
        "|---|---:|---:|---:|",
    ]
    ts = report["type_split_counts"]
    for qtype in ("meaning", "exact", "rare"):
        d = ts.get(f"{qtype}/dev", 0)
        t = ts.get(f"{qtype}/test", 0)
        lines.append(f"| `{qtype}` | {d} | {t} | {d + t} |")
    lines.append(
        f"| **Total** | **{ts.get('meaning/dev',0)+ts.get('exact/dev',0)+ts.get('rare/dev',0)}** "
        f"| **{ts.get('meaning/test',0)+ts.get('exact/test',0)+ts.get('rare/test',0)}** "
        f"| **{report['total_questions']}** |"
    )

    if report["uncovered_docs"]:
        lines.extend(["", f"- **Uncovered PDFs:** {', '.join(report['uncovered_docs'])}"])

    if report["warnings"]:
        lines.extend(["", "## Same-Code Duplicate Warnings", ""])
        for w in report["warnings"]:
            lines.append(f"- {w}")

    lines.extend(["", "## All 50 Questions", ""])
    for item in report["detailed"]:
        lines.append(
            f"### {item['id']} — `{item['type']}` / `{item['split']}`"
        )
        lines.append("")
        lines.append(f"**Question:** {item['question']}")
        lines.append("")
        lines.append("| File | Code | Page(s) | Chunk ID(s) | Gold Text |")
        lines.append("|---|---|---|---|---|")
        for g in item["golds"]:
            code_str = f"`{g['code']}`" if g["code"] is not None else "`null`"
            pages_str = ", ".join(str(p) for p in g["pages"])
            chunks_str = ", ".join(f"`{cid}`" for cid in g["chunk_ids"])
            text_escaped = g["text"].replace("|", "\\|").replace("\n", " ")
            lines.append(
                f"| `{g['doc']}` | {code_str} | {pages_str} | {chunks_str} | {text_escaped} |"
            )
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate data/questions.jsonl and generate questions_review.md")
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    parser.add_argument("--chunks", type=Path, default=CHUNKS_PATH)
    parser.add_argument("--review-out", type=Path, default=REVIEW_PATH)
    parser.add_argument("--no-review", action="store_true")
    args = parser.parse_args()

    report = validate_questions(args.questions, args.chunks)
    if not args.no_review:
        write_review_markdown(report, args.review_out)

    print(f"Total questions: {report['total_questions']}")
    print(f"Type/split counts: {report['type_split_counts']}")
    print(f"PDFs covered: {report['docs_covered_count']} / {report['total_docs_in_corpus']}")
    if report["uncovered_docs"]:
        print(f"Uncovered PDFs: {report['uncovered_docs']}")
    print(f"Multi-doc golds questions: {report['multi_doc_questions']}")
    print(f"Errors: {len(report['errors'])}")
    for e in report["errors"]:
        print(f"  ERROR: {e}")
    print(f"Same-code duplicate warnings: {len(report['warnings'])}")
    for w in report["warnings"]:
        print(f"  WARN: {w}")
    if not args.no_review:
        print(f"Wrote review file: {args.review_out}")

    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
