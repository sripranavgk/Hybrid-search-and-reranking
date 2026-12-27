"""Build data/chunks.jsonl from all PDFs in data/.

Extracts native text via PyMuPDF and falls back to local Windows OCR only for
pages with no embedded text (e.g. vector-outlined PDFs like DSDV_Syllabus.pdf).
Prefixes every syllabus chunk with its subject name and subject code so module
chunks remain findable by code, and keeps every chunk within the embedding
model's token limit.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pymupdf
from transformers import AutoTokenizer

from src.config import (
    CHUNK_OVERLAP_TOKENS,
    CHUNK_TARGET_TOKENS,
    CHUNKS_PATH,
    DATA_DIR,
    EMBED_MAX_TOKENS,
    EMBED_MODEL_NAME,
    set_seed,
)
from src.ocr import ocr_pdf_pages

# Scheme PDFs are multi-course tables rather than single-subject syllabi.
SCHEME_TITLES: dict[str, str] = {
    "38aimlsch.pdf": "B.E. AI & ML Scheme of Teaching and Examinations (2022)",
    "7ecesch.pdf": "B.E. Electronics and Communication Engineering Scheme (2022)",
    "aimlsch.pdf": "B.E. AI & ML Scheme of Teaching and Examinations (VII-VIII Sem)",
}

_COURSE_CODE_LABEL_RE = re.compile(r"\b(?:course|subject)\s*code\b", re.I)
_CODE_VALUE_RE = re.compile(r"^[A-Z0-9][A-Z0-9\-/]{3,16}$")
_CODE_PREFIX_RE = re.compile(r"^[A-Z]{2,5}\d{2,4}[A-Z0-9]*\s*[–\-:]\s*")

_NOISE_LINE_RE = re.compile(
    r"^(?:"
    r"annexure[\-\s]*[ivx\d]*|"
    r"template\s+for\s+practical\s+course.*|"
    r"aec/sec\s+practical\s+template.*|"
    r"common\s+to\s+all\s+m\.?\s*tech.*|"
    r"semester[\s\-–—:]*[ivx\d]*(?:st|nd|rd|th)?|"
    r"[ivx]+\s*semester|"
    r"\d{2}\.\d{2}\.\d{4}|"
    r"\d{1,2}(?:st|nd|rd|th)?|"
    r"[ivx]{1,4}|"
    r"cie\s*marks|see\s*marks|total\s*marks|exam\s*hours|credits|"
    r"b\.?\s*e\.?\b.*|"
    r"visvesvaraya\s+technological\s+university.*|"
    r"nep,?\s*outcome\s+based\s+education.*|"
    r"outcome\s+based\s+education.*|"
    r"engineering\s*\[as\s+per\s+choice.*|"
    r"\(effective\s+from.*|"
    r"\(theory\)|\(practical\)|\(integrated\)|\(common\s+to\s+all.*|"
    r"\(cbcs\)\s*scheme\]?|"
    r"20\d{2}\s+scheme\s*&?\s*syllabus.*|"
    r"course\s*type|"
    r"[:\-–—.]+"
    r")$",
    re.I,
)


def _is_valid_code(token: str) -> bool:
    t = token.strip().strip(":;,.()[]")
    if not _CODE_VALUE_RE.match(t):
        return False
    return any(ch.isdigit() for ch in t) and any(ch.isalpha() for ch in t)


def _clean_subject_line(line: str) -> str:
    s = re.sub(r"\s+", " ", line).strip()
    s = _CODE_PREFIX_RE.sub("", s).strip()
    return s


def _looks_like_noise(line: str) -> bool:
    s = re.sub(r"\s+", " ", line).strip()
    if not s:
        return True
    if _NOISE_LINE_RE.match(s):
        return True
    # Standalone old/reference code above VTU header (e.g. "21EC722")
    if _is_valid_code(s) and len(s) <= 10 and " " not in s:
        return True
    return False


def extract_subject_header(page_text: str) -> tuple[str | None, str | None]:
    """Detect (subject_name, course_code) if this page starts a new syllabus."""
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in page_text.splitlines()]
    lines = [ln for ln in lines if ln]

    for idx, line in enumerate(lines):
        if not _COURSE_CODE_LABEL_RE.search(line):
            continue

        # 1. Extract code (may be on same line after label/colon or next lines).
        code: str | None = None
        after_label = _COURSE_CODE_LABEL_RE.split(line, maxsplit=1)[1].strip(" :-–—\t")
        if after_label:
            cand = after_label.split()[0]
            if _is_valid_code(cand):
                code = cand.strip(":;,.()[]")
        if code is None:
            for offset in range(1, 10):
                if idx + offset >= len(lines):
                    break
                cand = lines[idx + offset].strip(" :-–—\t")
                if not cand:
                    continue
                first = cand.split()[0]
                if _is_valid_code(first):
                    code = first.strip(":;,.()[]")
                    break
        if code is None:
            continue

        # 2. Extract subject name from lines immediately before "Course Code".
        title_parts: list[str] = []
        for back in range(idx - 1, max(-1, idx - 10), -1):
            raw = lines[back]
            if _looks_like_noise(raw):
                if title_parts:
                    break
                continue
            cleaned = _clean_subject_line(raw)
            if not cleaned or _looks_like_noise(cleaned):
                if title_parts:
                    break
                continue
            # Stop if we hit an obvious footer/boundary marker from a previous line.
            if re.search(r"(?:syllabus|belagavi|cbcs|effective from)", cleaned, re.I):
                if title_parts:
                    break
                continue
            title_parts.append(cleaned)
            # Most VTU subject titles are 1 line (occasionally 2 lines).
            if len(title_parts) >= 2:
                break

        title_parts.reverse()
        subject = " ".join(title_parts).strip()
        # Strip trailing/duplicate punctuation or standalone leading numbers.
        subject = re.sub(r"^\d+\s+", "", subject).strip()
        subject = re.sub(r"\s*SEMESTER\s*[–\-:]\s*[IVX\d]+\s*$", "", subject, flags=re.I).strip()
        if subject:
            return subject, code

    return None, None


def format_prefix(subject: str | None, code: str | None, scheme_title: str | None) -> str:
    """Format the header prepended to every chunk."""
    if scheme_title:
        return f"Document: {scheme_title}\n"
    if subject and code:
        return f"Subject: {subject} | Code: {code}\n"
    if subject:
        return f"Subject: {subject}\n"
    if code:
        return f"Code: {code}\n"
    return ""


def _split_text_blocks(text: str) -> list[str]:
    """Split page text into clean paragraph/line blocks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    if len(blocks) <= 1 and "\n" in text:
        blocks = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return blocks


def _token_len(tokenizer: Any, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=True, truncation=False))


def _split_long_block(
    tokenizer: Any, block: str, max_body_tokens: int, overlap_tokens: int
) -> list[str]:
    """Split a block exceeding max_body_tokens along lines, then token windows."""
    # First try splitting by lines.
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    if len(lines) > 1:
        pieces: list[str] = []
        cur: list[str] = []
        for ln in lines:
            candidate = "\n".join(cur + [ln]) if cur else ln
            if _token_len(tokenizer, candidate) <= max_body_tokens:
                cur.append(ln)
            else:
                if cur:
                    pieces.append("\n".join(cur))
                if _token_len(tokenizer, ln) <= max_body_tokens:
                    cur = [ln]
                else:
                    pieces.extend(_split_by_tokens(tokenizer, ln, max_body_tokens, overlap_tokens))
                    cur = []
        if cur:
            pieces.append("\n".join(cur))
        return pieces

    return _split_by_tokens(tokenizer, block, max_body_tokens, overlap_tokens)


def _split_by_tokens(
    tokenizer: Any, text: str, max_body_tokens: int, overlap_tokens: int
) -> list[str]:
    """Deterministic sliding token window fallback for very long single lines."""
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    # Reserve space for [CLS]/[SEP] + small safety margin.
    window = max(32, max_body_tokens - 4)
    step = max(16, window - min(overlap_tokens, window // 3))
    out: list[str] = []
    start = 0
    while start < len(token_ids):
        end = min(len(token_ids), start + window)
        piece = tokenizer.decode(token_ids[start:end], skip_special_tokens=True).strip()
        if piece:
            out.append(piece)
        if end >= len(token_ids):
            break
        start += step
    return out


def chunk_page_text(
    tokenizer: Any,
    page_text: str,
    prefix: str,
    target_tokens: int = CHUNK_TARGET_TOKENS,
    overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
) -> list[str]:
    """Chunk one page's text while guaranteeing prefix + body <= EMBED_MAX_TOKENS."""
    prefix_tokens = _token_len(tokenizer, prefix) if prefix else 2
    max_total = min(target_tokens, EMBED_MAX_TOKENS - 4)
    max_body = max(64, max_total - prefix_tokens)

    # First expand any single block that exceeds max_body.
    raw_blocks = _split_text_blocks(page_text)
    blocks: list[str] = []
    for blk in raw_blocks:
        if _token_len(tokenizer, blk) <= max_body:
            blocks.append(blk)
        else:
            blocks.extend(_split_long_block(tokenizer, blk, max_body, overlap_tokens))

    if not blocks:
        return []

    chunks: list[str] = []
    cur: list[str] = []

    def _join(parts: list[str]) -> str:
        return "\n".join(parts)

    def _finalize(body: str) -> str:
        full = f"{prefix}{body}" if prefix else body
        # Final hard guardrail against the model's exact 512-token limit.
        if _token_len(tokenizer, full) > EMBED_MAX_TOKENS:
            allowed = max(32, EMBED_MAX_TOKENS - prefix_tokens - 2)
            ids = tokenizer.encode(body, add_special_tokens=False)[:allowed]
            body = tokenizer.decode(ids, skip_special_tokens=True).strip()
            full = f"{prefix}{body}" if prefix else body
        return full

    for blk in blocks:
        candidate = _join(cur + [blk]) if cur else blk
        if _token_len(tokenizer, candidate) <= max_body and _token_len(
            tokenizer, f"{prefix}{candidate}" if prefix else candidate
        ) <= max_total:
            cur.append(blk)
            continue

        if cur:
            chunks.append(_finalize(_join(cur)))
            # Carry trailing short overlap block(s) if they fit comfortably.
            overlap_cur: list[str] = []
            overlap_budget = min(overlap_tokens, max_body // 4)
            for prev_blk in reversed(cur):
                cand_ov = _join([prev_blk] + overlap_cur) if overlap_cur else prev_blk
                if _token_len(tokenizer, cand_ov) <= overlap_budget:
                    overlap_cur.insert(0, prev_blk)
                else:
                    break
            # Only keep overlap if it leaves room for the new block.
            test_with_ov = _join(overlap_cur + [blk]) if overlap_cur else blk
            if overlap_cur and _token_len(
                tokenizer, f"{prefix}{test_with_ov}" if prefix else test_with_ov
            ) <= max_total:
                cur = overlap_cur + [blk]
            else:
                cur = [blk]
        else:
            cur = [blk]

    if cur:
        chunks.append(_finalize(_join(cur)))

    return chunks


def extract_pdf_pages(pdf_path: Path) -> tuple[list[tuple[int, str]], int]:
    """Return ([(1-based page_num, text), ...], ocr_page_count) for a PDF."""
    doc = pymupdf.open(pdf_path)
    try:
        raw_texts = [page.get_text("text") for page in doc]
        ocr_needed = [
            i
            for i, (page, txt) in enumerate(zip(doc, raw_texts))
            if len(txt.strip()) <= 20 and (len(page.get_images()) > 0 or len(page.get_drawings()) > 50)
        ]
        ocr_texts = ocr_pdf_pages(pdf_path, ocr_needed, dpi=400) if ocr_needed else {}
        pages: list[tuple[int, str]] = []
        for i, txt in enumerate(raw_texts):
            if i in ocr_texts:
                pages.append((i + 1, ocr_texts[i]))
            else:
                pages.append((i + 1, txt))
        return pages, len(ocr_needed)
    finally:
        doc.close()


def build_chunks(
    data_dir: Path = DATA_DIR,
    out_path: Path = CHUNKS_PATH,
    embed_model_name: str = EMBED_MODEL_NAME,
    target_tokens: int = CHUNK_TARGET_TOKENS,
    overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
) -> dict[str, Any]:
    """Extract, prefix, chunk all PDFs in data_dir, and write out_path."""
    set_seed()
    tokenizer = AutoTokenizer.from_pretrained(embed_model_name)

    pdf_files = sorted(data_dir.glob("*.pdf"), key=lambda p: p.name.lower())
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {data_dir}")

    all_chunks: list[dict[str, Any]] = []
    doc_stats: list[dict[str, Any]] = []
    detected_subjects: list[dict[str, Any]] = []
    over_limit = 0
    token_lengths: list[int] = []
    blank_pages_skipped = 0
    total_ocr_pages = 0

    for pdf_path in pdf_files:
        doc_name = pdf_path.name
        doc_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", pdf_path.stem).strip("_")
        scheme_title = SCHEME_TITLES.get(doc_name)

        pages, ocr_count = extract_pdf_pages(pdf_path)
        total_ocr_pages += ocr_count

        current_subject: str | None = None
        current_code: str | None = None
        doc_chunk_count = 0

        for page_num, page_text in pages:
            cleaned_page = page_text.strip()
            if not cleaned_page:
                blank_pages_skipped += 1
                continue

            if not scheme_title:
                found_subject, found_code = extract_subject_header(cleaned_page)
                if found_code:
                    current_subject = found_subject
                    current_code = found_code
                    detected_subjects.append(
                        {
                            "doc": doc_name,
                            "page": page_num,
                            "code": current_code,
                            "subject": current_subject,
                        }
                    )

            prefix = format_prefix(current_subject, current_code, scheme_title)
            page_chunks = chunk_page_text(
                tokenizer,
                cleaned_page,
                prefix=prefix,
                target_tokens=target_tokens,
                overlap_tokens=overlap_tokens,
            )

            for c_idx, chunk_text in enumerate(page_chunks):
                tlen = _token_len(tokenizer, chunk_text)
                token_lengths.append(tlen)
                if tlen > EMBED_MAX_TOKENS:
                    over_limit += 1

                chunk_id = f"{doc_stem}_p{page_num:02d}_c{c_idx:02d}"
                all_chunks.append(
                    {
                        "id": chunk_id,
                        "doc": doc_name,
                        "page": page_num,
                        "text": chunk_text,
                    }
                )
                doc_chunk_count += 1

        doc_stats.append(
            {
                "doc": doc_name,
                "pages": len(pages),
                "ocr_pages": ocr_count,
                "chunks": doc_chunk_count,
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for row in all_chunks:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    token_lengths_sorted = sorted(token_lengths)
    n = len(token_lengths_sorted)
    report = {
        "chunks_path": str(out_path),
        "total_pdfs": len(pdf_files),
        "total_chunks": len(all_chunks),
        "blank_pages_skipped": blank_pages_skipped,
        "ocr_pages": total_ocr_pages,
        "embed_model": embed_model_name,
        "embed_max_tokens": EMBED_MAX_TOKENS,
        "chunks_over_limit": over_limit,
        "token_min": token_lengths_sorted[0] if n else 0,
        "token_median": token_lengths_sorted[n // 2] if n else 0,
        "token_max": token_lengths_sorted[-1] if n else 0,
        "detected_subjects_count": len(detected_subjects),
        "doc_stats": doc_stats,
        "detected_subjects": detected_subjects,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build data/chunks.jsonl from data/*.pdf")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=CHUNKS_PATH)
    parser.add_argument("--show-subjects", action="store_true")
    args = parser.parse_args()

    report = build_chunks(data_dir=args.data_dir, out_path=args.out)
    print(f"Wrote {report['total_chunks']} chunks from {report['total_pdfs']} PDFs to {report['chunks_path']}")
    print(f"OCR pages processed: {report['ocr_pages']} | Blank pages skipped: {report['blank_pages_skipped']}")
    print(
        f"Tokens ({report['embed_model']}, limit={report['embed_max_tokens']}): "
        f"min={report['token_min']} median={report['token_median']} max={report['token_max']} "
        f"over_limit={report['chunks_over_limit']}"
    )
    print(f"Detected subject headers: {report['detected_subjects_count']}")
    print("\nPer-PDF summary:")
    for st in report["doc_stats"]:
        print(f"  {st['doc']:22s} pages={st['pages']:3d} ocr={st['ocr_pages']:2d} chunks={st['chunks']:4d}")
    if args.show_subjects:
        print("\nDetected subjects:")
        for s in report["detected_subjects"]:
            print(f"  {s['doc']:22s} p{s['page']:02d}  {s['code']:12s}  {s['subject']}")


if __name__ == "__main__":
    main()
