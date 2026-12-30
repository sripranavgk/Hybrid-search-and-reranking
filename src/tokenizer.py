"""BM25 tokenizer that keeps codes (e.g. CS-301, 21AI71, 4.2(b)) as whole tokens and parts."""

from __future__ import annotations

import re

# Matches whole lowercase tokens, preserving internal separators (-, ., :, /, _)
# and parenthesized sub-parts such as 4.2(b) or 4.2(b)(i).
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-.:/_][a-z0-9]+|\([a-z0-9]+\))*")
_SEP_RE = re.compile(r"[-.:/_()]+")
_ALNUM_RUN_RE = re.compile(r"[a-z]+|[0-9]+")


def tokenize(text: str) -> list[str]:
    """Tokenize text for BM25 while preserving whole codes and their parts."""
    if not text:
        return []

    lowered = text.lower()
    out: list[str] = []

    for match in _TOKEN_RE.finditer(lowered):
        whole = match.group(0)
        out.append(whole)
        seen = {whole}

        # Emit stem before '(' so queries like "4.2" match "4.2(b)".
        if "(" in whole:
            stem = whole.split("(", 1)[0].rstrip("-.:/_")
            if stem and stem not in seen:
                out.append(stem)
                seen.add(stem)

        # Separator-split parts (e.g. cs-301 -> cs, 301; 4.2(b) -> 4, 2, b).
        for part in _SEP_RE.split(whole):
            if not part:
                continue
            if part not in seen:
                out.append(part)
                seen.add(part)

            # Alpha/digit boundary parts (e.g. 21ai71 -> 21, ai, 71).
            runs = _ALNUM_RUN_RE.findall(part)
            if len(runs) > 1:
                for run in runs:
                    if run not in seen:
                        out.append(run)
                        seen.add(run)

    return out
