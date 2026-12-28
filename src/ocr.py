"""Local OCR fallback using built-in Windows.Media.Ocr for textless PDF pages."""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from pathlib import Path

import pymupdf

_OCR_FIXES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bModule-I\b"), "Module-1"),
    (re.compile(r"\b(RBT Level:\s*)LI\b"), r"\1L1"),
    (re.compile(r"\bTextl\b"), "Text1"),
    (re.compile(r"\b(\d+)-to-l\b"), r"\1-to-1"),
    (re.compile(r"\b8\.201\b"), "8.2.1"),
    (re.compile(r"\b803\.1\b"), "8.3.1"),
    (re.compile(r"\bwith exam le\b"), "with example"),
    (re.compile(r"(?m)^Theo\s*$"), "Theory"),
    (re.compile(r"(?m)^l\.\s+"), "1. "),
]


def clean_ocr_text(text: str) -> str:
    """Fix verified Windows OCR character confusions while keeping text faithful."""
    out = text
    for pattern, repl in _OCR_FIXES:
        out = pattern.sub(repl, out)
    return out

_PS_OCR_SCRIPT = r"""
param([string]$ManifestPath)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Media.Ocr, ContentType=WindowsRuntime]
$null = [Windows.Storage.Streams.IRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime]
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() |
    Where-Object {
        $_.Name -eq 'AsTask' -and
        $_.GetParameters().Count -eq 1 -and
        $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
    })[0]

function Await($WinRtTask, $ResultType) {
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    return $netTask.Result
}

$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if ($null -eq $engine) {
    $lang = [Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages | Select-Object -First 1
    if ($null -eq $lang) {
        throw "No Windows OCR language pack available."
    }
    $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang)
}

$Files = Get-Content -LiteralPath $ManifestPath -Encoding UTF8 | Where-Object { $_.Trim().Length -gt 0 }
foreach ($f in $Files) {
    $fs = [System.IO.File]::OpenRead($f)
    try {
        $stream = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($fs)
        $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        $res = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
        Write-Output ("<<<PAGE:" + [System.IO.Path]::GetFileName($f) + ">>>")
        foreach ($line in $res.Lines) {
            Write-Output $line.Text
        }
    } finally {
        if ($stream) { $stream.Dispose() }
        $fs.Dispose()
    }
}
"""


def ocr_pdf_pages(pdf_path: Path, page_indices: list[int], dpi: int = 400) -> dict[int, str]:
    """Render specified 0-based PDF pages and OCR them with Windows.Media.Ocr.

    Returns a mapping from 0-based page index to extracted text.
    """
    if not page_indices:
        return {}

    doc = pymupdf.open(pdf_path)
    try:
        with tempfile.TemporaryDirectory(prefix="pdf_ocr_") as td:
            png_paths: list[str] = []
            name_to_idx: dict[str, int] = {}
            for idx in page_indices:
                pix = doc[idx].get_pixmap(dpi=dpi)
                name = f"p{idx:04d}.png"
                out_path = os.path.join(td, name)
                pix.save(out_path)
                png_paths.append(out_path)
                name_to_idx[name] = idx

            manifest_path = os.path.join(td, "manifest.txt")
            with open(manifest_path, "w", encoding="utf-8") as fh:
                fh.write("\n".join(png_paths))

            script_path = os.path.join(td, "ocr.ps1")
            with open(script_path, "w", encoding="utf-8") as fh:
                fh.write(_PS_OCR_SCRIPT)

            proc = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    script_path,
                    "-ManifestPath",
                    manifest_path,
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Windows OCR failed for {pdf_path.name} (exit {proc.returncode}): "
                    f"{proc.stderr.strip()}"
                )

            results: dict[int, list[str]] = {}
            current_idx: int | None = None
            for raw_line in proc.stdout.splitlines():
                line = raw_line.strip()
                if line.startswith("<<<PAGE:") and line.endswith(">>>"):
                    fname = line[len("<<<PAGE:") : -3]
                    current_idx = name_to_idx.get(fname)
                    if current_idx is not None:
                        results[current_idx] = []
                elif current_idx is not None:
                    results[current_idx].append(raw_line)

            return {idx: clean_ocr_text("\n".join(lines).strip()) for idx, lines in results.items()}
    finally:
        doc.close()
