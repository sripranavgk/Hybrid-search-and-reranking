# Hybrid Search + Reranking Engine

A reproducible comparison of **BM25**, **dense vector**, **hybrid (weighted RRF)**, and **hybrid + local cross-encoder reranking** on the exact same chunked corpus of **18 VTU engineering syllabus & scheme PDFs** (**1,122 chunks**, **150 detected subject headers**).

Every reported metric in this README comes directly from saved files in `results/`.

## Problem

Dense vector search handles paraphrased topic queries well, while lexical search (BM25) handles exact course codes (`BAD714D`, `BEC654A`, `BIKS609`), textbook chapter numbers, and rare domain terms. This project builds both indexes from a single canonical corpus (`data/chunks.jsonl`), evaluates four retrieval pipelines on held-out questions, measures the accuracy-vs-latency tradeoff on CPU, and serves all four modes via FastAPI.

## Pipeline

```mermaid
flowchart LR
    A["18 PDFs in data/"] --> B["PyMuPDF + Windows OCR<br/>(DSDV_Syllabus.pdf only)"]
    B --> C["Subject + Code Header Prefix<br/>Token-capped <= 512"]
    C --> D["data/chunks.jsonl<br/>(1,122 chunks)"]
    D --> E["BM25Okapi<br/>(code-preserving tokenizer)"]
    D --> F["Chroma (cosine)<br/>BAAI/bge-small-en-v1.5"]
    E -->|"top 30"| G["Weighted RRF<br/>0.7 BM25 / 0.3 vector, k=60"]
    F -->|"top 30"| G
    G -->|"top 50 pool<br/>(actual 38-50 on test)"| H["cross-encoder/<br/>ms-marco-MiniLM-L6-v2"]
    H --> I["Top 5 returned<br/>(top 10 kept for MRR@10)"]
    I --> J["FastAPI GET /search"]
```

## Results (`split="test"`, n = 30)

All numbers are from [results/comparison.md](results/comparison.md) and `results/*_test_summary.json`.
A retrieved chunk counts as a **hit** only if it matches an entry in `golds`: same `doc`, same subject `code` (`null` for scheme documents), and contains the exact gold `text` span.
Latency is measured **warmed up** (3 untimed queries), **one query at a time**, **3 repeats per query**, **including query embedding** (and reranking where applicable).

| Setup | Recall@5 | MRR@10 | p95 Latency (ms) | p50 Latency (ms) | Zero-Result Queries | Source File |
|---|---:|---:|---:|---:|---:|---|
| `bm25` | 0.8000 (24/30) | 0.7062 | **8.47** | 5.88 | 0 | `results/bm25_test_summary.json` |
| `vector` | 0.7000 (21/30) | 0.6470 | 34.13 | 30.41 | 0 | `results/vector_test_summary.json` |
| `hybrid` (0.7 / 0.3) | 0.8000 (24/30) | 0.6625 | 51.21 | 41.67 | 0 | `results/hybrid_test_summary.json` |
| `hybrid_rerank` (cand=50) | **0.9000 (27/30)** | **0.7383** | 2,708.53 | 2,397.31 | 0 | `results/hybrid_rerank_test_summary.json` |

> **Honest takeaway:** **BM25 alone scored `0.8000` (24/30) and is far faster (`8.47 ms` p95 vs `2,708.53 ms` p95 for `hybrid_rerank`).** Weighted RRF `hybrid` tied BM25 on `recall@5` (`0.8000`) with slightly lower `MRR@10` (`0.6625` vs `0.7062`). Adding the local cross-encoder raised `recall@5` to `0.9000` (27/30) and `MRR@10` to `0.7383` — driven by `meaning` queries jumping from `0.7333` to `0.9333` (14/15) — at the cost of **+2,657 ms** p95 latency over `hybrid` (and **~320×** slower than BM25 on CPU).

### Recall@5 vs p95 Latency (Log Scale)

![Recall@5 vs p95 Latency](results/tradeoff.png)

### Breakdown by Question Type (`split="test"`)

| Type | `n` | `bm25` R@5 / MRR@10 | `vector` R@5 / MRR@10 | `hybrid` R@5 / MRR@10 | `hybrid_rerank` R@5 / MRR@10 |
|---|---:|---:|---:|---:|---:|
| `meaning` | 15 | 0.7333 (11/15) / 0.5901 | 0.6667 (10/15) / 0.5817 | 0.7333 (11/15) / 0.5694 | **0.9333 (14/15) / 0.6350** |
| `exact` | 9 | 0.7778 (7/9) / 0.7037 | 0.5556 (5/9) / 0.6038 | 0.7778 (7/9) / 0.5926 | **0.7778 (7/9) / 0.7361** |
| `rare` | 6 | 1.0000 (6/6) / 1.0000 | 1.0000 (6/6) / 0.8750 | 1.0000 (6/6) / 1.0000 | **1.0000 (6/6) / 1.0000** |

### `dev` Split Tuning (`n = 20`, never tuned on `test`)

- **Hybrid RRF grid** (`results/hybrid_dev_grid.json`, `rrf_k=60`, top 30 from each retriever):
  `w_bm25=0.7` / `w_vec=0.3` tied with `0.8` / `0.2` at `recall@5=0.9500 (19/20)` and `MRR@10=0.8208`; `0.7` was chosen (closest to `0.5`).
- **Reranker candidate sweep** (`results/rerank_dev_sweep.json`, fixed `0.7 / 0.3` RRF, fusion depth 30 each unchanged):

| Requested | Actual Pool (`min–max`, mean, `<req`) | Dev Recall@5 | Dev MRR@10 | Dev p95 (ms) | Zero-Result |
|---:|---|---:|---:|---:|---:|
| 20 | 20–20, mean 20.00, `<req`: 0 | 0.9000 (18/20) | 0.7667 | 1,222.95 | 0 |
| 30 | 30–30, mean 30.00, `<req`: 0 | 0.9000 (18/20) | 0.7667 | 2,276.33 | 0 |
| **50** *(selected)* | 39–50, mean 48.20, `<req`: 11 | **0.9500 (19/20)** | **0.7905** | 2,669.37 | 0 |

On `test`, requesting `50` rerank candidates yielded actual pool sizes of `38–50` (mean `47.23`, `19` queries below `50`).

## Real Examples (`results/*_test_ranks.jsonl`)

### Where Reranking (or BM25) Helped

| ID | Type | Question | `bm25` | `vector` | `hybrid` | `hybrid_rerank` |
|---|---|---|---:|---:|---:|---:|
| `q20` | `meaning` | *In Natural Language Processing, which ready-made language databases and tools are introduced?* | miss | miss | miss | **rank 5** |
| `q16` | `meaning` | *In the Computer Networks course, which protocols handle finding routes for single destinations versus multicast groups?* | miss | rank 1 | miss | **rank 3** |
| `q22` | `meaning` | *In Digital System Design using Verilog, where do students describe logic by how signals feed one another instead of wiring up gates?* | rank 4 | rank 8 | miss | **rank 5** |
| `q25` | `meaning` | *In Research Methodology and IPR, which Indian laws protect inventions, brands and product appearance?* | rank 7 | rank 3 | rank 4 | **rank 2** |
| `q34` | `exact` | *In BCS703 (Cryptography & Network Security), which textbook chapters cover X.509 Certificates and Public Key Infrastructures?* | rank 1 | rank 6 | rank 2 | **rank 1** |
| `q40` | `exact` | *In BTE602 (Microwave and Antenna Theory), which textbook sections cover the Smith chart and single stub matching?* | rank 1 | rank 8 | rank 2 | **rank 1** |

### Where Reranking (or Hybrid) Ranked Worse

| ID | Type | Question | `bm25` | `vector` | `hybrid` | `hybrid_rerank` |
|---|---|---|---:|---:|---:|---:|
| `q11` | `meaning` | *In Mathematics for Computer Science, which discrete and continuous probability laws are covered alongside problems on expectation and spread?* | **rank 1** | miss | rank 3 | rank 3 |
| `q12` | `meaning` | *In the Database Management System course, what is taught beyond third normal form?* | **rank 1** | rank 7 | rank 2 | rank 3 |
| `q24` | `meaning` | *In the Artificial Intelligence in Cyber Security syllabus, how is threat monitoring framed using rules versus learning from examples?* | **rank 1** | **rank 1** | **rank 1** | rank 2 |
| `q36` | `exact` | *In BUE714B (RISC-V Processor), what topics appear in Module-2 under Representing Instructions in the Computer?* | **rank 1** | **rank 1** | **rank 1** | rank 2 |

No question dropped out of the top 5 when moving from `bm25` or `hybrid` to `hybrid_rerank`.

## How to Run

```powershell
# 1. Install pinned dependencies
pip install -r requirements.txt

# 2. Build data/chunks.jsonl and both indexes (uses local Windows OCR on textless PDFs)
python -m src.chunking
python -m src.indexes --build

# 3. Validate data/questions.jsonl
python -m src.validate_questions

# 4. Run baselines, dev tuning, test eval, comparison, and chart
python -m src.eval --setup bm25 --split dev
python -m src.eval --setup bm25 --split test
python -m src.eval --setup vector --split dev
python -m src.eval --setup vector --split test
python -m src.hybrid --grid-dev
python -m src.eval --setup hybrid --split test
python -m src.rerank --sweep-dev
python -m src.eval --setup hybrid_rerank --split test
python -m src.compare
python -m src.plot_tradeoff

# 5. Start the FastAPI server (models loaded once at startup)
uvicorn src.api:app --reload
# GET http://127.0.0.1:8000/search?q=BAD714D+SimRank&mode=rerank&top_k=5
# Modes: bm25 | vector | hybrid | rerank

# 6. Run tests
pytest -v
```

> If `BAAI/bge-small-en-v1.5` and `cross-encoder/ms-marco-MiniLM-L6-v2` are already cached locally, set `HF_HUB_OFFLINE=1` to skip Hub checks.

## Limitations & Known Flaws

- **Small test set:** Only **30 questions** are in `split="test"`, so a single question moves `recall@5` by **~3.3 percentage points**.
- **Single-machine CPU latency:** All timings were collected on one machine (`Windows 11`, `AMD64`, 16 CPU cores, no GPU). GPU batching or a smaller reranker would substantially lower reranking latency.
- **AI-drafted questions, single reviewer:** Questions were initially AI-drafted from the PDFs, checked by one person, and a subset of `meaning`/`exact`/`rare` prompts were rewritten by hand.
- **Reranker cost:** Running `cross-encoder/ms-marco-MiniLM-L6-v2` locally has **\$0 API cost**; its cost is the added CPU latency (`2,708.53 ms` p95 vs `51.21 ms` for `hybrid` and `8.47 ms` for `bm25`).
- **Known question flaws (kept untouched per evaluation hygiene):**
  - **`q04` (`dev` / `meaning`):** *"In the Machine Learning course, which families of algorithms are students introduced to?"* — underspecified because the corpus contains multiple ML courses (`BCS602`, `BAI602`, `22SAM13`, `BAI702`).
  - **`q32` (`test` / `exact`):** *"Which course code corresponds to Radar Communication in the VII Semester ECE scheme?"* — `7ecesch.pdf` extracts `"RadarCommunication"` without a space. All four setups actually retrieved the `BEC714D` syllabus (`7etssyll.pdf` p25/p26) and were scored as misses (`bm25=miss`, `vector=7`, `hybrid=miss`, `hybrid_rerank=miss`) because the gold only listed `7ecesch.pdf`.
  - **`q37` (`test` / `exact`):** *"In BIS657A, which synchronization wait commands and settings are covered in experiment 9?"* — combining the exact course code `BIS657A` with the distinctive word `"synchronization"` makes this an easy rank-1 hit across all four setups (and the gold text spans overlapping chunks `6csesyll_p41_c00` and `6csesyll_p41_c01`).
- **OCR artifacts:** `DSDV_Syllabus.pdf` has zero embedded text (vector outlines), so it is extracted via local `Windows.Media.Ocr` at 400 DPI with targeted post-processing in `src/ocr.py`.
