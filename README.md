# Docling Hybrid OCR Stand

**Local, offline, zero-resident-RAM document-to-knowledge pipeline** built on **Classic IBM Docling** + **IBM Granite Docling V2 (500M / 2B)** + **local LLM verification (`Qwen3.6-35B-A3B` via MLX)** + **deterministic validators** + **Knowledge Contract (`book-package/2`) export**.

Benchmarked end-to-end on **13,579 pages** across **18 full books (6,947 pages)** and a **100-work multilingual corpus (13 formats, 7 languages, 6,632 PDF/DjVu/PS pages + 46 native non-PDF files)** on a single **MacBook Pro M4 Max (48 GB)** — with **0 crashes, 0 timeouts, 171/171 schema-valid knowledge packages, and 0 MB RAM left resident after exit**.

- **Interactive Benchmarks:** [🇷🇺 Russian Dashboard](https://arcanada.page/NhUN0k3J) · [🇬🇧 English Dashboard](https://arcanada.page/6wNlCC3o)
- **Knowledge Contract:** [contract.place](https://contract.place) · [Arcanada-one/knowledge-contract](https://github.com/Arcanada-one/knowledge-contract) (`book-package/2`)

---

## Why Hybrid Instead of a Single OCR Model?

No single local OCR engine wins on every page type:

| Engine / Pipeline | 10-p Gold Russian CER | 17 Books (6,477 p) Wall Time | Relative Speed | Peak RAM | Audit Errors / Failures |
|---|---:|---:|---:|---:|---:|
| **Old local VLM OCR (`PaddleOCR-VL-1.6`)** | — | 82.25 h (45.72 s/p) | 1.0× (baseline) | ~8–16 GB | 2,388 defects |
| **Classic Docling (`Apple Vision`)** | 7.79% (0.00% flat / 71.03% rotated) | 1.25 h (0.69 s/p) | **65.8×** | 1.3 GB | Wins 72.4% of clean text pages, only 3.4% of tables |
| **Classic Docling (`Granite V1-258M`)** | 19.42% (176.64% rotated) | — | 8.2× | 2.7 GB | Drops rotated/complex pages (4/14 empty in duel) |
| **New Docling `V2-500M` (MLX 8-bit)** | **0.14%** (0.31% rotated) | 5.99 h (3.33 s/p) | **13.7×** | 2.8–3.5 GB | Wins 77.2% of image-heavy & 58.4% of scans |
| **New Docling `V2-2B` (MLX 8-bit)** | **0.14%** | 10.75 h (escalated pages) | 3.7× | 3.7–7.5 GB | Wins 59.7% of tables/diagrams |
| **Hybrid OCR (`Classic + V2-500M → V2-2B`)** | **0.14%** | 18.39 h (10.22 s/p) | **4.47×** | 11.13 GB | **16** audit errors (**149× fewer**) |
| **Full Stand (`Hybrid OCR + Qwen3.6-35B-A3B + Knowledge Audit`)** | **0.14%** | **18.64 h** (10.36 s/p) | **4.41×** | **25.0 GB** *(0 MB after exit)* | **0 crashes · 171/171 PASS · 887 hallucinations rejected** |

---

## Architecture

```text
Input (13 formats: PDF, DjVu, PS, EPUB, HTML, MD, TXT, XLSX, DocC JSON, PPT, ZIP/TAR.GZ/7z)
  │
  ├─► format_adapters.py ──► Native extraction (EPUB/HTML/MD/XLSX/archives) or rasterization (DjVu/PS)
  │
  ├─► Stage 1 — Fast Dual-Read (hybrid.py / full_book_runner.py)
  │     • Classic Docling (Apple Vision / RapidOCR)  — ~0.69 s/p, 1.3 GB RAM
  │     • Granite Docling V2-500M (MLX 8-bit)        — ~3.33 s/p, 3.5 GB RAM
  │
  ├─► Stage 2 — Deterministic Audit & Selective Escalation (validators.py)
  │     • Cross-reading similarity check + defect detectors (repetition loops,
  │       garbled numbers, U+FFFD, mojibake, broken Markdown tables, INN/OGRN/VAT math)
  │     • Escalates ONLY disputed, tabular, rotated, or low-similarity pages to V2-2B
  │     • Releases OCR models from unified memory (11.13 GB → 0 MB)
  │
  ├─► Stage 3 — On-Demand Local LLM Verification (llm_extract.py / kc_semantics.py)
  │     • Spawns local OpenAI-compatible MLX server (Qwen3.6-35B-A3B, ~25 GB RAM)
  │     • Extracts structured fields / grounded facts & relations
  │     • Drops any claim without an exact substring/page quote in source text
  │     • Terminates MLX server on exit → 0 MB resident RAM
  │
  └─► Stage 4 — Export & Self-Contained Validation (kc_exporter.py / excel_export.py)
        • Stitched Markdown with page anchors, JSON metrics, Excel audit workbook
        • Knowledge Contract book-package/2 validated against schemas/book-package.schema.json
```

---

## Requirements

- **Hardware:** Apple Silicon Mac (M1–M4; 16 GB RAM for Hybrid OCR only, 36–48 GB RAM for Full Stand with `Qwen3.6-35B-A3B` 4-bit MLX). Linux/CPU works for Classic Docling and non-MLX setups.
- **Python:** 3.12+
- **Optional system tools** (for full 13-format coverage):
  ```bash
  brew install ghostscript djvulibre p7zip
  ```

### Installation

```bash
git clone https://github.com/Arcanada-one/docling-hybrid-ocr.git
cd docling-hybrid-ocr
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Quick Start

### 1. Process a single document or inbox folder (receipts, invoices, PDFs, scans)

```bash
# Hybrid OCR (Classic + V2-500M, auto-escalate to V2-2B) + deterministic checks
python pipeline.py /path/to/document.pdf --out ./out

# Batch-process a folder with on-demand local Qwen LLM extraction + Excel report
python pipeline.py ./inbox --out ./out --llm
```

### 2. Process full multi-hundred-page books (resumable SQLite checkpoints)

```bash
# Run on a directory of books (100% resumable after Ctrl+C / reboot)
BOOKS_ROOT=/path/to/books OCR_OUT_DIR=./out/full_books \
  python full_book_runner.py --books EN01 RU06
```

### 3. Configure the local LLM (optional)

By default, `OnDemandLlmServer` connects to an existing OpenAI-compatible endpoint at `LOCAL_LLM_URL` (`http://127.0.0.1:8080/v1`), or spawns `mlx_lm.server` on an ephemeral localhost port and **always terminates it on exit**:

```bash
export LOCAL_LLM_MODEL="Youssofal/Qwen3.6-35B-A3B-Abliterated-Heretic-MLX-4bit"
export MLX_SERVER_BIN="$(which mlx_lm.server)"
```

---

## Repository Layout

| File | Role |
|---|---|
| `engine.py` | Unified runner for Classic Docling (`Apple Vision` / `RapidOCR`), `Granite V1-258M`, `Granite V2-500M`, and `Granite V2-2B` with explicit memory teardown |
| `hybrid.py` | Adaptive 3-tier hybrid OCR router (Classic + V2-500M → selective V2-2B escalation) |
| `validators.py` | Deterministic OCR & business-document checks (INN/OGRN checksums, sum/VAT checks, repetition loops, garbled digits, `U+FFFD`, table integrity) |
| `llm_extract.py` | `OnDemandLlmServer` (zero-resident-RAM MLX lifecycle) + dual-reading structured extraction |
| `pipeline.py` | Single-file and folder inbox CLI runner |
| `excel_export.py` | Structured `.xlsx` report & audit table builder |
| `format_adapters.py` | 13-format adapter suite (PDF, DjVu, PostScript, EPUB OPF spine, HTML, MD, TXT, XLSX, Apple DocC JSON, PPT, ZIP/TAR.GZ/7z with SHA-256 dedup) |
| `kc_exporter.py` | Self-contained Knowledge Contract `book-package/2` compiler and SHA-256 + JSON Schema validator |
| `kc_semantics.py` | Grounded LLM fact/relation extractor with anti-hallucination quote verification |
| `full_book_runner.py` | Resumable SQLite batch runner with PyMuPDF page profiling, `page_range` slicing, and worker isolation (`os._exit(0)`) |
| `schemas/book-package.schema.json` | Pinned Knowledge Contract `book-package/2` JSON Schema |

---

## About

Docling Hybrid OCR is a project of the Laboratory of Autonomous Systems and Technologies (LAST), Arcanada: <https://arcanada.ai/en/>. Contact: mail@arcanada.ai.


## License

[MIT](LICENSE)
