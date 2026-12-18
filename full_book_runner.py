#!/usr/bin/env python3
"""Production full-book benchmark & processing runner: Triple-Audit (Classic Apple Vision + V2-500M -> auto-escalate V2-2B).

Features built for multi-thousand-page reliability:
  - Per-page PyMuPDF content profiling (text layer, raster image coverage, vector ops, rotation)
    so benchmark metrics break down cleanly by page archetype (text, tables, images/diagrams, scans).
  - Page-by-page execution with immediate SQLite checkpointing (100% resumable after any stop/crash).
  - Periodic GC + mlx.core.clear_cache() to keep unified memory flat across hundreds of pages.
  - Per-page exception isolation (a toxic page is logged as FAILED without aborting the book).
  - Full artifact preservation: stitched document.md (with Doclab-compatible <a id="pNNNN"></a> anchors),
    per-page winning Markdown, raw readings for escalated/audited pages, book_metrics.json, book_audit.md.
  - Direct apples-to-apples comparison against the old Doclab stand (Books/<book>/ocr/).
"""
from __future__ import annotations

import argparse
import difflib
import gc
import json
import os
import re
import sqlite3
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil
import pymupdf

from engine import DoclingEngine
from validators import validate_cross_readings, validate_document_text

BOOKS_ROOT = Path(os.environ.get("BOOKS_ROOT", "./books"))
DEFAULT_OUT = Path(os.environ.get("OCR_OUT_DIR", "./out/full_books"))

BOOK_ARCHETYPES = {
    "EN01": ("mixed_tech", "Таблицы + схемы + 2 колонки (EN native)"),
    "EN02": ("text_native", "Чистый текст и структура (EN native)"),
    "EN03": ("code_diagrams", "Код Python + диаграммы (EN native)"),
    "EN04": ("math_tables", "Математика + числовые таблицы (EN native)"),
    "EN05": ("historical_en", "Исторический скан + таблицы (EN scan)"),
    "EN06": ("text_scan_en", "Книжный скан, текст (EN scan)"),
    "EN07": ("math_scan", "Формулы и графики (EN math scan)"),
    "EN08": ("images_plates", "Цветные иллюстрации и орнаменты (EN scan)"),
    "RU01": ("historical_ru", "Дореформенный скан, 2 колонки (RU 1903)"),
    "RU02": ("historical_ru", "Дореформенный скан (RU)"),
    "RU03": ("text_scan_ru", "Современный русский скан, текст (RU 1934)"),
    "RU04": ("math_ru", "Русский + дифуравнения (RU 1892)"),
    "RU05": ("tables_formulas_ru", "Русские таблицы + формулы (RU 1926)"),
    "RU06": ("tables_nav_ru", "Плотные таблицы + формулы + рисунки (RU Файн)"),
    "RU07": ("diagrams_ru", "Схемы и чертежи автоматики (RU Тимофеев)"),
    "RU08": ("illustrated_ru", "Иллюстрации + рецепты + таблицы (RU Молчанова)"),
    "RU09": ("handbook_tables_ru", "Справочник строителя: таблицы + чертежи (RU Казачёк)"),
    "RU10": ("modern_layout_ru", "Современная вёрстка + таблицы (RU Ильяхов)"),
}

ANCHOR_RE = re.compile(r'<a\s+id="[^"]*"></a>\s*')
NUM_RE = re.compile(r"\d+(?:[.,]\d+)?")
MD_FMT_RE = re.compile(r"(?:<!--\s*image\s*-->|^#{1,6}\s+|[*_`]+|^\|[\s\-:|]+\|\s*$)", re.MULTILINE)


def _plain_for_sim(md: str) -> str:
    """Strip pure Markdown decoration (headings, bold/italic, image comments, table divider rules)
    so dual-read similarity measures real text/number agreement rather than formatting style."""
    s = MD_FMT_RE.sub(" ", md)
    s = s.replace("|", " ")
    return " ".join(s.split())


def clear_mlx_cache() -> None:
    gc.collect()
    try:
        import mlx.core as mx
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()
    except Exception:
        pass


def current_rss_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)


def init_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS page_runs (
            book_code TEXT NOT NULL,
            page_no INTEGER NOT NULL,
            status TEXT NOT NULL,
            page_type TEXT,
            has_text_layer INTEGER,
            native_chars INTEGER,
            image_count INTEGER,
            image_area_ratio REAL,
            drawing_ops INTEGER,
            rotation INTEGER,
            classic_s REAL,
            v2_500m_s REAL,
            v2_2b_s REAL,
            total_s REAL,
            rss_mb REAL,
            classic_chars INTEGER,
            v2_500m_chars INTEGER,
            v2_2b_chars INTEGER,
            final_chars INTEGER,
            tables_count INTEGER,
            sim_classic_500m REAL,
            escalated INTEGER,
            escalation_reason TEXT,
            winner TEXT,
            audit_verdict TEXT,
            audit_errors INTEGER,
            audit_warnings INTEGER,
            audit_codes TEXT,
            doclab_chars INTEGER,
            sim_vs_doclab REAL,
            error TEXT,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (book_code, page_no)
        )
        """
    )
    conn.commit()
    return conn


def find_book(code: str) -> tuple[Path, Path, Path]:
    matches = sorted(BOOKS_ROOT.glob(f"{code} —*"))
    if not matches:
        raise FileNotFoundError(f"Book {code} not found in {BOOKS_ROOT}")
    bdir = matches[0]
    pdfs = sorted((bdir / "source").glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDF in {bdir / 'source'}")
    return bdir, pdfs[0], bdir / "ocr"


def profile_pdf_pages(pdf_path: Path, page_range: tuple[int, int] | None = None) -> tuple[int, list[dict[str, Any]]]:
    """Fast per-page structural profiling from PDF display list (<2ms/page even on 50MP JPX scans)."""
    doc = pymupdf.open(pdf_path)
    total_pages = len(doc)
    profiles: list[dict[str, Any]] = []
    lo, hi = page_range if page_range is not None else (1, total_pages)
    lo = max(1, lo)
    hi = min(total_pages, hi)
    try:
        for i in range(lo, hi + 1):
            page = doc[i - 1]
            rect = page.rect
            page_area = max(rect.width * rect.height, 1.0)
            native_txt = page.get_text("text") or ""
            native_chars = len(native_txt.strip())

            # get_image_info(xrefs=False) reads bbox from display list without decoding 50MP streams!
            img_area = 0.0
            img_infos = page.get_image_info(xrefs=False)
            for info in img_infos:
                bbox = info.get("bbox")
                if bbox and len(bbox) == 4:
                    img_area += max(0.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
            img_count = len(img_infos) if img_infos else len(page.get_images(full=False))
            img_ratio = min(1.0, img_area / page_area)
            try:
                drawings = len(page.get_drawings())
            except Exception:
                drawings = 0

            has_text = native_chars >= 50
            if native_chars < 15 and img_count == 0 and drawings < 5:
                ptype = "blank"
            elif not has_text and img_ratio >= 0.75:
                ptype = "scan_page"
            elif img_ratio >= 0.35 or img_count >= 3:
                ptype = "image_heavy"
            elif drawings >= 40:
                ptype = "table_or_diagram"
            elif has_text:
                ptype = "text_native"
            else:
                ptype = "mixed"

            profiles.append({
                "page_no": i,
                "page_type": ptype,
                "has_text_layer": int(has_text),
                "native_chars": native_chars,
                "image_count": img_count,
                "image_area_ratio": round(img_ratio, 3),
                "drawing_ops": drawings,
                "rotation": int(page.rotation or 0),
            })
    finally:
        doc.close()
    return total_pages, profiles


def load_doclab_pages(ocr_dir: Path) -> tuple[dict[int, str], dict[str, Any]]:
    doc_md_path = ocr_dir / "document.md"
    pages: dict[int, str] = {}
    if doc_md_path.exists():
        txt = doc_md_path.read_text(encoding="utf-8")
        parts = re.split(r'(?=<a id="p\d{4}"></a>)', txt)
        for part in parts:
            m = re.match(r'<a id="p(\d{4})"></a>', part)
            if m:
                pno = int(m.group(1))
                pages[pno] = ANCHOR_RE.sub("", part).strip()

    meta: dict[str, Any] = {"wall_seconds": None, "damage_count": None, "total_pages": len(pages)}
    mf = ocr_dir / "manifest.json"
    if mf.exists():
        m = json.loads(mf.read_text(encoding="utf-8"))
        meta["wall_seconds"] = (m.get("metrics") or {}).get("wall_seconds")
    dmg_md = ocr_dir / "DAMAGE.md"
    if dmg_md.exists():
        m = re.search(r"Damaged or unverified places:\s*\*\*(\d+)\*\*", dmg_md.read_text(encoding="utf-8"))
        if m:
            meta["damage_count"] = int(m.group(1))
    return pages, meta


def count_tables(md: str) -> int:
    in_tbl = False
    n = 0
    for ln in md.splitlines():
        s = ln.strip()
        if s.startswith("|") and s.endswith("|"):
            if not in_tbl:
                in_tbl = True
                n += 1
        else:
            in_tbl = False
    return n + len(re.findall(r"<table\b", md, flags=re.I))


def score_candidate(md: str, audit: dict[str, Any], median_len: float) -> float:
    """Deterministic quality score to select winner among (classic, v2-500m, v2-2b)."""
    score = 100.0
    score -= audit["error_count"] * 30.0
    score -= audit["warning_count"] * 8.0
    chars = len(md.strip())
    if median_len >= 200 and chars < median_len * 0.45:
        score -= 35.0  # penalize truncated VLM outputs heavily!
    if median_len >= 200 and chars > median_len * 2.5:
        score -= 15.0  # penalize noisy diagram text hallucination
    score += min(count_tables(md), 4) * 4.0
    return round(score, 2)


def decide_escalation(
    classic_md: str,
    v500_md: str,
    aud_classic: dict[str, Any],
    aud_500: dict[str, Any],
    sim: float,
    cross_diffs: int,
    sim_threshold: float,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    lc, l5 = len(classic_md.strip()), len(v500_md.strip())
    max_l = max(lc, l5)
    min_l = min(lc, l5)

    if aud_500["error_count"] > 0 or aud_classic["error_count"] > 0:
        reasons.append(f"audit_error(c={aud_classic['error_count']},500m={aud_500['error_count']})")
    if max_l >= 200 and (min_l / max_l) < 0.60:
        reasons.append(f"length_mismatch(c={lc},500m={l5})")
    if max_l >= 120 and sim < sim_threshold:
        reasons.append(f"low_sim({sim:.3f}<{sim_threshold})")
    if abs(count_tables(classic_md) - count_tables(v500_md)) >= 1 and max_l >= 200:
        reasons.append(f"table_mismatch(c={count_tables(classic_md)},500m={count_tables(v500_md)})")

    return len(reasons) > 0, reasons


def choose_winner(
    candidates: dict[str, tuple[str, dict[str, Any]]],
    prefer_vlm_on_tie: bool = True,
) -> tuple[str, str, dict[str, Any]]:
    lens = [len(md.strip()) for md, _ in candidates.values()]
    med = statistics.median(lens) if lens else 0.0

    scored = []
    priority = {"v2-2b": 3, "v2-500m": 2, "classic": 1} if prefer_vlm_on_tie else {"classic": 3, "v2-2b": 2, "v2-500m": 1}
    for name, (md, aud) in candidates.items():
        s = score_candidate(md, aud, med)
        scored.append((s, priority.get(name, 0), name, md, aud))
    scored.sort(reverse=True)
    _, _, w_name, w_md, w_aud = scored[0]
    return w_name, w_md, w_aud


def run_book(
    code: str,
    out_root: Path,
    conn: sqlite3.Connection,
    eng_classic: DoclingEngine,
    eng_500m: DoclingEngine,
    eng_2b_box: list[DoclingEngine | None],
    sim_threshold: float = 0.84,
    enable_2b_escalation: bool = True,
    max_pages: int | None = None,
    page_range: tuple[int, int] | None = None,
    finalize: bool = True,
    force: bool = False,
) -> dict[str, Any]:
    bdir, pdf, ocr_dir = find_book(code)
    arch_key, arch_label = BOOK_ARCHETYPES.get(code, ("other", "Other"))
    book_out = out_root / code
    pages_out = book_out / "pages"
    raw_out = book_out / "raw"
    pages_out.mkdir(parents=True, exist_ok=True)
    raw_out.mkdir(parents=True, exist_ok=True)

    if page_range == (0, -1):
        doc_tmp = pymupdf.open(pdf)
        total_pages = len(doc_tmp)
        doc_tmp.close()
        if max_pages is not None:
            total_pages = min(total_pages, max_pages)
        profiles = []
    else:
        total_pages, profiles = profile_pdf_pages(pdf, page_range=page_range)
        if max_pages is not None:
            total_pages = min(total_pages, max_pages)
            profiles = [p for p in profiles if p["page_no"] <= total_pages]
    doclab_pages, doclab_meta = load_doclab_pages(ocr_dir)

    if page_range is None:
        print(
            f"\n================ {code}: {bdir.name} ({total_pages} pages, archetype={arch_key}) ================",
            flush=True,
        )
        if doclab_meta["wall_seconds"]:
            print(
                f"Doclab baseline: {doclab_meta['wall_seconds']:.1f}s ({doclab_meta['wall_seconds']/max(doclab_meta['total_pages'],1):.2f}s/p), "
                f"DAMAGE={doclab_meta['damage_count']}",
                flush=True,
            )

    eng_classic_ocr_box: list[DoclingEngine | None] = [None]
    done_count = 0
    escalated_count = 0
    failed_count = 0
    t_book_start = time.perf_counter()

    for idx, prof in enumerate(profiles, 1):
        pno = prof["page_no"]
        pfile = pages_out / f"p{pno:04d}.md"

        if not force:
            row = conn.execute(
                "SELECT status, escalated FROM page_runs WHERE book_code=? AND page_no=?",
                (code, pno),
            ).fetchone()
            if row and row[0] == "done" and pfile.exists():
                done_count += 1
                escalated_count += int(row[1] or 0)
                continue

        t0 = time.perf_counter()
        try:
            # On scanned pages with no real text layer (or only a <150-char page number/watermark),
            # force Apple Vision full-page OCR so classic produces a genuine second reading.
            use_force_ocr = (prof["native_chars"] < 150) and (prof["image_count"] > 0)
            if use_force_ocr:
                if eng_classic_ocr_box[0] is None:
                    eng_classic_ocr_box[0] = DoclingEngine("classic-ocr")
                r_c = eng_classic_ocr_box[0].convert(pdf, pages=[pno])
            else:
                r_c = eng_classic.convert(pdf, pages=[pno])
            c_md = r_c["page_markdowns"].get(pno, r_c["markdown"]).strip()

            r_5 = eng_500m.convert(pdf, pages=[pno])
            m5_md = r_5["page_markdowns"].get(pno, r_5["markdown"]).strip()

            aud_c = validate_document_text(c_md)
            aud_5 = validate_document_text(m5_md)
            cross = validate_cross_readings("v2-500m", {pno: m5_md}, "classic", {pno: c_md})
            # Format-normalized similarity avoids false escalations on pure Markdown styling diffs
            sim = round(
                difflib.SequenceMatcher(None, _plain_for_sim(m5_md), _plain_for_sim(c_md), autojunk=False).ratio(),
                4,
            )

            need_esc, esc_reasons = decide_escalation(
                c_md, m5_md, aud_c, aud_5, sim, cross["disagreement_count"], sim_threshold
            )

            m2_md: str | None = None
            v2b_s = 0.0
            candidates: dict[str, tuple[str, dict[str, Any]]] = {
                "classic": (c_md, aud_c),
                "v2-500m": (m5_md, aud_5),
            }

            if need_esc and enable_2b_escalation:
                if eng_2b_box[0] is None:
                    print("  [lazy-load] Loading Granite Docling V2-2B (MLX) for escalated pages...", flush=True)
                    eng_2b_box[0] = DoclingEngine("v2-2b")
                r_2 = eng_2b_box[0].convert(pdf, pages=[pno])
                m2_md = r_2["page_markdowns"].get(pno, r_2["markdown"]).strip()
                v2b_s = r_2["wall_s"]
                candidates["v2-2b"] = (m2_md, validate_document_text(m2_md))
                escalated_count += 1

            # Prefer native classic on clean tie if page is pure native text without tables; otherwise prefer VLM
            prefer_vlm = not (prof["page_type"] == "text_native" and count_tables(m5_md) == 0)
            winner, final_md, final_aud = choose_winner(candidates, prefer_vlm_on_tie=prefer_vlm)

            # Refine page_type if OCR actually discovered tables on the page
            effective_ptype = "table_page" if count_tables(final_md) > 0 else prof["page_type"]

            pfile.write_text(final_md, encoding="utf-8")
            # Save raw readings for escalated pages or audit issues (keeps disk clean while preserving full evidence!)
            if need_esc or final_aud["error_count"] > 0:
                (raw_out / f"p{pno:04d}_classic.md").write_text(c_md, encoding="utf-8")
                (raw_out / f"p{pno:04d}_v2-500m.md").write_text(m5_md, encoding="utf-8")
                if m2_md is not None:
                    (raw_out / f"p{pno:04d}_v2-2b.md").write_text(m2_md, encoding="utf-8")

            dl_md = doclab_pages.get(pno, "")
            sim_dl = (
                round(difflib.SequenceMatcher(None, " ".join(dl_md.split()), " ".join(final_md.split()), autojunk=False).ratio(), 4)
                if dl_md else None
            )

            total_s = round(time.perf_counter() - t0, 3)
            rss = current_rss_mb()
            codes_str = ",".join(i["code"] for i in final_aud["issues"])

            conn.execute(
                """
                INSERT INTO page_runs(
                    book_code, page_no, status, page_type, has_text_layer, native_chars,
                    image_count, image_area_ratio, drawing_ops, rotation,
                    classic_s, v2_500m_s, v2_2b_s, total_s, rss_mb,
                    classic_chars, v2_500m_chars, v2_2b_chars, final_chars, tables_count,
                    sim_classic_500m, escalated, escalation_reason, winner,
                    audit_verdict, audit_errors, audit_warnings, audit_codes,
                    doclab_chars, sim_vs_doclab, error, updated_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,NULL,?)
                ON CONFLICT(book_code, page_no) DO UPDATE SET
                    status=excluded.status, page_type=excluded.page_type,
                    classic_s=excluded.classic_s, v2_500m_s=excluded.v2_500m_s, v2_2b_s=excluded.v2_2b_s,
                    total_s=excluded.total_s, rss_mb=excluded.rss_mb,
                    classic_chars=excluded.classic_chars, v2_500m_chars=excluded.v2_500m_chars,
                    v2_2b_chars=excluded.v2_2b_chars, final_chars=excluded.final_chars,
                    tables_count=excluded.tables_count, sim_classic_500m=excluded.sim_classic_500m,
                    escalated=excluded.escalated, escalation_reason=excluded.escalation_reason,
                    winner=excluded.winner, audit_verdict=excluded.audit_verdict,
                    audit_errors=excluded.audit_errors, audit_warnings=excluded.audit_warnings,
                    audit_codes=excluded.audit_codes, doclab_chars=excluded.doclab_chars,
                    sim_vs_doclab=excluded.sim_vs_doclab, error=NULL, updated_at=excluded.updated_at
                """,
                (
                    code, pno, "done", effective_ptype, prof["has_text_layer"], prof["native_chars"],
                    prof["image_count"], prof["image_area_ratio"], prof["drawing_ops"], prof["rotation"],
                    r_c["wall_s"], r_5["wall_s"], v2b_s, total_s, rss,
                    len(c_md), len(m5_md), len(m2_md) if m2_md is not None else None, len(final_md), count_tables(final_md),
                    sim, int(need_esc and enable_2b_escalation), "; ".join(esc_reasons), winner,
                    final_aud["verdict"], final_aud["error_count"], final_aud["warning_count"], codes_str,
                    len(dl_md) if dl_md else None, sim_dl, datetime.now(timezone.utc).isoformat(),
                ),
            )
            conn.commit()
            done_count += 1

            if idx == 1 or idx % 10 == 0 or idx == total_pages or need_esc:
                elapsed = time.perf_counter() - t_book_start
                rate = elapsed / max(done_count, 1)
                eta_m = (total_pages - idx) * rate / 60.0
                tag = f"ESC({','.join(esc_reasons)[:32]})->{winner}" if need_esc else f"OK->{winner}"
                print(
                    f"  [{code} {idx:4d}/{total_pages}] {effective_ptype:16s} | {total_s:5.2f}s (c={r_c['wall_s']:.2f} 500m={r_5['wall_s']:.2f}"
                    + (f" 2b={v2b_s:.2f}" if v2b_s else "")
                    + f") | sim={sim:.2f} | {tag} | RSS={rss:.0f}MB | ETA {eta_m:.1f}m",
                    flush=True,
                )
        except Exception as exc:
            failed_count += 1
            print(f"  !! [{code} p{pno:04d}] FAILED: {exc}", file=sys.stderr, flush=True)
            conn.execute(
                """
                INSERT INTO page_runs(book_code, page_no, status, page_type, error, updated_at)
                VALUES (?, ?, 'failed', ?, ?, ?)
                ON CONFLICT(book_code, page_no) DO UPDATE SET
                    status='failed', error=excluded.error, updated_at=excluded.updated_at
                """,
                (code, pno, prof["page_type"], str(exc)[:2000], datetime.now(timezone.utc).isoformat()),
            )
            conn.commit()

        if idx % 10 == 0:
            clear_mlx_cache()

    if eng_classic_ocr_box[0] is not None:
        eng_classic_ocr_box[0].close()
    clear_mlx_cache()

    if not finalize:
        return {"book_code": code, "batch_done": done_count, "batch_failed": failed_count}

    # Stitch full document.md (Doclab-compatible page anchors)
    stitched: list[str] = []
    for pno in range(1, total_pages + 1):
        pfile = pages_out / f"p{pno:04d}.md"
        body = pfile.read_text(encoding="utf-8") if pfile.exists() else f"<!-- PAGE {pno} MISSING/FAILED -->"
        stitched.append(f'<a id="p{pno:04d}"></a>\n\n{body}')
    full_md = "\n\n".join(stitched) + "\n"
    (book_out / "document.md").write_text(full_md, encoding="utf-8")

    # Compute full-book metrics from SQLite
    rows = conn.execute(
        """
        SELECT page_no, status, page_type, classic_s, v2_500m_s, v2_2b_s, total_s, rss_mb,
               final_chars, tables_count, sim_classic_500m, escalated, winner,
               audit_verdict, audit_errors, audit_warnings, audit_codes, sim_vs_doclab
        FROM page_runs WHERE book_code=? ORDER BY page_no
        """,
        (code,),
    ).fetchall()

    ok_rows = [r for r in rows if r[1] == "done"]
    totals = [r[6] for r in ok_rows if r[6] is not None]
    totals_sorted = sorted(totals)
    p95 = totals_sorted[int(0.95 * (len(totals_sorted) - 1))] if totals_sorted else 0.0
    total_wall = round(sum(totals), 2)
    avg_spp = round(total_wall / max(len(ok_rows), 1), 2)
    med_spp = round(statistics.median(totals), 2) if totals else 0.0
    dl_wall = doclab_meta["wall_seconds"]
    dl_spp = round(dl_wall / max(doclab_meta["total_pages"], 1), 2) if dl_wall else None
    speedup = round(dl_spp / max(avg_spp, 0.01), 2) if dl_spp else None

    winner_counts: dict[str, int] = {}
    ptype_stats: dict[str, dict[str, Any]] = {}
    for r in ok_rows:
        w = r[12] or "unknown"
        winner_counts[w] = winner_counts.get(w, 0) + 1
        pt = r[2] or "other"
        s = ptype_stats.setdefault(pt, {"pages": 0, "wall_s": 0.0, "escalated": 0, "errors": 0, "tables": 0})
        s["pages"] += 1
        s["wall_s"] = round(s["wall_s"] + (r[6] or 0.0), 2)
        s["escalated"] += int(r[11] or 0)
        s["errors"] += int(r[14] or 0)
        s["tables"] += int(r[9] or 0)
    for pt, s in ptype_stats.items():
        s["sec_per_page"] = round(s["wall_s"] / max(s["pages"], 1), 2)

    sims_dl = [r[17] for r in ok_rows if r[17] is not None]
    book_metrics = {
        "book_code": code,
        "book_name": bdir.name,
        "archetype": arch_key,
        "archetype_label": arch_label,
        "pdf": str(pdf),
        "total_pages": total_pages,
        "done_pages": len(ok_rows),
        "failed_pages": len(rows) - len(ok_rows),
        "wall_s": total_wall,
        "avg_sec_per_page": avg_spp,
        "median_sec_per_page": med_spp,
        "p95_sec_per_page": round(p95, 2),
        "classic_total_s": round(sum(r[3] or 0 for r in ok_rows), 2),
        "v2_500m_total_s": round(sum(r[4] or 0 for r in ok_rows), 2),
        "v2_2b_total_s": round(sum(r[5] or 0 for r in ok_rows), 2),
        "peak_rss_mb": round(max((r[7] or 0 for r in ok_rows), default=0.0), 1),
        "escalated_pages": sum(int(r[11] or 0) for r in ok_rows),
        "escalation_rate_pct": round(100.0 * sum(int(r[11] or 0) for r in ok_rows) / max(len(ok_rows), 1), 1),
        "winner_counts": winner_counts,
        "total_chars": sum(r[8] or 0 for r in ok_rows),
        "total_tables": sum(r[9] or 0 for r in ok_rows),
        "audit_errors": sum(r[14] or 0 for r in ok_rows),
        "audit_warnings": sum(r[15] or 0 for r in ok_rows),
        "doclab_wall_s": dl_wall,
        "doclab_sec_per_page": dl_spp,
        "doclab_damage_count": doclab_meta["damage_count"],
        "speedup_vs_doclab": speedup,
        "avg_sim_vs_doclab": round(sum(sims_dl) / len(sims_dl), 4) if sims_dl else None,
        "by_page_type": ptype_stats,
    }
    (book_out / "book_metrics.json").write_text(json.dumps(book_metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"=== DONE {code}: {len(ok_rows)}/{total_pages} pages in {total_wall:.1f}s ({avg_spp:.2f}s/p, med={med_spp:.2f}, p95={p95:.2f}) | "
        f"speedup={speedup}x vs Doclab | escalated={book_metrics['escalated_pages']} ({book_metrics['escalation_rate_pct']}%) | "
        f"errors={book_metrics['audit_errors']} | peak_RSS={book_metrics['peak_rss_mb']:.0f}MB ===",
        flush=True,
    )
    return book_metrics


def supervise_book(
    code: str,
    out_root: Path,
    conn: sqlite3.Connection,
    batch_size: int = 25,
    stall_timeout_s: float = 95.0,
    sim_threshold: float = 0.84,
    enable_2b_escalation: bool = True,
    max_pages: int | None = None,
    force: bool = False,
) -> None:
    """Run a book in isolated worker subprocesses of `batch_size` pages with stall watchdog & auto-recovery."""
    bdir, pdf, _ = find_book(code)
    doc = pymupdf.open(pdf)
    total_pages = min(len(doc), max_pages) if max_pages else len(doc)
    doc.close()

    print(
        f"\n================ [SUPERVISOR] {code}: {bdir.name} ({total_pages}p, batch={batch_size}, stall_timeout={stall_timeout_s:.0f}s) ================",
        flush=True,
    )

    script = Path(__file__).resolve()
    retries: dict[int, int] = {}

    for start in range(1, total_pages + 1, batch_size):
        end = min(start + batch_size - 1, total_pages)
        while True:
            # Check remaining unfinished pages in [start, end]
            done_set = {
                r[0]
                for r in conn.execute(
                    "SELECT page_no FROM page_runs WHERE book_code=? AND page_no BETWEEN ? AND ? AND status IN ('done','timeout','failed')",
                    (code, start, end),
                ).fetchall()
            } if not force else set()
            pending = [p for p in range(start, end + 1) if p not in done_set]
            if not pending:
                break

            cmd = [
                sys.executable, str(script),
                "--books", code,
                "--out", str(out_root),
                "--sim-threshold", str(sim_threshold),
                "--worker-range", f"{pending[0]}-{end}",
            ]
            if not enable_2b_escalation:
                cmd.append("--no-2b")
            if max_pages is not None:
                cmd.extend(["--max-pages", str(max_pages)])
            if force:
                cmd.append("--force")
                force = False  # only force once per range

            proc = subprocess.Popen(cmd)
            last_count = len(done_set)
            last_progress = time.monotonic()
            stalled = False

            while proc.poll() is None:
                time.sleep(3.0)
                cur_count = conn.execute(
                    "SELECT COUNT(*) FROM page_runs WHERE book_code=? AND page_no BETWEEN ? AND ? AND status IN ('done','timeout','failed')",
                    (code, start, end),
                ).fetchone()[0]
                if cur_count > last_count:
                    last_count = cur_count
                    last_progress = time.monotonic()
                elif time.monotonic() - last_progress > stall_timeout_s:
                    stalled = True
                    next_p = next(
                        (
                            p for p in range(start, end + 1)
                            if not conn.execute(
                                "SELECT 1 FROM page_runs WHERE book_code=? AND page_no=? AND status IN ('done','timeout','failed')",
                                (code, p),
                            ).fetchone()
                        ),
                        pending[0],
                    )
                    print(
                        f"  !! [WATCHDOG] {code} worker stalled >{stall_timeout_s:.0f}s on page {next_p}; killing PID {proc.pid} and recovering...",
                        file=sys.stderr,
                        flush=True,
                    )
                    proc.kill()
                    proc.wait(timeout=10)
                    retries[next_p] = retries.get(next_p, 0) + 1
                    if retries[next_p] >= 2:
                        print(f"  !! [WATCHDOG] {code} page {next_p} stalled twice -> marking status='timeout' and skipping", file=sys.stderr, flush=True)
                        conn.execute(
                            """
                            INSERT INTO page_runs(book_code, page_no, status, error, updated_at)
                            VALUES (?, ?, 'timeout', 'worker stalled twice (>95s)', ?)
                            ON CONFLICT(book_code, page_no) DO UPDATE SET status='timeout', error=excluded.error, updated_at=excluded.updated_at
                            """,
                            (code, next_p, datetime.now(timezone.utc).isoformat()),
                        )
                        conn.commit()
                    break

            if not stalled and proc.returncode != 0:
                print(f"  !! [WATCHDOG] {code} worker exited code={proc.returncode} on {start}-{end}; retrying remaining pages...", file=sys.stderr, flush=True)
                next_p = pending[0]
                retries[next_p] = retries.get(next_p, 0) + 1
                if retries[next_p] >= 2:
                    conn.execute(
                        """
                        INSERT INTO page_runs(book_code, page_no, status, error, updated_at)
                        VALUES (?, ?, 'failed', ?, ?)
                        ON CONFLICT(book_code, page_no) DO UPDATE SET status='failed', error=excluded.error, updated_at=excluded.updated_at
                        """,
                        (code, next_p, f"worker crashed rc={proc.returncode}", datetime.now(timezone.utc).isoformat()),
                    )
                    conn.commit()

    # Finalize book (stitch document.md + write book_metrics.json + update aggregate summary)
    finalize_cmd = [
        sys.executable, str(script),
        "--books", code,
        "--out", str(out_root),
        "--finalize-only",
    ]
    if max_pages is not None:
        finalize_cmd.extend(["--max-pages", str(max_pages)])
    subprocess.run(finalize_cmd, check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Full-book Triple-Audit OCR runner & benchmark suite")
    ap.add_argument("--books", nargs="+", required=True, help="Book codes, e.g. EN02 RU05 RU07 EN03 RU06")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--sim-threshold", type=float, default=0.84, help="Escalate to V2-2B if classic vs 500m similarity < threshold")
    ap.add_argument("--no-2b", action="store_true", help="Disable V2-2B escalation (run classic + V2-500M only)")
    ap.add_argument("--max-pages", type=int, default=None, help="Optional cap for testing")
    ap.add_argument("--batch-size", type=int, default=25, help="Pages per isolated worker subprocess (prevents deadlocks/leaks)")
    ap.add_argument("--stall-timeout", type=float, default=95.0, help="Kill & recover worker if no page completes within N seconds")
    ap.add_argument("--worker-range", default=None, help="Internal: process only 1-based range lo-hi in this process")
    ap.add_argument("--finalize-only", action="store_true", help="Internal: stitch document.md & write book_metrics.json without OCR")
    ap.add_argument("--force", action="store_true", help="Reprocess already-completed pages")
    args = ap.parse_args()

    conn = init_db(args.out / "books_bench.sqlite")
    from aggregate_bench import aggregate

    try:
        if args.worker_range:
            lo, hi = (int(x) for x in args.worker_range.split("-", 1))
            eng_classic = DoclingEngine("classic")
            eng_500m = DoclingEngine("v2-500m")
            eng_2b_box: list[DoclingEngine | None] = [None]
            for code in args.books:
                run_book(
                    code=code.upper(),
                    out_root=args.out,
                    conn=conn,
                    eng_classic=eng_classic,
                    eng_500m=eng_500m,
                    eng_2b_box=eng_2b_box,
                    sim_threshold=args.sim_threshold,
                    enable_2b_escalation=not args.no_2b,
                    max_pages=args.max_pages,
                    page_range=(lo, hi),
                    finalize=False,
                    force=args.force,
                )
            conn.close()
            os._exit(0)  # prevent hang at interpreter shutdown if Docling's timeout left a non-daemon thread
        elif args.finalize_only:
            # Lightweight stitch + metrics without loading any ML models
            for code in args.books:
                run_book(
                    code=code.upper(),
                    out_root=args.out,
                    conn=conn,
                    eng_classic=None,  # type: ignore[arg-type]
                    eng_500m=None,  # type: ignore[arg-type]
                    eng_2b_box=[None],
                    max_pages=args.max_pages,
                    page_range=(0, -1),  # process 0 pages, just stitch & aggregate
                    finalize=True,
                )
                aggregate(args.out)
        else:
            for code in args.books:
                supervise_book(
                    code=code.upper(),
                    out_root=args.out,
                    conn=conn,
                    batch_size=args.batch_size,
                    stall_timeout_s=args.stall_timeout,
                    sim_threshold=args.sim_threshold,
                    enable_2b_escalation=not args.no_2b,
                    max_pages=args.max_pages,
                    force=args.force,
                )
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
