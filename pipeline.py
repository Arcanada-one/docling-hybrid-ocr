#!/usr/bin/env python3
"""Batch & watch pipeline for IBM Granite Docling V2 (MLX on Apple Silicon).

Supports thousands of documents with SHA-256 deduplication, SQLite resume state,
per-document Markdown + JSON + timing/memory metrics, and optional local LLM
field extraction + Russian INN/arithmetic validation + Excel (.xlsx) export.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from engine import MODES, DoclingEngine
from excel_export import export_to_excel
from llm_extract import DEFAULT_BASE_URL, DEFAULT_MODEL, OnDemandLlmServer, extract_fields

SUPPORTED_EXTS = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def init_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS documents (
            sha256 TEXT NOT NULL,
            mode TEXT NOT NULL,
            relpath TEXT NOT NULL,
            status TEXT NOT NULL,
            pages INTEGER,
            wall_s REAL,
            peak_rss_mb REAL,
            out_dir TEXT,
            error TEXT,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (sha256, mode)
        )
        """
    )
    conn.commit()
    return conn


def discover_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root] if root.suffix.lower() in SUPPORTED_EXTS else []
    files = [
        p for p in sorted(root.rglob("*"))
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in SUPPORTED_EXTS
    ]
    return files


def process_once(
    input_path: Path,
    out_root: Path,
    mode: str,
    engine: DoclingEngine,
    conn: sqlite3.Connection,
    force: bool = False,
    extract: bool = False,
    llm_url: str = DEFAULT_BASE_URL,
    llm_model: str = DEFAULT_MODEL,
    limit: int | None = None,
) -> dict[str, int]:
    files = discover_files(input_path)
    if limit is not None:
        files = files[:limit]

    stats = {"total": len(files), "done": 0, "skipped": 0, "failed": 0}
    excel_entries: list[dict] = []

    for idx, fpath in enumerate(files, 1):
        rel = str(fpath.relative_to(input_path)) if input_path.is_dir() else fpath.name
        digest = sha256_file(fpath)
        row = conn.execute(
            "SELECT status, out_dir FROM documents WHERE sha256 = ? AND mode = ?",
            (digest, mode),
        ).fetchone()

        doc_out = out_root / "docs" / mode / f"{fpath.stem[:48]}_{digest[:8]}"
        if row and row[0] == "done" and not force and (doc_out / "document.md").exists():
            stats["skipped"] += 1
            if extract:
                ext_file = doc_out / "extracted.json"
                if ext_file.exists():
                    ext = json.loads(ext_file.read_text(encoding="utf-8"))
                    met = json.loads((doc_out / "metrics.json").read_text(encoding="utf-8"))
                    excel_entries.append({"file": rel, **ext, "metrics": met})
            continue

        print(f"[{idx}/{len(files)}] {mode} -> {rel} ...", flush=True)
        try:
            res = engine.convert(fpath)
            doc_out.mkdir(parents=True, exist_ok=True)
            (doc_out / "document.md").write_text(res["markdown"], encoding="utf-8")
            (doc_out / "document.json").write_text(
                json.dumps(res["doc_dict"], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            metrics = {
                "file": rel,
                "sha256": digest,
                "mode": mode,
                "pages": res["pages"],
                "wall_s": res["wall_s"],
                "sec_per_page": res["sec_per_page"],
                "peak_rss_mb": res["peak_rss_mb"],
                "chars": len(res["markdown"]),
                "page_texts_count": len(res["page_markdowns"]),
            }
            (doc_out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
            if res["page_markdowns"]:
                pages_dir = doc_out / "pages"
                pages_dir.mkdir(exist_ok=True)
                for pno, pmd in sorted(res["page_markdowns"].items()):
                    (pages_dir / f"p{pno:04d}.md").write_text(pmd, encoding="utf-8")

            if extract:
                ext = extract_fields(res["markdown"], base_url=llm_url, model=llm_model)
                (doc_out / "extracted.json").write_text(json.dumps(ext, ensure_ascii=False, indent=2), encoding="utf-8")
                excel_entries.append({"file": rel, **ext, "metrics": metrics})
                val = ext["validation"]
                flag = "OK" if val["ok"] else f"ERRORS={val['error_count']}"
                print(f"    -> {res['pages']}p in {res['wall_s']:.2f}s ({res['sec_per_page']:.2f}s/p), RSS {res['peak_rss_mb']:.0f}MB | extract: {flag}", flush=True)
            else:
                print(f"    -> {res['pages']}p in {res['wall_s']:.2f}s ({res['sec_per_page']:.2f}s/p), RSS {res['peak_rss_mb']:.0f}MB", flush=True)

            conn.execute(
                """
                INSERT INTO documents(sha256, mode, relpath, status, pages, wall_s, peak_rss_mb, out_dir, error, updated_at)
                VALUES (?, ?, ?, 'done', ?, ?, ?, ?, NULL, ?)
                ON CONFLICT(sha256, mode) DO UPDATE SET
                    relpath=excluded.relpath, status='done', pages=excluded.pages,
                    wall_s=excluded.wall_s, peak_rss_mb=excluded.peak_rss_mb,
                    out_dir=excluded.out_dir, error=NULL, updated_at=excluded.updated_at
                """,
                (digest, mode, rel, res["pages"], res["wall_s"], res["peak_rss_mb"], str(doc_out), datetime.now(timezone.utc).isoformat()),
            )
            conn.commit()
            stats["done"] += 1
        except Exception as exc:
            print(f"    !! FAILED {rel}: {exc}", file=sys.stderr, flush=True)
            conn.execute(
                """
                INSERT INTO documents(sha256, mode, relpath, status, out_dir, error, updated_at)
                VALUES (?, ?, ?, 'failed', ?, ?, ?)
                ON CONFLICT(sha256, mode) DO UPDATE SET
                    relpath=excluded.relpath, status='failed', error=excluded.error, updated_at=excluded.updated_at
                """,
                (digest, mode, rel, str(doc_out), str(exc)[:2000], datetime.now(timezone.utc).isoformat()),
            )
            conn.commit()
            stats["failed"] += 1

    if extract and excel_entries:
        xlsx = export_to_excel(excel_entries, out_root / f"registry_{mode}.xlsx")
        print(f"Excel registry written: {xlsx}", flush=True)

    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description="Granite Docling V2 batch & watch pipeline")
    ap.add_argument("--input", type=Path, default=Path(__file__).resolve().parent / "inbox", help="Input file or directory")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "out", help="Output directory")
    ap.add_argument("--mode", choices=MODES, default="v2-500m", help="OCR mode: v2-500m, v2-2b, or classic")
    ap.add_argument("--extract", action="store_true", help="Run local LLM field extraction + INN/math validation + Excel export")
    ap.add_argument("--llm-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--llm-model", default=DEFAULT_MODEL)
    ap.add_argument("--force", action="store_true", help="Reprocess files even if already in state.sqlite")
    ap.add_argument("--limit", type=int, default=None, help="Process at most N files")
    ap.add_argument("--watch", action="store_true", help="Keep watching --input directory for new files")
    ap.add_argument("--poll-seconds", type=float, default=5.0)
    args = ap.parse_args()

    conn = init_db(args.out / "state.sqlite")
    engine = DoclingEngine(args.mode)
    llm_ctx = OnDemandLlmServer(args.llm_url, args.llm_model) if args.extract else None
    active_llm_url = args.llm_url

    try:
        if llm_ctx is not None:
            active_llm_url = llm_ctx.__enter__()
        while True:
            stats = process_once(
                args.input, args.out, args.mode, engine, conn,
                force=args.force, extract=args.extract,
                llm_url=active_llm_url, llm_model=args.llm_model, limit=args.limit,
            )
            if not args.watch:
                print(f"Summary ({args.mode}): {json.dumps(stats)}")
                break
            time.sleep(args.poll_seconds)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        if llm_ctx is not None:
            llm_ctx.close()
        engine.close()
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
