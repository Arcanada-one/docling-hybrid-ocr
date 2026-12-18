#!/usr/bin/env python3
"""Multi-engine Docling stand: Dual-Read (V2 + Classic Apple Vision / V1) -> Local LLM -> Deep Deterministic Audit.

Strategies:
  1. dual-audit (default — full diagram architecture, supercharged):
     - Reading 1 (--strong, e.g. v2-500m or v2-2b) + Reading 2 (--fast, e.g. classic / classic-ocr / v1-258m).
     - Runs deterministic cross-reading audit (page similarity, numeric diffs, table row diffs)
       + deterministic text/structure audit (mixed-script homoglyphs, garbled numbers, heading hierarchy,
       ragged tables, VLM loops, encoding artifacts).
     - Passes BOTH Reading 1 + Reading 2 into local LLM (Qwen3.6-35B-A3B on 127.0.0.1:8080) to cross-check
       and extract structured accounting fields + OCR disagreements.
     - Runs full deterministic accounting & banking checks (INN-10/12, KPP+region, OGRN/OGRNIP,
       CBR BIK+р/с+к/с checksums, row numbering, line math, Σ строк = итог, VAT 22/122 & standard rates,
       Russian amount-in-words == numeric total, dates).
     - Writes per-document audit_report.md/.json + multi-sheet Excel registry (.xlsx).

  2. cascade (fast-first for thousands of documents):
     - Runs --fast on all pages; escalates ONLY pages failing deterministic quality gates to --strong.
     - Stitches best pages + runs text/structure audit (and optional --extract).

  3. merge (two engines + page-level reconciliation):
     - Runs both --fast and --strong; confirms matching pages, reconciles conflicting pages (optionally
       with --reconcile-llm), logs all conflicts, and runs full text/structure audit.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from engine import MODES, DoclingEngine
from excel_export import export_to_excel
from llm_extract import DEFAULT_BASE_URL, DEFAULT_MODEL, OnDemandLlmServer, extract_fields, extract_fields_dual
from validators import validate_cross_readings, validate_document_text

SUPPORTED_EXTS = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}
NUM_RE = re.compile(r"\d+(?:[.,]\d+)?")
GARBLE_RE = re.compile(r"[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f]")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root] if root.suffix.lower() in SUPPORTED_EXTS else []
    return [
        p for p in sorted(root.rglob("*"))
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in SUPPORTED_EXTS
    ]


def init_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS hybrid_runs (
            sha256 TEXT NOT NULL,
            run_key TEXT NOT NULL,
            relpath TEXT NOT NULL,
            verdict TEXT NOT NULL,
            pages INTEGER,
            wall_s REAL,
            out_dir TEXT,
            error TEXT,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (sha256, run_key)
        )
        """
    )
    conn.commit()
    return conn


def _repetition_score(text: str) -> float:
    words = text.split()
    if len(words) < 30:
        return 0.0
    grams = [" ".join(words[i : i + 6]) for i in range(len(words) - 5)]
    top = Counter(grams).most_common(1)[0][1]
    return top / max(len(grams), 1)


def _table_health(text: str) -> tuple[int, bool]:
    rows = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("|") and ln.strip().endswith("|")]
    if not rows:
        return 0, False
    col_counts = [r.count("|") for r in rows]
    return len(rows), len(set(col_counts)) > 2


def assess_page(text: str, escalate_tables: bool = False) -> dict[str, Any]:
    stripped = text.strip()
    reasons: list[str] = []
    if len(stripped) < 40:
        reasons.append(f"very_short({len(stripped)} chars)")
    garble_n = len(GARBLE_RE.findall(stripped))
    if garble_n > 0:
        reasons.append(f"garbled_chars({garble_n})")
    rep = _repetition_score(stripped)
    if rep > 0.12:
        reasons.append(f"repetition_loop({rep:.2f})")
    table_rows, broken_table = _table_health(stripped)
    if broken_table:
        reasons.append("broken_markdown_table")
    if escalate_tables and table_rows >= 3:
        reasons.append(f"table_escalation({table_rows} rows)")
    if len(stripped) >= 40:
        density = sum(ch.isalnum() for ch in stripped) / len(stripped)
        if density < 0.45:
            reasons.append(f"low_alnum_density({density:.2f})")

    score = 100.0 - garble_n * 15.0 - rep * 200.0
    if broken_table:
        score -= 25.0
    if len(stripped) < 40:
        score -= 30.0
    score += min(len(NUM_RE.findall(stripped)), 50) * 0.2 + min(table_rows, 30) * 0.5
    return {
        "ok": len(reasons) == 0,
        "reasons": reasons,
        "chars": len(stripped),
        "numbers": len(NUM_RE.findall(stripped)),
        "table_rows": table_rows,
        "score": round(score, 2),
    }


def reconcile_with_llm(
    page_no: int,
    fast_mode: str,
    fast_text: str,
    strong_mode: str,
    strong_text: str,
    base_url: str,
    model: str,
) -> str:
    prompt = (
        f"У тебя два результата OCR одной и той же страницы #{page_no} документа от двух разных моделей.\n"
        "Объедини их в один наиболее точный текст в Markdown:\n"
        "- Сохраняй таблицы в Markdown и все числа, даты, ИНН, суммы без округлений и выдумывания.\n"
        "- Если одна модель исказила слово, пропустила строку или зациклилась — возьми чистый фрагмент из другой.\n"
        "- Верни ТОЛЬКО итоговый Markdown страницы без пояснений.\n\n"
        f"=== ВАРИАНТ A ({fast_mode}) ===\n{fast_text[:12000]}\n\n"
        f"=== ВАРИАНТ B ({strong_mode}) ===\n{strong_text[:12000]}\n"
    )
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 4096,
        "messages": [
            {"role": "system", "content": "Ты аккуратный редактор-сверщик OCR. Не выдумывай факты и не меняй цифры без опоры на один из вариантов."},
            {"role": "user", "content": prompt},
        ],
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"].strip()
    except urllib.error.URLError as exc:
        raise RuntimeError(f"LLM reconcile failed at {base_url}: {exc}") from exc


def run_cascade(
    fpath: Path,
    fast_eng: DoclingEngine,
    strong_eng: DoclingEngine,
    escalate_tables: bool = False,
    pages: list[int] | None = None,
) -> dict[str, Any]:
    r_fast = fast_eng.convert(fpath, pages=pages)
    fast_pages = r_fast["page_markdowns"]
    page_order = sorted(fast_pages.keys())

    flagged: list[int] = []
    assessments: dict[int, dict[str, Any]] = {}
    for pno in page_order:
        q = assess_page(fast_pages[pno], escalate_tables=escalate_tables)
        assessments[pno] = q
        if not q["ok"]:
            flagged.append(pno)

    strong_pages: dict[int, str] = {}
    strong_wall = 0.0
    strong_rss = 0.0
    if flagged:
        r_strong = strong_eng.convert(fpath, pages=flagged if fpath.suffix.lower() == ".pdf" else None)
        strong_pages = r_strong["page_markdowns"]
        strong_wall = r_strong["wall_s"]
        strong_rss = r_strong["peak_rss_mb"]

    final_pages: dict[int, str] = {}
    provenance: list[dict[str, Any]] = []
    for pno in page_order:
        if pno in strong_pages:
            q_strong = assess_page(strong_pages[pno])
            use_strong = q_strong["score"] >= assessments[pno]["score"]
            final_pages[pno] = strong_pages[pno] if use_strong else fast_pages[pno]
            provenance.append({
                "page": pno,
                "winner": strong_eng.mode if use_strong else f"{fast_eng.mode} (kept)",
                "escalated": True,
                "reasons": assessments[pno]["reasons"],
                "fast_score": assessments[pno]["score"],
                "strong_score": q_strong["score"],
            })
        else:
            final_pages[pno] = fast_pages[pno]
            provenance.append({
                "page": pno,
                "winner": fast_eng.mode,
                "escalated": False,
                "reasons": [],
                "fast_score": assessments[pno]["score"],
            })

    merged_md = "\n\n".join(final_pages[p] for p in page_order)
    total_wall = round(r_fast["wall_s"] + strong_wall, 3)
    return {
        "strategy": "cascade",
        "fast_mode": fast_eng.mode,
        "strong_mode": strong_eng.mode,
        "pages": len(page_order),
        "escalated_pages": flagged,
        "wall_s": total_wall,
        "sec_per_page": round(total_wall / max(len(page_order), 1), 3),
        "peak_rss_mb": round(max(r_fast["peak_rss_mb"], strong_rss), 1),
        "markdown": merged_md,
        "page_markdowns": final_pages,
        "read1_md": r_fast["markdown"],
        "read2_md": None,
        "provenance": provenance,
        "cross_validation": None,
        "text_validation": validate_document_text(merged_md, final_pages),
    }


def run_dual_or_merge(
    strategy: str,
    fpath: Path,
    fast_eng: DoclingEngine,
    strong_eng: DoclingEngine,
    agree_threshold: float = 0.96,
    reconcile_llm: bool = False,
    llm_url: str = DEFAULT_BASE_URL,
    llm_model: str = DEFAULT_MODEL,
    pages: list[int] | None = None,
) -> dict[str, Any]:
    # Reading 1 = strong (Docling V2), Reading 2 = fast (Classic Apple Vision / V1)
    r_strong = strong_eng.convert(fpath, pages=pages)
    r_fast = fast_eng.convert(fpath, pages=pages)

    strong_pages = r_strong["page_markdowns"]
    fast_pages = r_fast["page_markdowns"]
    page_order = sorted(set(strong_pages.keys()) | set(fast_pages.keys()))

    cross = validate_cross_readings(strong_eng.mode, strong_pages, fast_eng.mode, fast_pages)

    final_pages: dict[int, str] = {}
    provenance: list[dict[str, Any]] = []
    for pno in page_order:
        t_strong = strong_pages.get(pno, "")
        t_fast = fast_pages.get(pno, "")
        sim = difflib.SequenceMatcher(None, " ".join(t_strong.split()), " ".join(t_fast.split()), autojunk=False).ratio()
        nums_diff = sorted(set(NUM_RE.findall(t_strong)) ^ set(NUM_RE.findall(t_fast)))
        q_strong = assess_page(t_strong)
        q_fast = assess_page(t_fast)

        if sim >= agree_threshold and not nums_diff:
            winner = strong_eng.mode if q_strong["score"] >= q_fast["score"] else fast_eng.mode
            final_pages[pno] = t_strong if winner == strong_eng.mode else t_fast
            provenance.append({"page": pno, "status": "CONFIRMED", "winner": winner, "similarity": round(sim, 4)})
        else:
            if reconcile_llm:
                final_pages[pno] = reconcile_with_llm(
                    pno, strong_eng.mode, t_strong, fast_eng.mode, t_fast, llm_url, llm_model
                )
                winner = f"llm_merged({strong_eng.mode}+{fast_eng.mode})"
            else:
                winner = strong_eng.mode if q_strong["score"] >= q_fast["score"] else fast_eng.mode
                final_pages[pno] = t_strong if winner == strong_eng.mode else t_fast
            provenance.append({
                "page": pno,
                "status": "CONFLICT_RESOLVED",
                "winner": winner,
                "similarity": round(sim, 4),
                "numbers_diff": nums_diff[:20],
            })

    merged_md = "\n\n".join(final_pages[p] for p in page_order)
    total_wall = round(r_strong["wall_s"] + r_fast["wall_s"], 3)
    return {
        "strategy": strategy,
        "read1_mode": strong_eng.mode,
        "read2_mode": fast_eng.mode,
        "read1_wall_s": r_strong["wall_s"],
        "read2_wall_s": r_fast["wall_s"],
        "pages": len(page_order),
        "confirmed_pages": sum(1 for p in provenance if p.get("status") == "CONFIRMED"),
        "conflict_pages": sum(1 for p in provenance if p.get("status") != "CONFIRMED"),
        "wall_s": total_wall,
        "sec_per_page": round(total_wall / max(len(page_order), 1), 3),
        "peak_rss_mb": round(max(r_strong["peak_rss_mb"], r_fast["peak_rss_mb"]), 1),
        "markdown": merged_md,
        "page_markdowns": final_pages,
        "read1_md": r_strong["markdown"],
        "read2_md": r_fast["markdown"],
        "provenance": provenance,
        "cross_validation": cross,
        "text_validation": validate_document_text(merged_md, final_pages),
    }


def render_audit_md(rel: str, res: dict[str, Any], ext: dict[str, Any] | None) -> str:
    txt_v = res.get("text_validation") or {}
    cross_v = res.get("cross_validation") or {}
    acc_v = (ext or {}).get("validation") or {}
    rec = (ext or {}).get("record") or {}

    all_issues = (
        [("Бухгалтерия", i) for i in (acc_v.get("issues") or [])]
        + [("Структура / OCR", i) for i in (txt_v.get("issues") or [])]
        + [("Сверка чтений", i) for i in (cross_v.get("issues") or [])]
    )
    err_n = sum(1 for _, i in all_issues if i.get("severity") == "error")
    warn_n = sum(1 for _, i in all_issues if i.get("severity") == "warning")
    verdict = "PASS" if (err_n == 0 and warn_n == 0) else ("REVIEW" if err_n == 0 else "FAIL")

    lines = [
        f"# Аудит документа: `{rel}` — **{verdict}**",
        "",
        f"- **Стратегия:** `{res['strategy']}` | **Страниц:** {res['pages']} | **Время:** {res['wall_s']} с ({res['sec_per_page']} с/стр) | **Пик RAM:** {res['peak_rss_mb']} МБ",
    ]
    if cross_v:
        lines.append(
            f"- **Двойное чтение:** `{cross_v['mode_a']}` ({res.get('read1_wall_s')} с) vs `{cross_v['mode_b']}` ({res.get('read2_wall_s')} с) — среднее сходство **{cross_v['avg_similarity']:.3f}**, расхождений: {cross_v['disagreement_count']}"
        )
    lines.append(f"- **Итого замечаний:** ошибок **{err_n}**, предупреждений **{warn_n}**")
    lines.append("")

    if all_issues:
        lines.extend([
            "## Найденные проблемы",
            "",
            "| Слой | Уровень | Код | Поле | Описание |",
            "|---|---|---|---|---|",
        ])
        for layer, iss in all_issues:
            lines.append(f"| {layer} | `{iss['severity']}` | `{iss['code']}` | `{iss['field']}` | {iss['message']} |")
        lines.append("")

    passed = (acc_v.get("checks_passed") or []) + (txt_v.get("checks_passed") or [])
    if passed:
        lines.append("## Пройденные детерминированные проверки")
        lines.append("")
        for p in passed:
            lines.append(f"- ✅ {p}")
        lines.append("")

    if rec:
        lines.extend([
            "## Извлечённые реквизиты (Dual-Read LLM)",
            "",
            f"- Тип: `{rec.get('doc_type')}` | № `{rec.get('doc_number')}` | Дата: `{rec.get('doc_date')}`",
            f"- Поставщик: {rec.get('supplier_name')} (ИНН `{rec.get('supplier_inn')}`, КПП `{rec.get('supplier_kpp')}`, БИК `{rec.get('supplier_bik')}`, р/с `{rec.get('supplier_account')}`)",
            f"- Покупатель: {rec.get('customer_name')} (ИНН `{rec.get('customer_inn')}`)",
            f"- Строк: {len(rec.get('items') or [])} | Сумма строк: `{acc_v.get('computed_lines_sum')}` | НДС: `{rec.get('vat')}` (ставка `{acc_v.get('matched_vat_rate') or rec.get('vat_rate')}`%) | Итого: `{rec.get('total')}` | Прописью: `{acc_v.get('parsed_amount_in_words')}`",
            "",
        ])
        dis = rec.get("ocr_disagreements") or []
        if dis:
            lines.extend([
                "## Расхождения между Чтением 1 и Чтением 2 (зафиксированы LLM)",
                "",
                "| Поле | Чтение 1 | Чтение 2 | Выбрано | Причина |",
                "|---|---|---|---|---|",
            ])
            for d in dis:
                lines.append(f"| `{d.get('field')}` | {d.get('read1')} | {d.get('read2')} | {d.get('chosen')} | {d.get('reason')} |")
            lines.append("")

    return "\n".join(lines)


def parse_pages(spec: str | None) -> list[int] | None:
    if not spec:
        return None
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-engine Docling + Dual-Read LLM + Deep Deterministic Audit Stand")
    ap.add_argument("--input", type=Path, default=Path(__file__).resolve().parent / "inbox")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "out" / "hybrid")
    ap.add_argument("--strategy", choices=("dual-audit", "cascade", "merge"), default="dual-audit")
    ap.add_argument("--strong", choices=MODES, default="v2-500m", help="Reading 1 (VLM: v2-500m or v2-2b)")
    ap.add_argument("--fast", choices=MODES, default="classic", help="Reading 2 (independent engine: classic, classic-ocr, v1-258m)")
    ap.add_argument("--pages", default=None, help="Optional 1-based page slice, e.g. 1-3 or 40,41,42")
    ap.add_argument("--escalate-tables", action="store_true", help="In cascade mode, escalate pages with >=3 table rows to --strong")
    ap.add_argument("--reconcile-llm", action="store_true", help="In merge/dual-audit, also merge conflicting page text via local LLM")
    ap.add_argument("--extract", action="store_true", help="Run local LLM extraction + accounting checks + Excel export (auto-on for dual-audit)")
    ap.add_argument("--no-extract", action="store_true", help="Skip LLM accounting extraction even in dual-audit (text/structure/cross-read checks still run)")
    ap.add_argument("--force", action="store_true", help="Reprocess even if cached in state.sqlite")
    ap.add_argument("--watch", action="store_true", help="Keep watching --input directory for new files")
    ap.add_argument("--poll-seconds", type=float, default=5.0)
    ap.add_argument("--llm-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--llm-model", default=DEFAULT_MODEL)
    args = ap.parse_args()

    do_extract = (args.strategy == "dual-audit" and not args.no_extract) or args.extract
    run_key = f"{args.strategy}_{args.strong}_{args.fast}_{'ext' if do_extract else 'noext'}"
    conn = init_db(args.out / "state.sqlite")
    strong_eng = DoclingEngine(args.strong)
    fast_eng = DoclingEngine(args.fast)
    page_list = parse_pages(args.pages)
    needs_llm = do_extract or args.reconcile_llm
    llm_ctx = OnDemandLlmServer(args.llm_url, args.llm_model) if needs_llm else None
    active_llm_url = args.llm_url

    try:
        if llm_ctx is not None:
            active_llm_url = llm_ctx.__enter__()
        while True:
            files = discover_files(args.input)
            excel_entries: list[dict[str, Any]] = []

            for idx, fpath in enumerate(files, 1):
                rel = str(fpath.relative_to(args.input)) if args.input.is_dir() else fpath.name
                digest = sha256_file(fpath)
                doc_out = args.out / run_key / f"{fpath.stem[:48]}_{digest[:8]}"

                row = conn.execute(
                    "SELECT verdict, out_dir FROM hybrid_runs WHERE sha256=? AND run_key=?",
                    (digest, run_key),
                ).fetchone()
                if row and not args.force and (doc_out / "audit_report.json").exists():
                    saved = json.loads((doc_out / "audit_report.json").read_text(encoding="utf-8"))
                    if do_extract and saved.get("extraction"):
                        excel_entries.append({
                            "file": rel,
                            **saved["extraction"],
                            "text_validation": saved.get("text_validation"),
                            "cross_validation": saved.get("cross_validation"),
                            "metrics": saved.get("metrics"),
                        })
                    continue

                print(f"[{idx}/{len(files)}] {args.strategy} ({args.strong} + {args.fast}) -> {rel} ...", flush=True)
                try:
                    if args.strategy == "cascade":
                        res = run_cascade(fpath, fast_eng, strong_eng, escalate_tables=args.escalate_tables, pages=page_list)
                    else:
                        res = run_dual_or_merge(
                            args.strategy, fpath, fast_eng, strong_eng,
                            reconcile_llm=args.reconcile_llm, llm_url=active_llm_url, llm_model=args.llm_model,
                            pages=page_list,
                        )

                    doc_out.mkdir(parents=True, exist_ok=True)
                    (doc_out / "document.md").write_text(res["markdown"], encoding="utf-8")
                    if res.get("read1_md") is not None:
                        (doc_out / f"read1_{res.get('read1_mode', args.strong)}.md").write_text(res["read1_md"], encoding="utf-8")
                    if res.get("read2_md") is not None:
                        (doc_out / f"read2_{res.get('read2_mode', args.fast)}.md").write_text(res["read2_md"], encoding="utf-8")
                    pages_dir = doc_out / "pages"
                    pages_dir.mkdir(exist_ok=True)
                    for pno, pmd in sorted(res["page_markdowns"].items()):
                        (pages_dir / f"p{pno:04d}.md").write_text(pmd, encoding="utf-8")

                    ext = None
                    if do_extract:
                        if res.get("read2_md") is not None:
                            ext = extract_fields_dual(
                                res.get("read1_mode", args.strong), res["read1_md"],
                                res.get("read2_mode", args.fast), res["read2_md"],
                                base_url=active_llm_url, model=args.llm_model,
                            )
                        else:
                            ext = extract_fields(res["markdown"], base_url=active_llm_url, model=args.llm_model)

                    txt_v = res.get("text_validation") or {}
                    cross_v = res.get("cross_validation") or {}
                    acc_v = (ext or {}).get("validation") or {}
                    err_n = acc_v.get("error_count", 0) + txt_v.get("error_count", 0)
                    warn_n = acc_v.get("warning_count", 0) + txt_v.get("warning_count", 0) + cross_v.get("disagreement_count", 0)
                    verdict = "PASS" if (err_n == 0 and warn_n == 0) else ("REVIEW" if err_n == 0 else "FAIL")

                    metrics = {k: res[k] for k in ("strategy", "pages", "wall_s", "sec_per_page", "peak_rss_mb") if k in res}
                    audit_json = {
                        "file": rel,
                        "sha256": digest,
                        "verdict": verdict,
                        "error_count": err_n,
                        "warning_count": warn_n,
                        "metrics": metrics,
                        "provenance": res.get("provenance"),
                        "text_validation": txt_v,
                        "cross_validation": cross_v,
                        "extraction": ext,
                    }
                    (doc_out / "audit_report.json").write_text(json.dumps(audit_json, ensure_ascii=False, indent=2), encoding="utf-8")
                    (doc_out / "audit_report.md").write_text(render_audit_md(rel, res, ext), encoding="utf-8")

                    print(
                        f"    -> {verdict} (errors={err_n}, warns={warn_n}) | "
                        f"{res['pages']}p in {res['wall_s']:.2f}s, RSS={res['peak_rss_mb']:.0f}MB"
                        + (f" | sim={cross_v['avg_similarity']:.3f}" if cross_v else ""),
                        flush=True,
                    )

                    conn.execute(
                        """
                        INSERT INTO hybrid_runs(sha256, run_key, relpath, verdict, pages, wall_s, out_dir, error, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?)
                        ON CONFLICT(sha256, run_key) DO UPDATE SET
                            relpath=excluded.relpath, verdict=excluded.verdict, pages=excluded.pages,
                            wall_s=excluded.wall_s, out_dir=excluded.out_dir, error=NULL, updated_at=excluded.updated_at
                        """,
                        (digest, run_key, rel, verdict, res["pages"], res["wall_s"], str(doc_out), datetime.now(timezone.utc).isoformat()),
                    )
                    conn.commit()

                    if do_extract and ext:
                        excel_entries.append({
                            "file": rel,
                            **ext,
                            "text_validation": txt_v,
                            "cross_validation": cross_v,
                            "metrics": metrics,
                        })
                except Exception as exc:
                    print(f"    !! FAILED {rel}: {exc}", file=sys.stderr, flush=True)
                    conn.execute(
                        """
                        INSERT INTO hybrid_runs(sha256, run_key, relpath, verdict, out_dir, error, updated_at)
                        VALUES (?, ?, ?, 'ERROR', ?, ?, ?)
                        ON CONFLICT(sha256, run_key) DO UPDATE SET
                            verdict='ERROR', error=excluded.error, updated_at=excluded.updated_at
                        """,
                        (digest, run_key, rel, str(doc_out), str(exc)[:2000], datetime.now(timezone.utc).isoformat()),
                    )
                    conn.commit()

            if do_extract and excel_entries:
                xlsx = export_to_excel(excel_entries, args.out / f"registry_{run_key}.xlsx")
                print(f"Excel audit registry written: {xlsx}", flush=True)

            if not args.watch:
                break
            time.sleep(args.poll_seconds)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        if llm_ctx is not None:
            llm_ctx.close()
        strong_eng.close()
        fast_eng.close()
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
