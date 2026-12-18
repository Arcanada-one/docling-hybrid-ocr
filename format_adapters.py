#!/usr/bin/env python3
"""Safe, non-executing format adapters for the Archivers corpus (M05 & M06).

Every adapter returns a normalized dict:
{
  "status": "ok" | "needs_pdf_ocr" | "adapter_required",
  "reason": str | None,
  "document_md": str | None,
  "units_expected": int,
  "units_seen": int,
  "units": [{"unit_id": str, "title": str, "text": str, "anchor": <KC Anchor dict>}],
  "expanded_members": list[dict],
  "converted_pdf_path": str | None,   # for scanned DjVu -> PDF handoff
  "checks": list[dict],
  "tool": str,
}
"""
from __future__ import annotations

import hashlib
import json
import os
import posixpath
import re
import shutil
import struct
import subprocess
import tarfile
import tempfile
import unicodedata
import urllib.parse
import warnings
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import openpyxl
from bs4 import BeautifulSoup, NavigableString, Tag, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

from kc_exporter import make_kc_id, sha256_bytes

MAX_ARCHIVE_FILES = 10000
MAX_ARCHIVE_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB
MAX_SINGLE_MEMBER_BYTES = 64 * 1024 * 1024  # 64 MiB

TEXT_EXTS = {".md", ".markdown", ".txt", ".rst", ".tex", ".sty", ".cls", ".bib", ".html", ".htm", ".xml", ".json", ".yaml", ".yml", ".tsv", ".csv", ".c", ".h", ".cpp", ".hpp", ".py"}


def _decode_bytes(data: bytes) -> tuple[str, str]:
    for enc in ("utf-8-sig", "utf-8", "cp1251", "gb18030", "shift_jis", "latin-1"):
        try:
            return data.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace"), "utf-8-replace"


def _sec_anchor(rep_id: str, src_sha: str, sec_id: str, blk_id: str) -> dict[str, Any]:
    return {
        "kind": "section_block",
        "representation_id": rep_id,
        "source_sha256": src_sha,
        "section_id": make_kc_id(sec_id),
        "block_id": make_kc_id(blk_id),
    }


def _split_markdown_sections(text: str, rep_id: str, src_sha: str, prefix: str = "sec") -> list[dict[str, Any]]:
    lines = text.splitlines()
    units: list[dict[str, Any]] = []
    cur_title = "Document"
    cur_lines: list[str] = []
    sec_idx = 0

    def flush() -> None:
        nonlocal sec_idx
        body = "\n".join(cur_lines).strip()
        if not body:
            return
        sec_idx += 1
        sid = f"{prefix}{sec_idx:04d}"
        units.append({
            "unit_id": sid,
            "title": cur_title[:160],
            "text": body,
            "anchor": _sec_anchor(rep_id, src_sha, sid, "b0001"),
        })

    for ln in lines:
        m = re.match(r"^(#{1,6})\s+(.+?)\s*$", ln)
        if m:
            flush()
            cur_title = m.group(2).strip()
            cur_lines = [ln]
        else:
            cur_lines.append(ln)
    flush()

    if not units and text.strip():
        units.append({
            "unit_id": f"{prefix}0001",
            "title": "Document",
            "text": text.strip(),
            "anchor": _sec_anchor(rep_id, src_sha, f"{prefix}0001", "b0001"),
        })
    return units


# ------------------------------------------------------------------ TXT / MD


def adapt_text_or_md(path: Path, rep_id: str, src_sha: str) -> dict[str, Any]:
    raw = path.read_bytes()
    text, enc = _decode_bytes(raw)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # For plain RFC/txt files without '#' headings, also split into numbered chunks by blank-line groups (~3500 chars)
    if path.suffix.lower() == ".md":
        units = _split_markdown_sections(text, rep_id, src_sha)
    else:
        paras = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
        units = []
        buf: list[str] = []
        buf_len = 0
        sec_idx = 0
        for p in paras:
            if buf and buf_len + len(p) > 3500:
                sec_idx += 1
                sid = f"sec{sec_idx:04d}"
                chunk = "\n\n".join(buf)
                units.append({
                    "unit_id": sid,
                    "title": buf[0].splitlines()[0][:120],
                    "text": chunk,
                    "anchor": _sec_anchor(rep_id, src_sha, sid, "b0001"),
                })
                buf, buf_len = [], 0
            buf.append(p)
            buf_len += len(p) + 2
        if buf:
            sec_idx += 1
            sid = f"sec{sec_idx:04d}"
            chunk = "\n\n".join(buf)
            units.append({
                "unit_id": sid,
                "title": buf[0].splitlines()[0][:120],
                "text": chunk,
                "anchor": _sec_anchor(rep_id, src_sha, sid, "b0001"),
            })
    md_parts = [f'<a id="{u["unit_id"]}"></a>\n\n{u["text"]}' for u in units]
    doc_md = "\n\n".join(md_parts).strip() + "\n"
    return {
        "status": "ok",
        "reason": None,
        "document_md": doc_md,
        "units_expected": max(1, len(units)),
        "units_seen": len(units),
        "units": units,
        "expanded_members": [],
        "converted_pdf_path": None,
        "checks": [
            {"check_id": "encoding", "result": "pass", "method": "direct charset decode without OCR", "detail": f"decoded as {enc} ({len(text)} chars)"},
            {"check_id": "coverage", "result": "pass" if units else "fail", "method": "non-empty sections extracted", "detail": f"{len(units)} sections"},
        ],
        "tool": "docling-v2-adapter-text",
    }


# ------------------------------------------------------------------ HTML


def _html_table_to_md(tbl: Tag) -> str:
    rows = []
    for tr in tbl.find_all("tr"):
        cells = [re.sub(r"\s+", " ", c.get_text(" ", strip=True)).replace("|", "\\|") for c in tr.find_all(["th", "td"])]
        if any(cells):
            rows.append(cells)
    if not rows:
        return ""
    ncol = max(len(r) for r in rows)
    norm = [r + [""] * (ncol - len(r)) for r in rows]
    out = [
        "| " + " | ".join(norm[0]) + " |",
        "| " + " | ".join(["---"] * ncol) + " |",
    ]
    for r in norm[1:]:
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out)


def _html_to_markdown(html_bytes: bytes) -> tuple[str, str]:
    text, enc = _decode_bytes(html_bytes)
    soup = BeautifulSoup(text, "lxml")
    for tag in soup(["script", "style", "noscript", "svg", "iframe", "form"]):
        tag.decompose()
    root = soup.find("main") or soup.find("article") or soup.body or soup

    blocks: list[str] = []
    seen_tables: set[int] = set()
    for el in root.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "pre", "table", "ul", "ol", "blockquote", "dl"]):
        # Skip elements nested inside an already-handled table/pre/blockquote/list
        if any(parent.name in ("table", "pre", "ul", "ol", "blockquote", "dl") for parent in el.parents if parent is not root):
            continue
        name = el.name.lower()
        if name.startswith("h") and len(name) == 2 and name[1].isdigit():
            lvl = int(name[1])
            t = re.sub(r"\s+", " ", el.get_text(" ", strip=True))
            if t:
                blocks.append(f"{'#' * lvl} {t}")
        elif name == "pre":
            code = el.get_text("\n", strip=False).strip("\n")
            if code.strip():
                blocks.append(f"```\n{code}\n```")
        elif name == "table":
            if id(el) not in seen_tables:
                seen_tables.add(id(el))
                tmd = _html_table_to_md(el)
                if tmd:
                    blocks.append(tmd)
        elif name in ("ul", "ol"):
            items = []
            for idx, li in enumerate(el.find_all("li", recursive=False), 1):
                t = re.sub(r"\s+", " ", li.get_text(" ", strip=True))
                if t:
                    bullet = f"{idx}." if name == "ol" else "-"
                    items.append(f"{bullet} {t}")
            if items:
                blocks.append("\n".join(items))
        elif name == "blockquote":
            t = re.sub(r"\s+", " ", el.get_text(" ", strip=True))
            if t:
                blocks.append(f"> {t}")
        elif name == "dl":
            pairs = []
            for child in el.find_all(["dt", "dd"], recursive=False):
                t = re.sub(r"\s+", " ", child.get_text(" ", strip=True))
                if t:
                    pairs.append(f"**{t}**" if child.name == "dt" else f": {t}")
            if pairs:
                blocks.append("\n".join(pairs))
        else:
            t = re.sub(r"\s+", " ", el.get_text(" ", strip=True))
            if t:
                blocks.append(t)

    if not blocks:
        fallback = re.sub(r"\n{3,}", "\n\n", root.get_text("\n", strip=True))
        if fallback.strip():
            blocks.append(fallback.strip())
    return "\n\n".join(blocks).strip(), enc


def adapt_html(path: Path, rep_id: str, src_sha: str) -> dict[str, Any]:
    md, enc = _html_to_markdown(path.read_bytes())
    units = _split_markdown_sections(md, rep_id, src_sha)
    doc_md = "\n\n".join(f'<a id="{u["unit_id"]}"></a>\n\n{u["text"]}' for u in units).strip() + "\n"
    return {
        "status": "ok",
        "reason": None,
        "document_md": doc_md,
        "units_expected": max(1, len(units)),
        "units_seen": len(units),
        "units": units,
        "expanded_members": [],
        "converted_pdf_path": None,
        "checks": [
            {"check_id": "dom_extract", "result": "pass" if md else "fail", "method": "BeautifulSoup DOM extraction (scripts stripped, no network)", "detail": f"enc={enc}, {len(md)} chars, {len(units)} sections"},
        ],
        "tool": "docling-v2-adapter-html",
    }


# ------------------------------------------------------------------ EPUB (OPF spine order!)


def _safe_relpath_for_kc(p: str) -> str:
    s = p.lstrip("/").replace("\\", "/")
    s = re.sub(r"[^A-Za-z0-9._/-]+", "_", s)
    s = re.sub(r"\.\.+", "_", s)
    return s[:200] or "spine_item.xhtml"


def adapt_epub(path: Path, rep_id: str, src_sha: str) -> dict[str, Any]:
    units: list[dict[str, Any]] = []
    md_parts: list[str] = []
    spine_count = 0
    with zipfile.ZipFile(path, "r") as zf:
        names = set(zf.namelist())
        if "META-INF/container.xml" not in names:
            return {"status": "adapter_required", "reason": "EPUB missing META-INF/container.xml", "document_md": None, "units_expected": 0, "units_seen": 0, "units": [], "expanded_members": [], "converted_pdf_path": None, "checks": [], "tool": "docling-v2-adapter-epub"}
        cont = ET.fromstring(zf.read("META-INF/container.xml"))
        rootfile_el = cont.find(".//{*}rootfile")
        if rootfile_el is None or "full-path" not in rootfile_el.attrib:
            return {"status": "adapter_required", "reason": "EPUB container.xml has no rootfile", "document_md": None, "units_expected": 0, "units_seen": 0, "units": [], "expanded_members": [], "converted_pdf_path": None, "checks": [], "tool": "docling-v2-adapter-epub"}
        opf_path = rootfile_el.attrib["full-path"]
        opf_dir = posixpath.dirname(opf_path)
        opf = ET.fromstring(zf.read(opf_path))

        manifest_map: dict[str, str] = {}
        for item in opf.findall(".//{*}manifest/{*}item"):
            iid = item.attrib.get("id")
            href = item.attrib.get("href")
            if iid and href:
                href_dec = urllib.parse.unquote(href)
                full = posixpath.normpath(posixpath.join(opf_dir, href_dec)) if opf_dir else posixpath.normpath(href_dec)
                manifest_map[iid] = full

        spine_items: list[str] = []
        for itemref in opf.findall(".//{*}spine/{*}itemref"):
            idref = itemref.attrib.get("idref")
            if idref and idref in manifest_map:
                spine_items.append(manifest_map[idref])
        spine_count = len(spine_items)

        for idx, member in enumerate(spine_items, 1):
            if member not in names:
                continue
            item_md, _ = _html_to_markdown(zf.read(member))
            if not item_md.strip():
                continue
            uid = f"sp{idx:04d}"
            first_line = item_md.splitlines()[0].lstrip("# ").strip()[:160]
            anchor = {
                "kind": "spine_offset",
                "representation_id": rep_id,
                "source_sha256": src_sha,
                "spine_item": _safe_relpath_for_kc(member),
                "start": 0,
                "end": len(item_md.encode("utf-8")),
            }
            units.append({"unit_id": uid, "title": first_line or member, "text": item_md, "anchor": anchor})
            md_parts.append(f'<a id="{uid}"></a>\n<!-- spine: {member} -->\n\n{item_md}')

    doc_md = "\n\n".join(md_parts).strip() + "\n"
    return {
        "status": "ok" if units else "adapter_required",
        "reason": None if units else "EPUB spine produced no readable text",
        "document_md": doc_md if units else None,
        "units_expected": max(1, spine_count),
        "units_seen": len(units),
        "units": units,
        "expanded_members": [],
        "converted_pdf_path": None,
        "checks": [
            {"check_id": "epub_spine_order", "result": "pass" if units else "fail", "method": "OPF spine reading order (non-alphabetical)", "detail": f"{len(units)}/{spine_count} non-empty spine XHTML items"},
        ],
        "tool": "docling-v2-adapter-epub",
    }


# ------------------------------------------------------------------ JSON (Apple DocC, BIZ16)


def _docc_inline_text(nodes: list[dict[str, Any]], refs: dict[str, Any]) -> str:
    parts = []
    for n in nodes or []:
        t = n.get("type")
        if t in ("text", "codeVoice"):
            val = n.get("text") or n.get("code") or ""
            parts.append(f"`{val}`" if t == "codeVoice" else val)
        elif t == "reference":
            ref = refs.get(n.get("identifier", ""), {})
            parts.append(ref.get("title") or n.get("identifier", ""))
        elif t in ("strong", "emphasis"):
            inner = _docc_inline_text(n.get("inlineContent", []), refs)
            parts.append(f"**{inner}**" if t == "strong" else f"*{inner}*")
        elif "inlineContent" in n:
            parts.append(_docc_inline_text(n["inlineContent"], refs))
        elif "text" in n:
            parts.append(str(n["text"]))
    return "".join(parts)


def _docc_content_to_md(items: list[dict[str, Any]], refs: dict[str, Any]) -> str:
    blocks = []
    for item in items or []:
        t = item.get("type")
        if t == "heading":
            lvl = max(1, min(6, int(item.get("level", 2))))
            blocks.append(f"{'#' * lvl} {item.get('text', '')}")
        elif t == "paragraph":
            blocks.append(_docc_inline_text(item.get("inlineContent", []), refs))
        elif t == "codeListing":
            lang = item.get("syntax") or ""
            code = "\n".join(item.get("code") or [])
            blocks.append(f"```{lang}\n{code}\n```")
        elif t in ("unorderedList", "orderedList"):
            for i, li in enumerate(item.get("items") or [], 1):
                sub = _docc_content_to_md(li.get("content") or [], refs).replace("\n", " ")
                blocks.append(f"{i}. {sub}" if t == "orderedList" else f"- {sub}")
        elif t == "aside":
            style = item.get("style", "note").upper()
            sub = _docc_content_to_md(item.get("content") or [], refs)
            blocks.append(f"> **{style}:** {sub}")
        elif t == "termList":
            for it in item.get("items") or []:
                term = _docc_inline_text((it.get("term") or {}).get("inlineContent", []), refs)
                defn = _docc_content_to_md((it.get("definition") or {}).get("content", []), refs)
                blocks.append(f"- **{term}**: {defn}")
    return "\n\n".join(b for b in blocks if b.strip())


def adapt_json_docc(path: Path, rep_id: str, src_sha: str) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    refs = data.get("references") or {}
    units: list[dict[str, Any]] = []
    md_parts: list[str] = []

    title = (data.get("metadata") or {}).get("title") or path.stem
    abstract = _docc_inline_text(data.get("abstract") or [], refs)
    if abstract:
        units.append({
            "unit_id": "jp0001",
            "title": title,
            "text": f"# {title}\n\n{abstract}",
            "anchor": {"kind": "json_pointer", "representation_id": rep_id, "source_sha256": src_sha, "pointer": "/abstract"},
        })
        md_parts.append(f'<a id="jp0001"></a>\n\n# {title}\n\n{abstract}')

    for idx, sec in enumerate(data.get("primaryContentSections") or []):
        sec_md = _docc_content_to_md(sec.get("content") or [], refs)
        if sec_md.strip():
            uid = f"jp{len(units)+1:04d}"
            units.append({
                "unit_id": uid,
                "title": f"primaryContentSections[{idx}]",
                "text": sec_md,
                "anchor": {"kind": "json_pointer", "representation_id": rep_id, "source_sha256": src_sha, "pointer": f"/primaryContentSections/{idx}"},
            })
            md_parts.append(f'<a id="{uid}"></a>\n\n{sec_md}')

    for idx, tsec in enumerate(data.get("topicSections") or []):
        lines = [f"## {tsec.get('title', 'Topics')}"]
        for ident in tsec.get("identifiers") or []:
            r = refs.get(ident, {})
            lines.append(f"- **{r.get('title', ident)}**: {_docc_inline_text(r.get('abstract', []), refs)}")
        tmd = "\n".join(lines)
        uid = f"jp{len(units)+1:04d}"
        units.append({
            "unit_id": uid,
            "title": tsec.get("title", f"topicSections[{idx}]"),
            "text": tmd,
            "anchor": {"kind": "json_pointer", "representation_id": rep_id, "source_sha256": src_sha, "pointer": f"/topicSections/{idx}"},
        })
        md_parts.append(f'<a id="{uid}"></a>\n\n{tmd}')

    doc_md = "\n\n".join(md_parts).strip() + "\n"
    return {
        "status": "ok",
        "reason": None,
        "document_md": doc_md,
        "units_expected": max(1, len(units)),
        "units_seen": len(units),
        "units": units,
        "expanded_members": [],
        "converted_pdf_path": None,
        "checks": [
            {"check_id": "docc_json_pointer", "result": "pass" if units else "fail", "method": "Apple DocC JSON extraction with RFC 6901 json_pointer anchors", "detail": f"{len(units)} sections"},
        ],
        "tool": "docling-v2-adapter-docc-json",
    }


# ------------------------------------------------------------------ XLSX (NIST SSDF, BIZ08)


def _col_letter(idx_1based: int) -> str:
    res = ""
    n = idx_1based
    while n > 0:
        n, r = divmod(n - 1, 26)
        res = chr(65 + r) + res
    return res


def adapt_xlsx(path: Path, rep_id: str, src_sha: str) -> dict[str, Any]:
    wb_f = openpyxl.load_workbook(path, data_only=False, read_only=True)
    wb_v = openpyxl.load_workbook(path, data_only=True, read_only=True)
    units: list[dict[str, Any]] = []
    md_parts: list[str] = []
    formula_count = 0
    try:
        for sidx, sname in enumerate(wb_f.sheetnames, 1):
            ws_f = wb_f[sname]
            ws_v = wb_v[sname]
            rows_f = list(ws_f.iter_rows(values_only=True))
            rows_v = list(ws_v.iter_rows(values_only=True))
            non_empty = []
            max_col = 1
            for r_i, rv in enumerate(rows_v):
                rf = rows_f[r_i] if r_i < len(rows_f) else rv
                if not any(x is not None and str(x).strip() != "" for x in rv):
                    continue
                row_strs = []
                for c_i, val in enumerate(rv):
                    fval = rf[c_i] if c_i < len(rf) else val
                    if isinstance(fval, str) and fval.startswith("="):
                        formula_count += 1
                        s = f"{val} [formula: {fval}]" if val is not None else f"[formula: {fval}]"
                    else:
                        s = "" if val is None else str(val)
                    row_strs.append(re.sub(r"\s+", " ", s).strip().replace("|", "\\|"))
                max_col = max(max_col, len(row_strs))
                non_empty.append((r_i + 1, row_strs))

            if not non_empty:
                continue
            first_row = non_empty[0][0]
            last_row = non_empty[-1][0]
            end_col = _col_letter(max_col)
            rng = f"A{first_row}:{end_col}{last_row}"

            norm = [r + [""] * (max_col - len(r)) for _, r in non_empty]
            lines = [
                f"## Sheet: {sname} ({rng})",
                "",
                "| " + " | ".join(norm[0]) + " |",
                "| " + " | ".join(["---"] * max_col) + " |",
            ]
            for r in norm[1:]:
                lines.append("| " + " | ".join(r) + " |")
            smd = "\n".join(lines)
            uid = f"sh{sidx:04d}"
            anchor = {
                "kind": "sheet_range",
                "representation_id": rep_id,
                "source_sha256": src_sha,
                "sheet": sname[:100],
                "range": rng,
                "layer": "formula" if formula_count > 0 else "cached_value",
            }
            units.append({"unit_id": uid, "title": sname, "text": smd, "anchor": anchor})
            md_parts.append(f'<a id="{uid}"></a>\n\n{smd}')
    finally:
        wb_f.close()
        wb_v.close()

    doc_md = "\n\n".join(md_parts).strip() + "\n"
    return {
        "status": "ok",
        "reason": None,
        "document_md": doc_md,
        "units_expected": max(1, len(units)),
        "units_seen": len(units),
        "units": units,
        "expanded_members": [],
        "converted_pdf_path": None,
        "checks": [
            {"check_id": "xlsx_dual_load", "result": "pass" if units else "fail", "method": "openpyxl dual-load (formulas + cached_values, macros never executed)", "detail": f"{len(units)} sheets, {formula_count} formulas"},
        ],
        "tool": "docling-v2-adapter-xlsx",
    }


# ------------------------------------------------------------------ Legacy PPT (MULTI10.ppt)


MASTER_PLACEHOLDERS = ("单击此处编辑母版", "Click to edit Master", "第二级", "第三级")


def adapt_ppt_legacy(path: Path, rep_id: str, src_sha: str) -> dict[str, Any]:
    data = path.read_bytes()
    # Locate SlideContainer (0x03EE) and MainMaster (0x03F8) boundaries, then extract TextCharsAtom (0x0FA0) & TextBytesAtom (0x0FA8)
    slides: list[list[str]] = []
    cur_slide: list[str] = []
    in_master = False

    # Sequential scan over PPT record stream markers
    i = 0
    n = len(data)
    while i + 8 <= n:
        vi, rtype, rlen = struct.unpack_from("<HHI", data, i)
        ver = vi & 0x0F
        if rtype == 0x03F8 and ver == 0x0F and 16 <= rlen <= n - i:
            in_master = True
            i += 8
            continue
        if rtype == 0x03EE and ver == 0x0F and 16 <= rlen <= n - i:
            if cur_slide:
                slides.append(cur_slide)
                cur_slide = []
            in_master = False
            i += 8
            continue
        if rtype == 0x0FA0 and ver == 0 and 2 <= rlen <= 20000 and rlen % 2 == 0 and i + 8 + rlen <= n:
            try:
                txt = data[i + 8 : i + 8 + rlen].decode("utf-16le").replace("\r", "\n").strip()
                if txt and not in_master and not any(p in txt for p in MASTER_PLACEHOLDERS):
                    if any(ch.isalnum() or "\u4e00" <= ch <= "\u9fff" for ch in txt):
                        cur_slide.append(txt)
            except Exception:
                pass
            i += 8 + rlen
            continue
        if rtype == 0x0FA8 and ver == 0 and 2 <= rlen <= 20000 and i + 8 + rlen <= n:
            try:
                txt = data[i + 8 : i + 8 + rlen].decode("latin-1").replace("\r", "\n").strip()
                if txt and not in_master and sum(c.isprintable() for c in txt) / max(len(txt), 1) > 0.9:
                    cur_slide.append(txt)
            except Exception:
                pass
            i += 8 + rlen
            continue
        i += 1
    if cur_slide:
        slides.append(cur_slide)

    units: list[dict[str, Any]] = []
    md_parts: list[str] = []
    for sidx, texts in enumerate(slides, 1):
        # Deduplicate consecutive identical strings while preserving order
        dedup: list[str] = []
        for t in texts:
            if not dedup or dedup[-1] != t:
                dedup.append(t)
        body = f"## Slide {sidx}\n\n" + "\n\n".join(dedup)
        uid = f"sl{sidx:04d}"
        anchor = {
            "kind": "slide_block",
            "representation_id": rep_id,
            "source_sha256": src_sha,
            "slide": sidx,
            "block_id": "b0001",
        }
        units.append({"unit_id": uid, "title": dedup[0].splitlines()[0][:120], "text": body, "anchor": anchor})
        md_parts.append(f'<a id="{uid}"></a>\n\n{body}')

    doc_md = "\n\n".join(md_parts).strip() + "\n"
    return {
        "status": "ok" if units else "adapter_required",
        "reason": None if units else "No readable text records found in legacy PPT binary stream",
        "document_md": doc_md if units else None,
        "units_expected": max(1, len(units)),
        "units_seen": len(units),
        "units": units,
        "expanded_members": [],
        "converted_pdf_path": None,
        "checks": [
            {"check_id": "ppt_binary_records", "result": "pass" if units else "fail", "method": "Binary PPT SlideContainer/TextCharsAtom parser (embedded images/OLE formulas noted as partial)", "detail": f"{len(units)} slides extracted"},
        ],
        "tool": "docling-v2-adapter-ppt-binary",
    }


# ------------------------------------------------------------------ Archives: ZIP / TAR.GZ / 7Z (M04 + M06)


def _is_safe_member_name(name: str) -> bool:
    if not name or name.startswith("/") or name.startswith("\\"):
        return False
    norm = posixpath.normpath(name.replace("\\", "/"))
    if norm.startswith("../") or norm == ".." or "/../" in norm:
        return False
    return True


def _order_by_summary_md(members: dict[str, bytes]) -> list[str]:
    """If archive contains SUMMARY.md (e.g. BIZ02), order Markdown chapters by SUMMARY.md links."""
    summary_key = next((k for k in members if k.endswith("/SUMMARY.md") or k == "SUMMARY.md"), None)
    if not summary_key:
        return sorted(members.keys())
    base = posixpath.dirname(summary_key)
    stext, _ = _decode_bytes(members[summary_key])
    ordered: list[str] = [summary_key]
    seen = {summary_key}
    for m in re.finditer(r"\]\(([^)#\s]+)\)", stext):
        rel = m.group(1).strip()
        cand = posixpath.normpath(posixpath.join(base, rel)) if base else posixpath.normpath(rel)
        if cand in members and cand not in seen:
            ordered.append(cand)
            seen.add(cand)
    for k in sorted(members.keys()):
        if k not in seen:
            ordered.append(k)
    return ordered


def adapt_archive(
    path: Path,
    fmt: str,
    rep_id: str,
    src_sha: str,
    known_loose_sha256s: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Safe archive inspection & text-member assembly (M04 & M06). Never executes code or compiles TeX."""
    known_loose_sha256s = known_loose_sha256s or {}
    expanded: list[dict[str, Any]] = []
    text_members: dict[str, bytes] = {}
    total_bytes = 0
    seen_casefold: set[str] = set()
    skipped_duplicates = 0
    unsafe_skipped = 0

    def register_member(mname: str, data: bytes) -> None:
        nonlocal total_bytes, skipped_duplicates, unsafe_skipped
        if not _is_safe_member_name(mname):
            unsafe_skipped += 1
            return
        if len(data) > MAX_SINGLE_MEMBER_BYTES or total_bytes + len(data) > MAX_ARCHIVE_BYTES:
            unsafe_skipped += 1
            return
        cf = unicodedata.normalize("NFC", mname).casefold()
        if cf in seen_casefold:
            unsafe_skipped += 1
            return
        seen_casefold.add(cf)
        total_bytes += len(data)
        msha = sha256_bytes(data)
        ext = Path(mname).suffix.lower()
        alias = known_loose_sha256s.get(msha)
        expanded.append({
            "parent_sha256": src_sha,
            "parent_path": path.name,
            "member_path": mname,
            "member_sha256": msha,
            "size_bytes": len(data),
            "ext": ext.lstrip("."),
            "canonical_loose_alias": alias,
        })
        if alias:
            skipped_duplicates += 1
            return
        # Exclude compiled localization .po noise, .git, node_modules, binary images
        if any(part.startswith(".") or part in ("node_modules", "__MACOSX") for part in mname.split("/")):
            return
        if ext in TEXT_EXTS and len(data) > 0:
            text_members[mname] = data

    if fmt == "zip":
        with zipfile.ZipFile(path, "r") as zf:
            infos = zf.infolist()
            if len(infos) > MAX_ARCHIVE_FILES:
                return {"status": "adapter_required", "reason": f"Archive exceeds member cap ({len(infos)})", "document_md": None, "units_expected": 0, "units_seen": 0, "units": [], "expanded_members": [], "converted_pdf_path": None, "checks": [], "tool": "docling-v2-adapter-archive"}
            for info in infos:
                if info.is_dir():
                    continue
                # Reject symlinks (Unix mode 0o120000)
                if (info.external_attr >> 16) & 0o170000 == 0o120000:
                    unsafe_skipped += 1
                    continue
                register_member(info.filename, zf.read(info))
    elif fmt in ("tar.gz", "tar_gz", "tgz"):
        with tarfile.open(path, "r:*") as tf:
            members = tf.getmembers()
            if len(members) > MAX_ARCHIVE_FILES:
                return {"status": "adapter_required", "reason": f"Tar archive exceeds member cap ({len(members)})", "document_md": None, "units_expected": 0, "units_seen": 0, "units": [], "expanded_members": [], "converted_pdf_path": None, "checks": [], "tool": "docling-v2-adapter-archive"}
            for m in members:
                if not m.isfile():
                    continue
                fobj = tf.extractfile(m)
                if fobj is not None:
                    register_member(m.name, fobj.read(MAX_SINGLE_MEMBER_BYTES + 1))
    elif fmt in ("7z", "sevenz"):
        # Use macOS built-in bsdtar into an isolated temp dir with strict caps
        with tempfile.TemporaryDirectory(prefix="kc-7z-") as td:
            res = subprocess.run(["bsdtar", "-tf", str(path)], capture_output=True, text=True, timeout=30)
            if res.returncode != 0:
                return {"status": "adapter_required", "reason": f"bsdtar list failed: {res.stderr[:200]}", "document_md": None, "units_expected": 0, "units_seen": 0, "units": [], "expanded_members": [], "converted_pdf_path": None, "checks": [], "tool": "docling-v2-adapter-archive"}
            names = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
            if len(names) > MAX_ARCHIVE_FILES or any(not _is_safe_member_name(nm) for nm in names):
                return {"status": "adapter_required", "reason": "7z failed safety pre-check", "document_md": None, "units_expected": 0, "units_seen": 0, "units": [], "expanded_members": [], "converted_pdf_path": None, "checks": [], "tool": "docling-v2-adapter-archive"}
            subprocess.run(["bsdtar", "-xf", str(path), "-C", td], check=True, timeout=60)
            td_path = Path(td)
            for fp in sorted(td_path.rglob("*")):
                if fp.is_symlink() or not fp.is_file():
                    continue
                rel = fp.relative_to(td_path).as_posix()
                register_member(rel, fp.read_bytes())

    ordered = _order_by_summary_md(text_members)
    units: list[dict[str, Any]] = []
    md_parts: list[str] = []
    for idx, mname in enumerate(ordered, 1):
        data = text_members[mname]
        ext = Path(mname).suffix.lower()
        if ext in (".html", ".htm"):
            body, _ = _html_to_markdown(data)
        else:
            body, _ = _decode_bytes(data)
            body = body.replace("\r\n", "\n").strip()
            if ext in (".c", ".h", ".cpp", ".hpp", ".py", ".tex"):
                lang_tag = ext.lstrip(".")
                body = f"```{lang_tag}\n{body}\n```"
        if not body.strip():
            continue
        uid = f"ar{idx:04d}"
        sec_md = f"## Member: {mname}\n\n{body}"
        units.append({
            "unit_id": uid,
            "title": mname[:160],
            "text": sec_md,
            "anchor": _sec_anchor(rep_id, src_sha, uid, "b0001"),
        })
        md_parts.append(f'<a id="{uid}"></a>\n\n{sec_md}')

    # Special case: BIZ20 ZIP contains ONLY duplicates of the 6 loose PDFs (all aliased)
    if not units and skipped_duplicates > 0:
        summary_lines = [
            f"# Archive Inventory: {path.name}",
            "",
            f"All {skipped_duplicates} document members match loose files by exact SHA-256 (deduplicated per M04, no double-OCR):",
            "",
        ]
        for em in expanded:
            summary_lines.append(f"- `{em['member_path']}` -> alias `{em['canonical_loose_alias']}` (`{em['member_sha256'][:16]}`, {em['size_bytes']} B)")
        body = "\n".join(summary_lines)
        units.append({
            "unit_id": "ar0001",
            "title": "Deduplicated Archive Inventory",
            "text": body,
            "anchor": _sec_anchor(rep_id, src_sha, "ar0001", "b0001"),
        })
        md_parts.append(f'<a id="ar0001"></a>\n\n{body}')

    doc_md = "\n\n".join(md_parts).strip() + "\n" if md_parts else None
    return {
        "status": "ok" if doc_md else "adapter_required",
        "reason": None if doc_md else "Archive contained no extractable safe document members",
        "document_md": doc_md,
        "units_expected": max(1, len(units)),
        "units_seen": len(units),
        "units": units,
        "expanded_members": expanded,
        "converted_pdf_path": None,
        "checks": [
            {
                "check_id": "archive_safety_and_inventory",
                "result": "pass" if doc_md else "fail",
                "method": "M06 safe archive inspection (no code execution, zip-slip/symlink blocked, SHA-256 dedup)",
                "detail": f"{len(expanded)} total members, {len(units)} extracted text units, {skipped_duplicates} loose-file aliases, {unsafe_skipped} unsafe/skipped",
            }
        ],
        "tool": "docling-v2-adapter-archive",
    }


# ------------------------------------------------------------------ DjVu (TH08.djvu)


def adapt_djvu(path: Path, rep_id: str, src_sha: str, cache_dir: Path) -> dict[str, Any]:
    n_res = subprocess.run(["djvused", "-e", "n", str(path)], capture_output=True, text=True, timeout=30)
    total_pages = int(n_res.stdout.strip()) if n_res.returncode == 0 and n_res.stdout.strip().isdigit() else 0

    # Check if DjVu already has an embedded text layer
    txt_res = subprocess.run(["djvutxt", "--page=1-10", str(path)], capture_output=True, text=True, timeout=30)
    sample_chars = len((txt_res.stdout or "").strip())
    if sample_chars >= 500 and total_pages > 0:
        full_txt = subprocess.run(["djvutxt", str(path)], capture_output=True, text=True, timeout=120)
        pages = (full_txt.stdout or "").split("\x0c")
        units = []
        md_parts = []
        for pno, ptxt in enumerate(pages[:total_pages], 1):
            t = ptxt.strip()
            uid = f"p{pno:04d}"
            units.append({
                "unit_id": uid,
                "title": f"Page {pno}",
                "text": t,
                "anchor": {"kind": "page_bbox", "representation_id": rep_id, "source_sha256": src_sha, "page": pno, "bbox": [0.0, 0.0, 1.0, 1.0], "bbox_origin": "top_left", "bbox_unit": "normalized"},
            })
            md_parts.append(f'<a id="{uid}"></a>\n\n{t}')
        return {
            "status": "ok",
            "reason": None,
            "document_md": "\n\n".join(md_parts).strip() + "\n",
            "units_expected": total_pages,
            "units_seen": len(units),
            "units": units,
            "expanded_members": [],
            "converted_pdf_path": None,
            "checks": [{"check_id": "djvu_text_layer", "result": "pass", "method": "djvutxt direct layer extraction", "detail": f"{len(units)}/{total_pages} pages"}],
            "tool": "docling-v2-adapter-djvu",
        }

    # Scanned DjVu with no embedded text layer -> convert to PDF via ddjvu for Hybrid Triple-Audit OCR
    cache_dir.mkdir(parents=True, exist_ok=True)
    pdf_out = cache_dir / f"{path.stem}_{src_sha[:12]}.pdf"
    if not pdf_out.exists() or pdf_out.stat().st_size < 1024:
        subprocess.run(["ddjvu", "-format=pdf", str(path), str(pdf_out)], check=True, timeout=300)
    return {
        "status": "needs_pdf_ocr",
        "reason": f"Scanned DjVu ({total_pages} pages, empty djvutxt layer) converted to PDF for visual OCR",
        "document_md": None,
        "units_expected": total_pages,
        "units_seen": 0,
        "units": [],
        "expanded_members": [],
        "converted_pdf_path": str(pdf_out),
        "checks": [],
        "tool": "docling-v2-adapter-djvu-ddjvu",
    }


def adapt_ps(path: Path, rep_id: str, src_sha: str, cache_dir: Path) -> dict[str, Any]:
    """Isolated PostScript -> PDF conversion via Ghostscript `-dSAFER` (M05 & M06)."""
    gs_bin = shutil.which("gs")
    if not gs_bin:
        return {
            "status": "adapter_required",
            "reason": "PostScript (.ps) converter (Ghostscript) is not installed on this host.",
            "document_md": None,
            "units_expected": 0,
            "units_seen": 0,
            "units": [],
            "expanded_members": [],
            "converted_pdf_path": None,
            "checks": [{"check_id": "ps_adapter", "result": "not_applicable", "method": "Ghostscript check", "detail": "gs not installed"}],
            "tool": "docling-v2-adapter-ps",
        }
    cache_dir.mkdir(parents=True, exist_ok=True)
    pdf_out = cache_dir / f"{path.stem}_{src_sha[:12]}.pdf"
    if not pdf_out.exists() or pdf_out.stat().st_size < 1024:
        # Use pdfimage24 at 300 DPI so legacy dvips Type-3 bitmap fonts render crisply
        # without broken ToUnicode/missing-glyph text layers (M05).
        subprocess.run(
            [
                gs_bin,
                "-dSAFER",
                "-dBATCH",
                "-dNOPAUSE",
                "-dQUIET",
                "-sDEVICE=pdfimage24",
                "-r300",
                f"-sOutputFile={pdf_out}",
                str(path),
            ],
            check=True,
            timeout=120,
        )
    import pymupdf
    doc = pymupdf.open(pdf_out)
    total_pages = len(doc)
    doc.close()
    return {
        "status": "needs_pdf_ocr",
        "reason": f"PostScript ({total_pages} pages) converted via Ghostscript -dSAFER to PDF for extraction/OCR",
        "document_md": None,
        "units_expected": total_pages,
        "units_seen": 0,
        "units": [],
        "expanded_members": [],
        "converted_pdf_path": str(pdf_out),
        "checks": [],
        "tool": "docling-v2-adapter-ps-ghostscript",
    }


# ------------------------------------------------------------------ Dispatch


def adapt_non_pdf(
    path: Path,
    fmt: str,
    rep_id: str,
    src_sha: str,
    cache_dir: Path,
    known_loose_sha256s: dict[str, str] | None = None,
) -> dict[str, Any]:
    f = fmt.lower().lstrip(".")
    if f in ("txt", "md", "tex"):
        return adapt_text_or_md(path, rep_id, src_sha)
    if f in ("html", "htm"):
        return adapt_html(path, rep_id, src_sha)
    if f == "epub":
        return adapt_epub(path, rep_id, src_sha)
    if f == "json":
        return adapt_json_docc(path, rep_id, src_sha)
    if f == "xlsx":
        return adapt_xlsx(path, rep_id, src_sha)
    if f == "ppt":
        return adapt_ppt_legacy(path, rep_id, src_sha)
    if f in ("zip", "tar.gz", "tar_gz", "tgz", "7z", "sevenz"):
        return adapt_archive(path, f, rep_id, src_sha, known_loose_sha256s=known_loose_sha256s)
    if f == "djvu":
        return adapt_djvu(path, rep_id, src_sha, cache_dir=cache_dir)
    if f == "ps":
        return adapt_ps(path, rep_id, src_sha, cache_dir=cache_dir)
    return {
        "status": "adapter_required",
        "reason": f"Unsupported format {fmt!r}",
        "document_md": None,
        "units_expected": 0,
        "units_seen": 0,
        "units": [],
        "expanded_members": [],
        "converted_pdf_path": None,
        "checks": [],
        "tool": "docling-v2-adapter-unknown",
    }
