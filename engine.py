"""Unified IBM Docling engine wrapper: Granite Docling V2 (500M & 2B via MLX) and Classic."""
from __future__ import annotations

import gc
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import psutil
import pymupdf as fitz
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    OcrMacOptions,
    PdfPipelineOptions,
    VlmConvertOptions,
    VlmPipelineOptions,
)
from docling.document_converter import (
    DocumentConverter,
    ImageFormatOption,
    PdfFormatOption,
)
from docling.pipeline.vlm_pipeline import VlmPipeline

MODES = ("classic", "classic-ocr", "v1-258m", "v2-500m", "v2-2b")

PRESET_MAP = {
    "v1-258m": "granite_docling",
    "v2-500m": "granite_docling_v2_500m",
    "v2-2b": "granite_docling_v2_2b",
}


class _RssMonitor:
    """Background peak RSS tracker (MB) for the current process."""

    def __init__(self, interval: float = 0.15):
        self._proc = psutil.Process(os.getpid())
        self._interval = interval
        self._stop = threading.Event()
        self.peak_mb = 0.0
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self) -> None:
        try:
            rss = self._proc.memory_info().rss / (1024 * 1024)
            if rss > self.peak_mb:
                self.peak_mb = rss
        except psutil.Error:
            pass

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self._interval)

    def __enter__(self) -> "_RssMonitor":
        self._sample()
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        self._sample()


def _slice_pdf(pdf_path: Path, pages_1based: list[int], tmp_dir: Path) -> Path:
    src = fitz.open(pdf_path)
    dst = fitz.open()
    try:
        for pno in pages_1based:
            idx = pno - 1
            if idx < 0 or idx >= len(src):
                raise ValueError(f"Page {pno} out of range for {pdf_path} (total {len(src)})")
            dst.insert_pdf(src, from_page=idx, to_page=idx)
        out = tmp_dir / f"slice_{pdf_path.name}"
        dst.save(out)
        return out
    finally:
        dst.close()
        src.close()


class DoclingEngine:
    """Reusable Docling converter keeping model weights warm across documents."""

    def __init__(self, mode: str = "v2-500m", langs: list[str] | None = None):
        if mode not in MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {MODES}")
        self.mode = mode
        self.langs = list(langs) if langs else ["ru-RU", "en-US"]
        if mode in PRESET_MAP:
            vlm_opts = VlmConvertOptions.from_preset(PRESET_MAP[mode])
            pipe_opts = VlmPipelineOptions(vlm_options=vlm_opts, document_timeout=90.0)
            self.converter = DocumentConverter(
                format_options={
                    InputFormat.PDF: PdfFormatOption(pipeline_cls=VlmPipeline, pipeline_options=pipe_opts),
                    InputFormat.IMAGE: ImageFormatOption(pipeline_cls=VlmPipeline, pipeline_options=pipe_opts),
                }
            )
        else:
            ocr_opts = OcrMacOptions(
                lang=self.langs,
                force_full_page_ocr=(mode == "classic-ocr"),
            )
            pdf_opts = PdfPipelineOptions(
                do_ocr=True,
                do_table_structure=True,
                ocr_options=ocr_opts,
                document_timeout=90.0,
            )
            self.converter = DocumentConverter(
                format_options={
                    InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_opts),
                    InputFormat.IMAGE: ImageFormatOption(pipeline_options=pdf_opts),
                }
            )

    def convert(self, source_path: Path, pages: list[int] | None = None) -> dict[str, Any]:
        source_path = Path(source_path)
        tmp_ctx = tempfile.TemporaryDirectory() if (pages and source_path.suffix.lower() == ".pdf") else None
        try:
            actual_path = _slice_pdf(source_path, pages, Path(tmp_ctx.name)) if tmp_ctx else source_path
            with _RssMonitor() as mon:
                t0 = time.perf_counter()
                result = self.converter.convert(actual_path)
                wall_s = time.perf_counter() - t0

            doc = result.document
            markdown = doc.export_to_markdown()
            doc_dict = doc.export_to_dict()

            num_pages = len(doc.pages) if hasattr(doc, "pages") and doc.pages else (len(pages) if pages else 1)
            page_markdowns: dict[int, str] = {}
            for local_pno in range(1, num_pages + 1):
                orig_pno = pages[local_pno - 1] if (pages and local_pno <= len(pages)) else local_pno
                try:
                    pmd = doc.export_to_markdown(page_no=local_pno)
                except TypeError:
                    pmd = markdown if num_pages == 1 else ""
                page_markdowns[orig_pno] = pmd

            return {
                "mode": self.mode,
                "pages": num_pages,
                "wall_s": round(wall_s, 3),
                "sec_per_page": round(wall_s / max(num_pages, 1), 3),
                "peak_rss_mb": round(mon.peak_mb, 1),
                "markdown": markdown,
                "page_markdowns": page_markdowns,
                "doc_dict": doc_dict,
            }
        finally:
            if tmp_ctx is not None:
                tmp_ctx.cleanup()

    def close(self) -> None:
        """Explicitly release model weights and Metal GPU cache."""
        self.converter = None  # type: ignore[assignment]
        gc.collect()
        try:
            import mlx.core as mx
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
                mx.metal.clear_cache()
        except Exception:
            pass

    def __enter__(self) -> "DoclingEngine":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
