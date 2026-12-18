"""Export dual-read extracted documents, line items, deterministic checks, and OCR disagreements to Excel."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


def export_to_excel(entries: list[dict[str, Any]], out_path: Path) -> Path:
    wb = Workbook()

    hdr_fill = PatternFill("solid", fgColor="1F4E78")
    hdr_font = Font(bold=True, color="FFFFFF")
    ok_fill = PatternFill("solid", fgColor="E2EFDA")
    err_fill = PatternFill("solid", fgColor="FCE4D6")
    warn_fill = PatternFill("solid", fgColor="FFF2CC")

    # Sheet 1: Documents
    ws_docs = wb.active
    ws_docs.title = "Документы"
    doc_headers = [
        "Файл", "Вердикт", "Ошибок", "Предупр.", "Тип", "Номер", "Дата",
        "Поставщик", "ИНН поставщика", "КПП", "БИК", "Р/С",
        "Покупатель", "ИНН покупателя",
        "Строк", "Сумма строк", "Без НДС", "НДС", "Ставка НДС %", "Итого", "Прописью (=)",
        "Сходство чтений", "Стр.", "Время (с)", "Замечания",
    ]
    ws_docs.append(doc_headers)
    for col in range(1, len(doc_headers) + 1):
        c = ws_docs.cell(1, col)
        c.fill = hdr_fill
        c.font = hdr_font

    # Sheet 2: Line items
    ws_items = wb.create_sheet("Позиции")
    item_headers = ["Файл", "№", "Наименование", "Кол-во", "Ед.", "Цена", "Сумма"]
    ws_items.append(item_headers)
    for col in range(1, len(item_headers) + 1):
        c = ws_items.cell(1, col)
        c.fill = hdr_fill
        c.font = hdr_font

    # Sheet 3: All deterministic errors & warnings (accounting + text/structure + cross-read)
    ws_err = wb.create_sheet("Проверки и ошибки")
    err_headers = ["Файл", "Слой", "Уровень", "Код", "Поле", "Описание"]
    ws_err.append(err_headers)
    for col in range(1, len(err_headers) + 1):
        c = ws_err.cell(1, col)
        c.fill = hdr_fill
        c.font = hdr_font

    # Sheet 4: OCR disagreements reported by dual-read LLM
    ws_diff = wb.create_sheet("Расхождения OCR")
    diff_headers = ["Файл", "Поле", "Чтение 1", "Чтение 2", "Выбрано", "Причина"]
    ws_diff.append(diff_headers)
    for col in range(1, len(diff_headers) + 1):
        c = ws_diff.cell(1, col)
        c.fill = hdr_fill
        c.font = hdr_font

    for e in entries:
        rec = e.get("record") or {}
        val = e.get("validation") or {}
        txt_val = e.get("text_validation") or {}
        cross = e.get("cross_validation") or {}
        met = e.get("metrics") or {}

        all_issues = (
            [("бухгалтерия", i) for i in (val.get("issues") or [])]
            + [("структура/OCR", i) for i in (txt_val.get("issues") or [])]
            + [("сверка чтений", i) for i in (cross.get("issues") or [])]
        )
        err_n = sum(1 for _, i in all_issues if i.get("severity") == "error")
        warn_n = sum(1 for _, i in all_issues if i.get("severity") == "warning")
        verdict = "OK" if (err_n == 0 and warn_n == 0) else ("ПРОВЕРИТЬ" if err_n == 0 else "ОШИБКА")

        row_idx = ws_docs.max_row + 1
        ws_docs.append([
            e.get("file"),
            verdict,
            err_n,
            warn_n,
            rec.get("doc_type"),
            rec.get("doc_number"),
            rec.get("doc_date"),
            rec.get("supplier_name"),
            rec.get("supplier_inn"),
            rec.get("supplier_kpp"),
            rec.get("supplier_bik"),
            rec.get("supplier_account"),
            rec.get("customer_name"),
            rec.get("customer_inn"),
            len(rec.get("items") or []),
            val.get("computed_lines_sum"),
            rec.get("subtotal"),
            rec.get("vat"),
            val.get("matched_vat_rate") if val.get("matched_vat_rate") is not None else rec.get("vat_rate"),
            rec.get("total"),
            val.get("parsed_amount_in_words"),
            cross.get("avg_similarity"),
            met.get("pages"),
            met.get("wall_s"),
            "; ".join(i["message"] for _, i in all_issues),
        ])
        fill = ok_fill if verdict == "OK" else (warn_fill if verdict == "ПРОВЕРИТЬ" else err_fill)
        ws_docs.cell(row_idx, 2).fill = fill

        for idx, it in enumerate(rec.get("items") or [], 1):
            ws_items.append([
                e.get("file"),
                it.get("row_no", idx),
                it.get("name"),
                it.get("qty"),
                it.get("unit"),
                it.get("price"),
                it.get("amount"),
            ])

        for layer, iss in all_issues:
            r = ws_err.max_row + 1
            ws_err.append([
                e.get("file"), layer, iss.get("severity"), iss.get("code"), iss.get("field"), iss.get("message")
            ])
            ws_err.cell(r, 3).fill = err_fill if iss.get("severity") == "error" else warn_fill

        for d in rec.get("ocr_disagreements") or []:
            ws_diff.append([
                e.get("file"), d.get("field"), d.get("read1"), d.get("read2"), d.get("chosen"), d.get("reason")
            ])

    for ws in (ws_docs, ws_items, ws_err, ws_diff):
        ws.freeze_panes = "A2"
        for col_idx, col in enumerate(ws.columns, 1):
            max_len = max((len(str(c.value or "")) for c in col), default=8)
            ws.column_dimensions[get_column_letter(col_idx)].width = min(max(max_len + 2, 10), 55)
            for c in col:
                c.alignment = Alignment(vertical="top", wrap_text=(col_idx == ws.max_column))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)
    return out_path
