"""Comprehensive deterministic verification suite for dual-read OCR + primary accounting documents.

Two verification layers:
  1. Accounting / Primary Document Checks (`validate_accounting_record`):
     - Russian INN (10-digit org & 12-digit IP/person FNS checksums)
     - Russian KPP (format + region prefix match with INN-10)
     - Russian OGRN (13-digit mod-11) & OGRNIP (15-digit mod-13)
     - Russian BIK + Bank Account (р/с, 20 digits) + Corr Account (к/с, 20 digits) CBR mod-10 checksums
     - Line-item numbering sequence (gaps / duplicates)
     - Line-item math (qty * price == amount) & subtotal/total summation
     - Russian VAT exact rate checks (22/122 [2026], 20/120, 10/110, 7/107, 5/105, 0%)
     - Russian amount-in-words parser (сумма прописью == сумма цифрами до копейки)
     - Calendar date validity & chronology (due_date >= doc_date)

  2. General OCR / Structural / Character-Sequence Checks (`validate_document_text`, `validate_cross_readings`):
     - Mixed-script homoglyphs (Latin letters inside Cyrillic words and vice versa)
     - Garbled numbers (letters O/l/З/Б mixed into numeric tokens)
     - Replacement/control chars, symbol soup, VLM repetition loops, broken line-break hyphens
     - Heading hierarchy (level jumps, empty headings, paragraph-as-heading >180 chars)
     - Unclosed code fences / display math blocks
     - Markdown table structural integrity (ragged column counts)
     - Cross-reading comparison (Reading 1 vs Reading 2: char ratio, similarity, numeric diffs, table row diffs)
"""
from __future__ import annotations

import datetime as dt
import difflib
import re
from collections import Counter
from typing import Any

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _digits(val: Any) -> str:
    return "" if val is None else re.sub(r"\D+", "", str(val))


def _to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip().replace("\xa0", "").replace(" ", "").replace(",", ".")
    s = re.sub(r"[^0-9.\-]", "", s)
    try:
        return float(s) if s else None
    except ValueError:
        return None


def _issue(code: str, field: str, severity: str, message: str, details: Any = None) -> dict[str, Any]:
    out = {"code": code, "field": field, "severity": severity, "message": message}
    if details is not None:
        out["details"] = details
    return out


# ---------------------------------------------------------------------------
# 1. Russian Legal & Banking Checksum Validators
# ---------------------------------------------------------------------------

def validate_ru_inn(inn: Any) -> dict[str, Any]:
    """Validate Russian 10-digit (org) or 12-digit (IP/person) INN checksum."""
    d = _digits(inn)
    if not d:
        return {"valid": False, "code": "INN_MISSING", "digits": "", "message": "ИНН не найден"}
    if len(d) not in (10, 12):
        return {
            "valid": False,
            "code": "INN_BAD_LENGTH",
            "digits": d,
            "message": f"Неверная длина ИНН: {len(d)} цифр вместо 10 или 12 ({d})",
        }
    nums = [int(c) for c in d]
    if len(nums) == 10:
        w = (2, 4, 10, 3, 5, 9, 4, 6, 8)
        chk = sum(a * b for a, b in zip(nums[:9], w)) % 11 % 10
        ok = chk == nums[9]
        return {
            "valid": ok,
            "code": "OK" if ok else "INN_BAD_CHECKSUM",
            "digits": d,
            "message": "OK" if ok else f"Ошибка контрольной цифры ИНН-10: {d} (ожидалась {chk})",
        }
    w1 = (7, 2, 4, 10, 3, 5, 9, 4, 6, 8)
    w2 = (3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8)
    c1 = sum(a * b for a, b in zip(nums[:10], w1)) % 11 % 10
    c2 = sum(a * b for a, b in zip(nums[:11], w2)) % 11 % 10
    ok = (c1 == nums[10]) and (c2 == nums[11])
    return {
        "valid": ok,
        "code": "OK" if ok else "INN_BAD_CHECKSUM",
        "digits": d,
        "message": "OK" if ok else f"Ошибка контрольных цифр ИНН-12: {d} (ожидались {c1}{c2})",
    }


def validate_ru_kpp(kpp: Any, inn: Any = None) -> dict[str, Any]:
    s = "" if kpp is None else re.sub(r"\s+", "", str(kpp)).upper()
    if not s:
        return {"valid": False, "code": "KPP_MISSING", "message": "КПП не указан"}
    if not re.fullmatch(r"\d{4}[0-9A-Z]{2}\d{3}", s):
        return {"valid": False, "code": "KPP_BAD_FORMAT", "message": f"Неверный формат КПП: {s}"}
    inn_d = _digits(inn)
    if len(inn_d) == 10 and s[:2] != inn_d[:2]:
        return {
            "valid": True,
            "code": "KPP_REGION_DIFFERS",
            "warning": f"Регион КПП ({s[:2]}) отличается от региона ИНН ({inn_d[:2]}) — возможен филиал или опечатка",
            "message": "OK (region differs)",
        }
    return {"valid": True, "code": "OK", "message": "OK"}


def validate_ru_ogrn(ogrn: Any) -> dict[str, Any]:
    d = _digits(ogrn)
    if not d:
        return {"valid": False, "code": "OGRN_MISSING", "message": "ОГРН не указан"}
    if len(d) == 13:
        chk = (int(d[:12]) % 11) % 10
        ok = chk == int(d[12])
        return {
            "valid": ok,
            "code": "OK" if ok else "OGRN_BAD_CHECKSUM",
            "message": "OK" if ok else f"Ошибка контрольной цифры ОГРН-13: {d} (ожидалась {chk})",
        }
    if len(d) == 15:
        chk = (int(d[:14]) % 13) % 10
        ok = chk == int(d[14])
        return {
            "valid": ok,
            "code": "OK" if ok else "OGRNIP_BAD_CHECKSUM",
            "message": "OK" if ok else f"Ошибка контрольной цифры ОГРНИП-15: {d} (ожидалась {chk})",
        }
    return {"valid": False, "code": "OGRN_BAD_LENGTH", "message": f"Неверная длина ОГРН/ОГРНИП: {len(d)} цифр ({d})"}


def validate_ru_bik_account(bik: Any, account: Any, is_corr: bool = False) -> dict[str, Any]:
    """Central Bank of Russia (ЦБ РФ) weighted mod-10 control key check for р/с and к/с."""
    b = _digits(bik)
    a = _digits(account)
    kind = "Корр. счёт" if is_corr else "Расчётный счёт"
    if len(b) != 9 or not b.startswith("04"):
        return {"valid": False, "code": "BIK_INVALID", "message": f"Неверный БИК: {b or bik}"}
    if len(a) != 20:
        return {"valid": False, "code": "ACCOUNT_BAD_LENGTH", "message": f"{kind}: {len(a)} цифр вместо 20 ({a})"}
    prefix = ("0" + b[4:6]) if is_corr else b[6:9]
    seq = prefix + a  # 23 digits
    weights = (7, 1, 3)
    total = sum((int(ch) * weights[i % 3]) % 10 for i, ch in enumerate(seq))
    ok = (total % 10) == 0
    return {
        "valid": ok,
        "code": "OK" if ok else "ACCOUNT_BAD_CHECKSUM",
        "message": "OK" if ok else f"{kind} {a} не проходит контрольный ключ ЦБ РФ с БИК {b}",
    }


# ---------------------------------------------------------------------------
# 2. Russian Amount-in-Words Parser (Сумма прописью)
# ---------------------------------------------------------------------------

_UNITS = {
    "ноль": 0, "нуль": 0,
    "один": 1, "одна": 1, "одно": 1,
    "два": 2, "две": 2,
    "три": 3, "четыре": 4, "пять": 5, "шесть": 6, "семь": 7, "восемь": 8, "девять": 9,
    "десять": 10, "одиннадцать": 11, "двенадцать": 12, "тринадцать": 13, "четырнадцать": 14,
    "пятнадцать": 15, "шестнадцать": 16, "семнадцать": 17, "восемнадцать": 18, "девятнадцать": 19,
    "двадцать": 20, "тридцать": 30, "сорок": 40, "пятьдесят": 50,
    "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80, "девяносто": 90,
    "сто": 100, "двести": 200, "триста": 300, "четыреста": 400, "пятьсот": 500,
    "шестьсот": 600, "семьсот": 700, "восемьсот": 800, "девятьсот": 900,
}
_SCALES = {
    "тысяча": 1_000, "тысячи": 1_000, "тысяч": 1_000, "тыс": 1_000,
    "миллион": 1_000_000, "миллиона": 1_000_000, "миллионов": 1_000_000, "млн": 1_000_000,
    "миллиард": 1_000_000_000, "миллиарда": 1_000_000_000, "миллиардов": 1_000_000_000,
}


def parse_ru_amount_words(text: str | None) -> float | None:
    """Parse Russian monetary amount in words, e.g. 'Восемь тысяч шестьсот тридцать три рубля 44 копейки'."""
    if not text or not isinstance(text, str):
        return None
    clean = text.lower().replace("ё", "е")
    tokens = re.findall(r"[а-я]+|\d+", clean)
    if not tokens:
        return None

    rubles = 0
    current = 0
    kopecks = 0
    saw_number = False
    in_kopecks = False

    for tok in tokens:
        if tok.startswith("рубл") or tok == "руб":
            rubles += current
            current = 0
            in_kopecks = True
            continue
        if tok.startswith("копе") or tok == "коп":
            if current and not kopecks:
                kopecks = current
                current = 0
            break
        if in_kopecks:
            if tok.isdigit():
                kopecks = int(tok)
                saw_number = True
            elif tok in _UNITS:
                current += _UNITS[tok]
                saw_number = True
            continue
        if tok in _UNITS:
            current += _UNITS[tok]
            saw_number = True
        elif tok in _SCALES:
            scale = _SCALES[tok]
            rubles += (current if current else 1) * scale
            current = 0
            saw_number = True

    if not saw_number:
        return None
    if not in_kopecks:
        rubles += current
    elif current and not kopecks:
        kopecks = current
    if kopecks >= 100:
        return None
    return round(rubles + kopecks / 100.0, 2)


# ---------------------------------------------------------------------------
# 3. Date Parser
# ---------------------------------------------------------------------------

def _parse_date(val: Any) -> tuple[dt.date | None, str | None]:
    if not val:
        return None, None
    s = str(val).strip()
    for pat, order in (
        (r"^(\d{4})-(\d{2})-(\d{2})$", "ymd"),
        (r"^(\d{2})\.(\d{2})\.(\d{4})$", "dmy"),
        (r"^(\d{2})/(\d{2})/(\d{4})$", "dmy"),
    ):
        m = re.match(pat, s)
        if m:
            a, b, c = int(m.group(1)), int(m.group(2)), int(m.group(3))
            y, mo, d = (a, b, c) if order == "ymd" else (c, b, a)
            try:
                return dt.date(y, mo, d), None
            except ValueError:
                return None, f"Несуществующая календарная дата: {s}"
    return None, None


# ---------------------------------------------------------------------------
# 4. Primary Accounting Document Validator
# ---------------------------------------------------------------------------

STANDARD_RU_VAT_RATES = (22.0, 20.0, 10.0, 7.0, 5.0, 0.0)


def validate_document(record: dict[str, Any], tol: float = 0.02) -> dict[str, Any]:
    """Run full deterministic Russian accounting & banking checks on an extracted record."""
    issues: list[dict[str, Any]] = []
    checks_passed: list[str] = []

    # 1) INN
    for field, label in (("supplier_inn", "ИНН поставщика"), ("customer_inn", "ИНН покупателя")):
        val = record.get(field)
        if val not in (None, ""):
            res = validate_ru_inn(val)
            if not res["valid"]:
                issues.append(_issue(res["code"], field, "error", f"{label}: {res['message']}"))
            else:
                checks_passed.append(f"{field}: OK ({res['digits']})")
        elif field == "supplier_inn":
            issues.append(_issue("INN_MISSING", field, "warning", f"{label}: не найден в документе"))

    # 2) KPP
    for kfield, ifield, label in (
        ("supplier_kpp", "supplier_inn", "КПП поставщика"),
        ("customer_kpp", "customer_inn", "КПП покупателя"),
    ):
        if record.get(kfield) not in (None, ""):
            res = validate_ru_kpp(record.get(kfield), record.get(ifield))
            if not res["valid"]:
                issues.append(_issue(res["code"], kfield, "error", f"{label}: {res['message']}"))
            elif res.get("warning"):
                issues.append(_issue(res["code"], kfield, "warning", f"{label}: {res['warning']}"))
            else:
                checks_passed.append(f"{kfield}: OK")

    # 3) OGRN / OGRNIP
    for field, label in (("supplier_ogrn", "ОГРН поставщика"), ("customer_ogrn", "ОГРН покупателя")):
        if record.get(field) not in (None, ""):
            res = validate_ru_ogrn(record.get(field))
            if not res["valid"]:
                issues.append(_issue(res["code"], field, "error", f"{label}: {res['message']}"))
            else:
                checks_passed.append(f"{field}: OK")

    # 4) Bank BIK + р/с + к/с (ЦБ РФ checksum)
    bik = record.get("supplier_bik")
    rs = record.get("supplier_account")
    ks = record.get("supplier_corr_account")
    if bik and rs:
        res = validate_ru_bik_account(bik, rs, is_corr=False)
        if not res["valid"]:
            issues.append(_issue(res["code"], "supplier_account", "error", res["message"]))
        else:
            checks_passed.append("supplier_account (ЦБ РФ БИК+р/с): OK")
    if bik and ks:
        res = validate_ru_bik_account(bik, ks, is_corr=True)
        if not res["valid"]:
            issues.append(_issue(res["code"], "supplier_corr_account", "error", res["message"]))
        else:
            checks_passed.append("supplier_corr_account (ЦБ РФ БИК+к/с): OK")

    # 5) Line items: sequence + qty * price == amount + sum
    items = record.get("items") or []
    sum_lines = 0.0
    counted_lines = 0
    seen_nums: list[int] = []
    for idx, item in enumerate(items, 1):
        row_no = item.get("row_no")
        if row_no is not None and str(row_no).strip().isdigit():
            seen_nums.append(int(str(row_no).strip()))
        qty = _to_float(item.get("qty"))
        price = _to_float(item.get("price"))
        amount = _to_float(item.get("amount"))
        if qty is not None and price is not None and amount is not None:
            expected = round(qty * price, 2)
            if abs(expected - amount) > tol:
                issues.append(_issue(
                    "LINE_MATH_MISMATCH",
                    f"items[{idx}]",
                    "error",
                    f"Строка {idx} ({str(item.get('name', ''))[:40]}): "
                    f"{qty} × {price:.2f} = {expected:.2f}, в документе {amount:.2f} "
                    f"(расхождение {amount - expected:+.2f})",
                ))
        if amount is not None:
            sum_lines += amount
            counted_lines += 1

    if seen_nums:
        expected_seq = list(range(1, len(seen_nums) + 1))
        if seen_nums != expected_seq:
            issues.append(_issue(
                "ROW_SEQUENCE_BROKEN",
                "items",
                "warning",
                f"Нарушена нумерация строк: найдено {seen_nums[:15]} вместо 1..{len(seen_nums)} (возможна пропущенная строка)",
            ))
        else:
            checks_passed.append(f"row_sequence (1..{len(seen_nums)}): OK")

    sum_lines = round(sum_lines, 2)
    subtotal = _to_float(record.get("subtotal"))
    vat = _to_float(record.get("vat"))
    vat_rate = _to_float(record.get("vat_rate"))
    total = _to_float(record.get("total"))

    # 6) Σ строк == итог (with or without VAT)
    if counted_lines > 0 and total is not None:
        diff_direct = round(total - sum_lines, 2)
        diff_with_vat = round(total - (sum_lines + (vat or 0.0)), 2) if vat is not None else diff_direct
        if abs(diff_direct) > tol and abs(diff_with_vat) > tol:
            issues.append(_issue(
                "TOTAL_SUM_MISMATCH",
                "total",
                "error",
                f"Σ строк ≠ итог: сумма строк = {sum_lines:.2f}"
                + (f" (+НДС {vat:.2f} = {sum_lines + vat:.2f})" if vat is not None else "")
                + f", итог в документе = {total:.2f} (расхождение {diff_direct:+.2f})",
            ))
        else:
            checks_passed.append(f"Σ строк ({sum_lines:.2f}) == итог: OK")

    # 7) Subtotal + VAT == Total
    if subtotal is not None and vat is not None and total is not None:
        expected_total = round(subtotal + vat, 2)
        if abs(expected_total - total) > tol:
            issues.append(_issue(
                "SUBTOTAL_VAT_MISMATCH",
                "subtotal+vat",
                "error",
                f"Без НДС ({subtotal:.2f}) + НДС ({vat:.2f}) = {expected_total:.2f} ≠ Итого ({total:.2f})",
            ))
        else:
            checks_passed.append("subtotal + vat == total: OK")

    # 8) VAT rate check (22/122 [2026], 20/120, 10/110, 7/107, 5/105, 0%)
    matched_vat_rate: float | None = None
    if vat is not None and total is not None and total > 0:
        if vat_rate is not None:
            expected_vat = round(total * vat_rate / (100.0 + vat_rate), 2)
            if abs(expected_vat - vat) > max(tol, 0.05):
                issues.append(_issue(
                    "VAT_RATE_MISMATCH",
                    "vat",
                    "error",
                    f"НДС по ставке {vat_rate:g}%: {total:.2f} × {vat_rate:g}/{100+vat_rate:g} = {expected_vat:.2f}, "
                    f"в документе {vat:.2f} (расхождение {vat - expected_vat:+.2f})",
                ))
            else:
                matched_vat_rate = vat_rate
                checks_passed.append(f"НДС {vat_rate:g}% ({vat:.2f}): OK")
        else:
            for r in STANDARD_RU_VAT_RATES:
                exp = round(total * r / (100.0 + r), 2)
                if abs(exp - vat) <= max(tol, 0.05):
                    matched_vat_rate = r
                    checks_passed.append(f"НДС соответствует ставке {r:g}% ({vat:.2f}): OK")
                    break
            if matched_vat_rate is None and vat > 0:
                candidates = ", ".join(
                    f"{r:g}%→{round(total * r / (100.0 + r), 2):.2f}" for r in (22.0, 20.0, 10.0)
                )
                issues.append(_issue(
                    "VAT_ANOMALY",
                    "vat",
                    "error",
                    f"НДС {vat:.2f} от итога {total:.2f} не совпадает ни с одной стандартной ставкой РФ ({candidates})",
                ))

    # 9) Amount in words vs numeric total
    words_raw = record.get("total_in_words")
    parsed_words = parse_ru_amount_words(words_raw)
    if words_raw and parsed_words is not None and total is not None:
        if abs(parsed_words - total) > tol:
            issues.append(_issue(
                "AMOUNT_WORDS_MISMATCH",
                "total_in_words",
                "error",
                f"Сумма прописью ({parsed_words:.2f}) ≠ сумма цифрами ({total:.2f}), расхождение {total - parsed_words:+.2f}",
            ))
        else:
            checks_passed.append(f"Сумма прописью == {total:.2f}: OK")

    # 10) Dates validity & chronology
    doc_dt, doc_err = _parse_date(record.get("doc_date"))
    if doc_err:
        issues.append(_issue("BAD_DATE", "doc_date", "error", doc_err))
    due_dt, due_err = _parse_date(record.get("due_date"))
    if due_err:
        issues.append(_issue("BAD_DATE", "due_date", "error", due_err))
    if doc_dt and due_dt and due_dt < doc_dt:
        issues.append(_issue(
            "DATE_CHRONOLOGY",
            "due_date",
            "warning",
            f"Срок оплаты ({due_dt}) раньше даты документа ({doc_dt})",
        ))

    error_n = sum(1 for i in issues if i["severity"] == "error")
    warn_n = sum(1 for i in issues if i["severity"] == "warning")
    return {
        "ok": error_n == 0,
        "verdict": "PASS" if (error_n == 0 and warn_n == 0) else ("REVIEW" if error_n == 0 else "FAIL"),
        "error_count": error_n,
        "warning_count": warn_n,
        "computed_lines_sum": sum_lines if counted_lines else None,
        "matched_vat_rate": matched_vat_rate,
        "parsed_amount_in_words": parsed_words,
        "checks_passed": checks_passed,
        "issues": issues,
    }


# ---------------------------------------------------------------------------
# 5. General Document / OCR Character-Sequence & Structure Validators
# ---------------------------------------------------------------------------

_CYR = set("абвгдеёжзийклмнопрстуфхцчшщъыьэюяАБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯѣѢіІѳѲѵѴ")
_LAT = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
_GARBLE_RE = re.compile(r"[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f]")
_NUM_GARBLE_RE = re.compile(r"(?<!\w)(?:\d+[OolIЗБ]+[\d.,]*|[OolIЗБ]+\d+[.,]\d+)(?!\w)")
_BROKEN_HYPHEN_RE = re.compile(r"[а-яА-Яa-zA-Z]{2,}-\s+[а-яa-z]{2,}")
_NUM_TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)?")


def _repetition_ratio(text: str) -> float:
    words = text.split()
    if len(words) < 30:
        return 0.0
    grams = [" ".join(words[i : i + 6]) for i in range(len(words) - 5)]
    top = Counter(grams).most_common(1)[0][1]
    return top / max(len(grams), 1)


def validate_document_text(markdown: str, page_markdowns: dict[int, str] | None = None) -> dict[str, Any]:
    """Deterministic OCR character-sequence, heading, table, and structural audit."""
    issues: list[dict[str, Any]] = []
    checks_passed: list[str] = []
    lines = markdown.splitlines()

    # 1) Encoding / replacement / control chars
    garbles = _GARBLE_RE.findall(markdown)
    if garbles:
        issues.append(_issue("GARBLED_CHARS", "text", "error", f"Найдено {len(garbles)} битых/управляющих символов (U+FFFD и др.)"))
    else:
        checks_passed.append("encoding_clean: OK")

    # 2) Mixed-script homoglyphs inside words (e.g. Latin 'e'/'o'/'a' inside Cyrillic words)
    mixed_words: list[str] = []
    for tok in re.findall(r"[A-Za-zА-Яа-яЁёѣѢіІ]{3,}", markdown):
        has_cyr = any(c in _CYR for c in tok)
        has_lat = any(c in _LAT for c in tok)
        if has_cyr and has_lat:
            mixed_words.append(tok)
    if mixed_words:
        uniq = list(dict.fromkeys(mixed_words))
        issues.append(_issue(
            "MIXED_SCRIPT_HOMOGLYPHS",
            "text",
            "warning" if len(uniq) <= 3 else "error",
            f"Смешение кириллицы и латиницы внутри {len(mixed_words)} слов(а): {', '.join(uniq[:8])}",
            details=uniq[:20],
        ))
    else:
        checks_passed.append("no_mixed_script_homoglyphs: OK")

    # 3) Suspicious letters inside numbers (e.g. 1O0, 8 6ЗЗ,44)
    bad_nums = _NUM_GARBLE_RE.findall(markdown)
    if bad_nums:
        issues.append(_issue(
            "GARBLED_NUMBERS",
            "numbers",
            "error",
            f"Подозрительные буквы внутри чисел ({len(bad_nums)}): {', '.join(bad_nums[:8])}",
            details=bad_nums[:20],
        ))
    else:
        checks_passed.append("numbers_clean: OK")

    # 4) VLM repetition / degeneration loop
    rep = _repetition_ratio(markdown)
    if rep > 0.10:
        issues.append(_issue("REPETITION_LOOP", "text", "error", f"Подозрение на зацикливание VLM (repetition={rep:.2f})"))
    else:
        checks_passed.append("no_repetition_loop: OK")

    # 5) Broken hyphenations ("инфор- мация")
    broken_hy = _BROKEN_HYPHEN_RE.findall(markdown)
    if len(broken_hy) >= 3:
        issues.append(_issue(
            "BROKEN_HYPHENATION",
            "text",
            "warning",
            f"Найдено {len(broken_hy)} разорванных переносов с пробелом (напр.: {', '.join(broken_hy[:4])})",
        ))

    # 6) Heading hierarchy & formatting
    prev_lvl = 0
    heading_jumps: list[str] = []
    long_headings: list[str] = []
    empty_headings = 0
    heading_count = 0
    in_code = False
    for idx, ln in enumerate(lines, 1):
        s = ln.strip()
        if s.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        m = re.match(r"^(#{1,6})(?:\s+(.*))?$", s)
        if m:
            heading_count += 1
            lvl = len(m.group(1))
            title = (m.group(2) or "").strip()
            if not title:
                empty_headings += 1
            elif len(title) > 180:
                long_headings.append(f"L{idx}({len(title)}c)")
            if prev_lvl and lvl > prev_lvl + 1:
                heading_jumps.append(f"L{idx}:H{prev_lvl}->H{lvl}")
            prev_lvl = lvl

    if in_code:
        issues.append(_issue("UNCLOSED_CODE_FENCE", "structure", "error", "Незакрытый блок кода ``` в Markdown"))
    if markdown.count("$$") % 2 != 0:
        issues.append(_issue("UNCLOSED_MATH_BLOCK", "structure", "warning", "Нечётное количество разделителей формул $$"))
    if empty_headings:
        issues.append(_issue("EMPTY_HEADINGS", "headings", "warning", f"Пустых заголовков: {empty_headings}"))
    if heading_jumps:
        issues.append(_issue("HEADING_LEVEL_JUMP", "headings", "warning", f"Скачки уровней заголовков: {', '.join(heading_jumps[:6])}"))
    if long_headings:
        issues.append(_issue("LONG_HEADINGS", "headings", "warning", f"Слишком длинные заголовки (возможно абзац): {', '.join(long_headings[:5])}"))
    if not any(i["field"] == "headings" for i in issues):
        checks_passed.append(f"headings ({heading_count}): OK")

    # 7) Markdown table column consistency
    in_table = False
    tbl_cols: list[int] = []
    ragged_tables = 0
    table_count = 0
    for ln in lines + [""]:
        s = ln.strip()
        if s.startswith("|") and s.endswith("|"):
            if not in_table:
                in_table = True
                table_count += 1
                tbl_cols = []
            tbl_cols.append(s.count("|") - 1)
        elif in_table:
            in_table = False
            if len(set(tbl_cols)) > 1:
                ragged_tables += 1
    if ragged_tables:
        issues.append(_issue("RAGGED_TABLES", "tables", "error", f"Сломанная структура колонок в {ragged_tables} из {table_count} таблиц"))
    elif table_count:
        checks_passed.append(f"tables ({table_count}): OK")

    # 8) Per-page completeness / sudden drops
    if page_markdowns and len(page_markdowns) >= 2:
        lengths = [len(v.strip()) for v in page_markdowns.values()]
        med = sorted(lengths)[len(lengths) // 2]
        empty_pages = [p for p, v in sorted(page_markdowns.items()) if len(v.strip()) < 20]
        if empty_pages:
            issues.append(_issue("EMPTY_PAGES", "pages", "warning", f"Почти пустые страницы (<20 символов): {empty_pages[:10]}"))
        if med >= 400:
            drop_pages = [p for p, v in sorted(page_markdowns.items()) if 20 <= len(v.strip()) < med * 0.15]
            if drop_pages:
                issues.append(_issue("PAGE_TEXT_DROP", "pages", "warning", f"Резкое падение объёма текста (<15% медианы) на стр.: {drop_pages[:10]}"))

    error_n = sum(1 for i in issues if i["severity"] == "error")
    warn_n = sum(1 for i in issues if i["severity"] == "warning")
    return {
        "ok": error_n == 0,
        "verdict": "PASS" if (error_n == 0 and warn_n == 0) else ("REVIEW" if error_n == 0 else "FAIL"),
        "error_count": error_n,
        "warning_count": warn_n,
        "stats": {
            "chars": len(markdown),
            "words": len(markdown.split()),
            "headings": heading_count,
            "tables": table_count,
            "numbers": len(_NUM_TOKEN_RE.findall(markdown)),
        },
        "checks_passed": checks_passed,
        "issues": issues,
    }


def validate_cross_readings(
    mode_a: str,
    pages_a: dict[int, str],
    mode_b: str,
    pages_b: dict[int, str],
) -> dict[str, Any]:
    """Compare two independent OCR readings page-by-page to surface disagreements."""
    all_pages = sorted(set(pages_a.keys()) | set(pages_b.keys()))
    per_page: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []

    for pno in all_pages:
        ta = pages_a.get(pno, "")
        tb = pages_b.get(pno, "")
        na, nb = " ".join(ta.split()), " ".join(tb.split())
        sim = difflib.SequenceMatcher(None, na, nb, autojunk=False).ratio()
        nums_a = Counter(_NUM_TOKEN_RE.findall(ta))
        nums_b = Counter(_NUM_TOKEN_RE.findall(tb))
        only_a = sorted((nums_a - nums_b).elements())
        only_b = sorted((nums_b - nums_a).elements())
        rows_a = sum(1 for ln in ta.splitlines() if ln.strip().startswith("|") and ln.strip().endswith("|"))
        rows_b = sum(1 for ln in tb.splitlines() if ln.strip().startswith("|") and ln.strip().endswith("|"))

        per_page.append({
            "page": pno,
            f"chars_{mode_a}": len(ta),
            f"chars_{mode_b}": len(tb),
            "similarity": round(sim, 4),
            f"table_rows_{mode_a}": rows_a,
            f"table_rows_{mode_b}": rows_b,
            f"numbers_only_{mode_a}": only_a[:20],
            f"numbers_only_{mode_b}": only_b[:20],
        })
        if only_a or only_b:
            issues.append(_issue(
                "CROSS_READ_NUMBER_DIFF",
                f"page_{pno}",
                "warning",
                f"Стр. {pno}: расхождение чисел между {mode_a} ({only_a[:6]}) и {mode_b} ({only_b[:6]})",
            ))
        if abs(rows_a - rows_b) >= 2:
            issues.append(_issue(
                "CROSS_READ_TABLE_DIFF",
                f"page_{pno}",
                "warning",
                f"Стр. {pno}: разное число строк таблицы ({mode_a}={rows_a}, {mode_b}={rows_b})",
            ))
        if sim < 0.85 and max(len(na), len(nb)) > 50:
            issues.append(_issue(
                "CROSS_READ_LOW_SIMILARITY",
                f"page_{pno}",
                "warning",
                f"Стр. {pno}: низкое совпадение текстов {mode_a} vs {mode_b} (sim={sim:.3f})",
            ))

    avg_sim = sum(p["similarity"] for p in per_page) / max(len(per_page), 1)
    return {
        "mode_a": mode_a,
        "mode_b": mode_b,
        "pages": len(all_pages),
        "avg_similarity": round(avg_sim, 4),
        "disagreement_count": len(issues),
        "per_page": per_page,
        "issues": issues,
    }
