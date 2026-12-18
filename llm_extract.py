"""Local LLM structured extraction supporting both single-read and dual-read (Reading 1 + Reading 2) cross-check."""
from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from validators import validate_document

DEFAULT_BASE_URL = os.environ.get("LOCAL_LLM_URL", "http://127.0.0.1:8080/v1")
DEFAULT_MODEL = os.environ.get("LOCAL_LLM_MODEL", "Youssofal/Qwen3.6-35B-A3B-Abliterated-Heretic-MLX-4bit")


def _resolve_mlx_server_bin() -> Path | None:
    env_bin = os.environ.get("MLX_SERVER_BIN")
    if env_bin:
        p = Path(env_bin).expanduser()
        if p.exists():
            return p
    found = shutil.which("mlx_lm.server")
    return Path(found) if found else None


def _server_alive(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/models", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class OnDemandLlmServer:
    """Context manager: uses an existing server if reachable, otherwise spawns mlx_lm.server
    on an ephemeral localhost port and ALWAYS terminates it on exit so 0 GB remains in RAM."""

    def __init__(self, base_url: str = DEFAULT_BASE_URL, model: str = DEFAULT_MODEL, startup_timeout: float = 120.0):
        self.requested_url = base_url
        self.base_url = base_url
        self.model = model
        self.startup_timeout = startup_timeout
        self._proc: subprocess.Popen | None = None

    def __enter__(self) -> str:
        if _server_alive(self.requested_url):
            return self.requested_url
        mlx_bin = _resolve_mlx_server_bin()
        if mlx_bin is None:
            raise RuntimeError(
                f"LLM server not running at {self.requested_url} and mlx_lm.server not found in PATH or MLX_SERVER_BIN"
            )
        port = _free_port()
        self.base_url = f"http://127.0.0.1:{port}/v1"
        env = os.environ.copy()
        if os.environ.get("HF_HUB_OFFLINE") is not None:
            env["HF_HUB_OFFLINE"] = os.environ["HF_HUB_OFFLINE"]
        self._proc = subprocess.Popen(
            [
                str(mlx_bin),
                "--model", self.model,
                "--host", "127.0.0.1",
                "--port", str(port),
                "--temp", "0.0",
                "--max-tokens", "4096",
                "--chat-template-args", '{"enable_thinking":false}',
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
        )
        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(f"On-demand mlx_lm.server exited early with code {self._proc.returncode}")
            if _server_alive(self.base_url):
                return self.base_url
            time.sleep(0.5)
        self.close()
        raise RuntimeError(f"On-demand mlx_lm.server did not start within {self.startup_timeout:.0f}s")

    def close(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=10)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None

    def __exit__(self, *_: object) -> None:
        self.close()

SCHEMA_PROMPT = """Схема JSON (строго без markdown-обёрток и комментариев):
{
  "doc_type": "счёт | акт | УПД | накладная | квитанция | платёжка | договор | другое",
  "doc_number": "string | null",
  "doc_date": "YYYY-MM-DD | string | null",
  "due_date": "YYYY-MM-DD | string | null",
  "supplier_name": "string | null",
  "supplier_inn": "string | null",
  "supplier_kpp": "string | null",
  "supplier_ogrn": "string | null",
  "supplier_bik": "string | null",
  "supplier_account": "string | null",
  "supplier_corr_account": "string | null",
  "customer_name": "string | null",
  "customer_inn": "string | null",
  "customer_kpp": "string | null",
  "customer_ogrn": "string | null",
  "currency": "RUB | USD | EUR | string | null",
  "vat_rate": number | null,
  "subtotal": "number | null (ТОЛЬКО если сумма без НДС указана отдельно; если указано 'В том числе НДС' и отдельной суммы без НДС нет — null)",
  "vat": number | null,
  "total": number | null,
  "total_in_words": "string | null",
  "items": [
    {"row_no": integer | null, "name": "string", "qty": number | null, "unit": "string | null", "price": number | null, "amount": number | null}
  ],
  "ocr_disagreements": [
    {"field": "string", "read1": "string", "read2": "string", "chosen": "string", "reason": "string"}
  ] (включай ТОЛЬКО реальные расхождения между Чтением 1 и Чтением 2; совпадения сюда не пиши)
}"""

SINGLE_SYSTEM = (
    "Ты точный бухгалтерский экстрактор. На вход подаётся текст документа в Markdown после OCR.\n"
    "Извлеки поля строго в JSON. НИКОГДА не дописывай и не «чисти» цифры по памяти: переписывай ИНН, КПП, БИК, счета, "
    "суммы, сумму прописью и строки буквально из документа, чтобы код-валидатор поймал реальные ошибки.\n\n"
    + SCHEMA_PROMPT
)

DUAL_SYSTEM = (
    "Ты точный бухгалтерский экстрактор и сверщик двух независимых OCR-чтений одного документа.\n"
    "На вход подаются Чтение 1 (нейросетевой VLM Docling V2) и Чтение 2 (классический Docling / Apple Vision — другой метод, другие ошибки).\n"
    "Правила:\n"
    "1. Сравни оба чтения по каждому реквизиту (ИНН, КПП, ОГРН, БИК, р/с, к/с, даты, строки таблицы, НДС, итого, сумма прописью).\n"
    "2. Если чтения совпадают — бери это значение.\n"
    "3. Если чтения расходятся (например, одно потеряло строку или исказило цифру) — выбери более полный/согласованный вариант "
    "и ОБЯЗАТЕЛЬНО запиши расхождение в массив ocr_disagreements.\n"
    "4. НИКОГДА не подгоняй суммы и не выдумывай недостающую цифру в ИНН/счёте — если ошибка есть в самом документе (в обоих чтениях), "
    "перепиши её буквально, чтобы детерминированный код-валидатор поймал ошибку!\n\n"
    + SCHEMA_PROMPT
)


def _extract_json_block(text: str) -> dict[str, Any]:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    start = s.find("{")
    end = s.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"No JSON object found in LLM output: {text[:300]}")
    return json.loads(s[start : end + 1])


def _call_llm(system_prompt: str, user_prompt: str, base_url: str, model: str) -> dict[str, Any]:
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 4096,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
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
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Local LLM server unreachable at {base_url}: {exc}") from exc

    content = data["choices"][0]["message"]["content"]
    return _extract_json_block(content)


def extract_fields(
    markdown: str,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
    max_chars: int = 24000,
) -> dict[str, Any]:
    record = _call_llm(SINGLE_SYSTEM, f"Извлеки JSON из документа:\n\n{markdown[:max_chars]}", base_url, model)
    validation = validate_document(record)
    return {"mode": "single", "record": record, "validation": validation, "model": model}


def extract_fields_dual(
    read1_label: str,
    read1_markdown: str,
    read2_label: str,
    read2_markdown: str,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
    max_chars_each: int = 16000,
) -> dict[str, Any]:
    """Dual-read extraction matching: (Docling V2 + Classic Docling) -> Local LLM -> Deterministic Checks."""
    user_prompt = (
        f"=== ЧТЕНИЕ 1 ({read1_label}) ===\n{read1_markdown[:max_chars_each]}\n\n"
        f"=== ЧТЕНИЕ 2 ({read2_label}) ===\n{read2_markdown[:max_chars_each]}\n\n"
        "Сверь оба чтения и верни единый JSON по схеме."
    )
    record = _call_llm(DUAL_SYSTEM, user_prompt, base_url, model)
    validation = validate_document(record)
    return {
        "mode": "dual",
        "read1": read1_label,
        "read2": read2_label,
        "record": record,
        "validation": validation,
        "model": model,
    }
