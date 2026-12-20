"""OpenAI-compatible transport and persistent per-version quota."""

import json
import os
import sqlite3
import time
import urllib.error
import urllib.request
import uuid
from contextlib import contextmanager
from pathlib import Path

LOCAL = "qwen3.8-27b"
CLOUD_MODEL = "qwen4-max"
CLOUD_TARIFF = (10, 30)
LOCAL_URL = "http://127.0.0.1:27878/v1"
CLOUD_URL = "https://llm-dp5wvm5grwy9hkh2.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"


class QuotaExhausted(RuntimeError):
    pass


class TransportError(RuntimeError):
    pass


class Ledger:
    def __init__(self, path: Path, limit: int = 1_000_000):
        self.path, self.limit = path, limit
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS calls (
                id TEXT PRIMARY KEY, model TEXT NOT NULL, reserved INTEGER NOT NULL,
                used INTEGER, state TEXT NOT NULL
            )""")
            db.execute("CREATE TABLE IF NOT EXISTS exhausted (model TEXT PRIMARY KEY)")

    @contextmanager
    def connect(self):
        connection = sqlite3.connect(self.path, timeout=20)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def remaining(self, db, model):
        if db.execute("SELECT 1 FROM exhausted WHERE model=?", (model,)).fetchone():
            return 0
        total = db.execute(
            "SELECT COALESCE(SUM(COALESCE(used,reserved)),0) FROM calls WHERE model=?",
            (model,),
        ).fetchone()[0]
        return max(0, self.limit - total)

    def choose(self, envelope):
        with self.connect() as db:
            if self.remaining(db, CLOUD_MODEL) >= envelope:
                return CLOUD_MODEL
        raise QuotaExhausted(f"Insufficient remaining allowance for {CLOUD_MODEL}")

    def reserve(self, model, tokens):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if self.remaining(db, model) < tokens:
                raise QuotaExhausted(f"Insufficient remaining allowance for {model}")
            key = uuid.uuid4().hex
            db.execute("INSERT INTO calls VALUES(?,?,?,NULL,'pending')", (key, model, tokens))
        return key

    def close(self, key, used, state):
        with self.connect() as db:
            db.execute("UPDATE calls SET used=?, state=? WHERE id=?", (used, state, key))

    def exhaust(self, model):
        with self.connect() as db:
            db.execute("INSERT OR IGNORE INTO exhausted VALUES(?)", (model,))

    def summary(self):
        with self.connect() as db:
            return {CLOUD_MODEL: {
                "remaining": self.remaining(db, CLOUD_MODEL),
                "limit": self.limit,
                "states": dict(db.execute(
                    "SELECT state, COUNT(*) FROM calls WHERE model=? GROUP BY state", (CLOUD_MODEL,)
                )),
            }}


def parse_object(content):
    if not isinstance(content, str):
        return None
    payload = content.strip()
    if payload.startswith("~~~") or payload.startswith(chr(96) * 3):
        payload = payload.split("\n", 1)[-1].rsplit(payload[:3], 1)[0].strip()
    try:
        result = json.loads(payload)
    except ValueError:
        # Some OpenAI-compatible local servers add textual tool-call wrappers.
        if "<tool_call>" not in payload:
            return None
        try:
            result = json.loads(payload.split("<tool_call>", 1)[1].split("</tool_call>", 1)[0].strip())
        except ValueError:
            return None
    return result if isinstance(result, (dict, list)) else None


class Models:
    def __init__(self, ledger, temperature=0.0, max_output=500):
        self.ledger, self.temperature, self.max_output = ledger, temperature, max_output

    def reservation(self, messages):
        # Allow at least one token per UTF-8 byte plus the protocol framing.
        return sum(len(m["content"].encode("utf-8")) for m in messages) + self.max_output + 128

    def request(self, model, messages):
        if model not in (LOCAL, CLOUD_MODEL):
            raise TransportError("Unsupported model for this submission.")
        strong = model == CLOUD_MODEL
        url = CLOUD_URL if strong else os.environ.get("SCITRAIL_LOCAL_URL", LOCAL_URL)
        headers = {"Content-Type": "application/json"}
        if strong:
            key = os.environ.get("DASHSCOPE_API_KEY")
            if not key:
                raise TransportError("DASHSCOPE_API_KEY is absent from the process environment.")
            headers["Authorization"] = f"Bearer {key}"
        payload = {
            "model": model, "messages": messages, "max_tokens": self.max_output,
            "temperature": self.temperature, "enable_thinking": False,
        }
        if not strong:
            payload["response_format"] = {"type": "json_object"}
        reserved = self.reservation(messages)
        attempts = []
        for attempt in range(3):
            reservation = self.ledger.reserve(model, reserved) if strong else None
            req = urllib.request.Request(
                f"{url.rstrip('/')}/chat/completions",
                data=json.dumps(payload, ensure_ascii=False).encode(), headers=headers, method="POST",
            )
            start = time.monotonic()
            try:
                with urllib.request.urlopen(req, timeout=120) as handle:
                    body = json.load(handle)
            except urllib.error.HTTPError as error:
                try:
                    error_payload = json.load(error)
                    code = str(error_payload.get("error", {}).get("code") or error_payload.get("code") or "")
                    message = str(error_payload.get("error", {}).get("message") or error_payload.get("message") or "").lower()
                except (ValueError, OSError):
                    code, message = "", ""
                if reservation:
                    # 4xx responses rejected before completion can release their reservation.
                    self.ledger.close(reservation, 0 if error.code < 500 else None, f"http_{error.code}")
                attempts.append({"http_status": error.code, "code": code})
                quota = code.lower() in {
                    "freequotaexhausted", "free_quota_exhausted", "freequotaexceeded", "arrearage",
                } or any(phrase in message for phrase in (
                    "free quota exhausted", "free quota has been exhausted", "免费额度已用完", "免费额度已耗尽"
                ))
                if strong and quota:
                    self.ledger.exhaust(model)
                    raise QuotaExhausted(f"Provider rejected {model} because its allowance is unavailable.")
                if error.code != 429 and error.code < 500:
                    raise TransportError(f"{model} HTTP {error.code} ({code})") from None
            except (OSError, ValueError):
                if reservation:
                    self.ledger.close(reservation, None, "unknown")
                attempts.append({"transport": "response_unavailable"})
            else:
                usage = body.get("usage") or {}
                if reservation:
                    used = usage.get("total_tokens")
                    if used is None and "prompt_tokens" in usage and "completion_tokens" in usage:
                        used = usage["prompt_tokens"] + usage["completion_tokens"]
                    self.ledger.close(reservation, used, "settled" if used is not None else "unknown")
                if strong and body.get("model") != CLOUD_MODEL:
                    raise TransportError(f"Cloud response did not confirm {CLOUD_MODEL}.")
                choices = body.get("choices") or []
                choice = choices[0] if choices else {}
                content = (choice.get("message") or {}).get("content")
                return {
                    "model": model, "served_model": body.get("model"), "usage": usage,
                    "seconds": round(time.monotonic() - start, 3), "attempts": attempts,
                    "finish_reason": choice.get("finish_reason"), "content": content,
                    "answer": parse_object(content),
                }
            if attempt < 2:
                time.sleep(2 ** attempt)
        raise TransportError(f"{model} failed after {len(attempts)} attempts: {attempts}")
