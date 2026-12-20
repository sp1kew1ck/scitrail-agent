"""One measured OpenAI-compatible transport for all experiment arms."""
import json
import os
import time
import urllib.error
import urllib.request

from .agent import atomic
from .model import LOCAL_URL, parse_object
from .repository import digest

DEFAULT_MODEL = "qwen3.5-9b"
BUDGET = {"requests": 32, "context": 32768, "max_output": 4096,
          "seconds": 3600, "temperature": 0, "seed": 42}


class StopRun(RuntimeError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def endpoint():
    return os.environ.get("SCITRAIL_LOCAL_URL", LOCAL_URL).rstrip("/")


def model_id():
    return os.environ.get("SCITRAIL_LOCAL_MODEL", DEFAULT_MODEL)


def request_headers():
    key = os.environ.get("SCITRAIL_LOCAL_API_KEY")
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return headers


def preflight(url, model):
    request = urllib.request.Request(f"{url}/models", headers=request_headers())
    with urllib.request.urlopen(request, timeout=10) as handle:
        models = json.load(handle)["data"]
    entry = next((item for item in models if item["id"] == model), None)
    if entry is None:
        raise StopRun("model_mismatch", f"Endpoint must serve {model}.")
    return {key: value for key, value in (entry.get("meta") or {}).items()
            if key in {"n_ctx", "n_params", "ftype", "size"}}


class LocalModel:
    def __init__(self, url, path, budget=BUDGET, previous_seconds=0, *, model=None):
        self.url, self.path, self.budget = url, path, dict(budget)
        self.model_id = model if model is not None else model_id()
        self.started = time.monotonic()
        self.previous_seconds = previous_seconds
        self.attempts = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        for item in self.attempts:
            if item["status"] == "pending":
                item["status"] = "interrupted"
        atomic(path, self.attempts)

    def elapsed(self):
        return round(time.monotonic() - self.started + self.previous_seconds, 3)

    def complete(self, messages, *, structured=False):
        params = {
            "model": self.model_id, "messages": messages, "max_tokens": self.budget["max_output"],
            "temperature": self.budget["temperature"], "seed": self.budget["seed"],
            "enable_thinking": False, "chat_template_kwargs": {"enable_thinking": False},
        }
        if structured:
            params["response_format"] = {"type": "json_object"}
        req = urllib.request.Request(
            f"{self.url}/chat/completions", data=json.dumps(params).encode(),
            headers=request_headers(), method="POST",
        )
        for retry in range(2):
            remaining = self.budget["seconds"] - self.elapsed()
            if len(self.attempts) >= self.budget["requests"] or remaining <= 0:
                raise StopRun("budget_exhausted", "The per-case request or time budget is exhausted.")
            record = {"number": len(self.attempts) + 1, "status": "pending",
                      "request_digest": digest(params), "started_at_seconds": self.elapsed()}
            self.attempts.append(record)
            atomic(self.path, self.attempts)
            started = time.monotonic()
            try:
                with urllib.request.urlopen(req, timeout=min(180, remaining)) as handle:
                    body = json.load(handle)
            except (OSError, ValueError) as error:
                code = getattr(error, "code", None)
                record.update(status="http_error" if code else "transport_error", http_status=code)
                if code and code < 500 and code != 429:
                    raise StopRun("transport_error", f"Model endpoint rejected the request (HTTP {code}).") from None
            else:
                usage = body.get("usage") or {}
                record.update(served_model=body.get("model"), usage=usage, response=body)
                if record["served_model"] != self.model_id:
                    record["status"] = "model_mismatch"
                    raise StopRun("model_mismatch", "The response reports a different model ID.")
                if not all(type(usage.get(key)) is int and usage[key] >= 0
                           for key in ("prompt_tokens", "completion_tokens")):
                    record["status"] = "missing_usage"
                    raise StopRun("missing_usage", "The server did not report token usage.")
                record["status"] = "ok"
                return body
            finally:
                record["seconds"] = round(time.monotonic() - started, 3)
                atomic(self.path, self.attempts)
            if retry == 0:
                time.sleep(min(1, max(0, self.budget["seconds"] - self.elapsed())))
        raise StopRun("transport_error", "The model request failed twice.")

    def request(self, model, messages):
        if model != self.model_id:
            raise StopRun("model_mismatch", "This entry point uses the configured local model.")
        body = self.complete(messages, structured=True)
        choice = body["choices"][0]
        content = choice.get("message", {}).get("content")
        return {
            "model": self.model_id, "served_model": body["model"], "usage": body["usage"],
            "seconds": self.attempts[-1]["seconds"], "finish_reason": choice.get("finish_reason"),
            "content": content, "answer": parse_object(content),
        }
