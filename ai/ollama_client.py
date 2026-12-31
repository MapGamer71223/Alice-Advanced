"""Ollama client: streaming chat with tool calls, health checks, model selection.

Replaces ai_connector.py. Differences that matter:
  * errors are RAISED (OllamaError) instead of being yielded as fake assistant text,
    so an outage is never spoken aloud or saved into memory as something Alice "said"
  * proper NDJSON line parsing (iter_lines) instead of hand-rolled buffer decoding
  * explicit num_ctx / keep_alive; `think` off for thinking models
  * cancellation closes the HTTP stream immediately
  * native tool-calling (/api/chat `tools`) when the model supports it
"""
from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import dataclass, field
from typing import Iterator, List, Optional

import requests

_LOG = logging.getLogger(__name__)

THINKING_FAMILIES = ("qwen3", "deepseek-r1", "gpt-oss", "magistral")
TOOL_FAMILIES = ("qwen3", "qwen2.5", "llama3.1", "llama3.2", "llama3.3", "mistral", "gpt-oss", "gemma4", "granite")


class OllamaError(RuntimeError):
    """Raised for any failure talking to Ollama. str(exc) is safe to show a user."""


@dataclass
class StreamEvent:
    kind: str                      # "content" | "tool_calls" | "done"
    text: str = ""
    tool_calls: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)


class ThinkStripper:
    """Removes <think>...</think> blocks from a token stream (older Ollama / models that inline them)."""

    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self):
        self._buf = ""
        self._in_think = False

    def feed(self, piece: str) -> str:
        self._buf += piece
        out = []
        while True:
            if self._in_think:
                end = self._buf.find(self.CLOSE)
                if end == -1:
                    self._buf = self._buf[-len(self.CLOSE):]   # keep a tail that might be a partial tag
                    return "".join(out)
                self._buf = self._buf[end + len(self.CLOSE):].lstrip("\n")
                self._in_think = False
            else:
                start = self._buf.find(self.OPEN)
                if start == -1:
                    keep = len(self.OPEN) - 1                  # hold back a possible partial "<think"
                    if len(self._buf) > keep:
                        out.append(self._buf[:-keep])
                        self._buf = self._buf[-keep:]
                    return "".join(out)
                out.append(self._buf[:start])
                self._buf = self._buf[start + len(self.OPEN):]
                self._in_think = True

    def flush(self) -> str:
        rest = "" if self._in_think else self._buf
        self._buf = ""
        return rest


class OllamaClient:
    def __init__(self, config, background: bool = False):
        """background=True: a tiny CPU-only model for housekeeping (fact extraction, summaries)."""
        self.cfg = config
        self.background = background
        self._pinned = config.bg_model if background else config.model
        self._preference = config.bg_preference if background else config.model_preference
        self._session = requests.Session()
        self._model: Optional[str] = self._pinned
        self._caps: dict = {}
        self.busy = threading.Event()          # set while a user-facing generation is running

    # ── basics ────────────────────────────────────────────────────────────
    @property
    def base(self) -> str:
        return self.cfg.ollama_url.rstrip("/")

    def is_up(self, timeout: float = 2.0) -> bool:
        try:
            return self._session.get(self.base + "/api/tags", timeout=timeout).ok
        except requests.RequestException:
            return False

    def list_models(self) -> List[str]:
        try:
            r = self._session.get(self.base + "/api/tags", timeout=5)
            r.raise_for_status()
            return [m["name"] for m in r.json().get("models", [])]
        except Exception as exc:
            raise OllamaError(f"Can't reach Ollama at {self.base} ({exc}). Is `ollama serve` running?") from exc

    @property
    def model(self) -> str:
        if not self._model:
            self._model = self.pick_model()
        return self._model

    def pick_model(self) -> str:
        installed = self.list_models()
        if not installed:
            raise OllamaError("Ollama has no models installed. Try: ollama pull qwen3:4b")
        if self._pinned:
            return self._pinned
        for pref in self._preference:
            p = pref.lower()
            for name in installed:
                n = name.lower()
                if n == p or n == p + ":latest" or (":" not in p and n.startswith(p + ":")):
                    _LOG.info("Selected model %s", name)
                    return name
        if self.background:      # never silently run a big model on the CPU
            raise OllamaError("No small background model installed. Try: ollama pull qwen3:1.7b")
        _LOG.warning("None of the preferred models are installed; using %s", installed[0])
        return installed[0]

    def capabilities(self, model: Optional[str] = None) -> set:
        model = model or self.model
        if model in self._caps:
            return self._caps[model]
        caps: set = set()
        try:
            r = self._session.post(self.base + "/api/show", json={"model": model}, timeout=5)
            r.raise_for_status()
            caps = set(r.json().get("capabilities") or [])
        except Exception:
            pass
        if not caps:                               # older Ollama: fall back to family names
            base = model.lower()
            if base.startswith(TOOL_FAMILIES):
                caps.add("tools")
            if base.startswith(THINKING_FAMILIES):
                caps.add("thinking")
        self._caps[model] = caps
        return caps

    def supports_tools(self) -> bool:
        return "tools" in self.capabilities()

    def warm(self) -> None:
        """Load the model into memory without generating anything (no messages => load only)."""
        try:
            self._session.post(self.base + "/api/chat",
                               json={"model": self.model, "keep_alive": self.cfg.keep_alive},
                               timeout=60)
        except Exception as exc:
            _LOG.warning("Model warm-up failed: %s", exc)

    # ── chat ──────────────────────────────────────────────────────────────
    def _payload(self, messages, tools, stream, json_schema=None, temperature=None):
        opts = {
            "temperature": self.cfg.temperature if temperature is None else temperature,
            "top_p": self.cfg.top_p,
            "num_ctx": self.cfg.num_ctx,
            "num_predict": self.cfg.num_predict,
            "repeat_penalty": 1.1,
        }
        p = {"model": self.model, "messages": messages, "stream": stream,
             "options": opts, "keep_alive": self.cfg.keep_alive}
        if tools:
            p["tools"] = tools
        if json_schema is not None:
            p["format"] = json_schema
        if self.background:
            opts["num_gpu"] = 0                       # CPU only: zero VRAM, the main model keeps the GPU
            opts["num_ctx"] = self.cfg.bg_num_ctx
            if self.cfg.bg_threads > 0:
                opts["num_thread"] = self.cfg.bg_threads
            p["keep_alive"] = self.cfg.bg_keep_alive
        if "thinking" in self.capabilities():
            p["think"] = False if self.background else bool(self.cfg.think)
        return p

    def chat_stream(self, messages: list, tools: Optional[list] = None,
                    cancel: Optional[threading.Event] = None) -> Iterator[StreamEvent]:
        payload = self._payload(messages, tools, True)
        stripper = ThinkStripper()
        resp = None
        try:
            resp = self._post_stream(payload)
            tool_calls: list = []
            for line in resp.iter_lines(decode_unicode=True):
                if cancel is not None and cancel.is_set():
                    return
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    _LOG.debug("Skipping non-JSON stream line: %r", line[:80])
                    continue
                if "error" in data:
                    raise OllamaError(str(data["error"]))
                msg = data.get("message") or {}
                piece = msg.get("content") or ""
                if piece:
                    piece = stripper.feed(piece)
                    if piece:
                        yield StreamEvent("content", text=piece)
                if msg.get("tool_calls"):
                    tool_calls.extend(msg["tool_calls"])
                if data.get("done"):
                    tail = stripper.flush()
                    if tail:
                        yield StreamEvent("content", text=tail)
                    if tool_calls:
                        yield StreamEvent("tool_calls", tool_calls=tool_calls)
                    yield StreamEvent("done", stats={k: data.get(k) for k in
                                                     ("total_duration", "eval_count", "eval_duration",
                                                      "prompt_eval_count")})
                    return
        except OllamaError:
            raise
        except requests.Timeout as exc:
            raise OllamaError("Ollama took too long to answer.") from exc
        except requests.RequestException as exc:
            raise OllamaError(f"Lost connection to Ollama ({exc}).") from exc
        finally:
            if resp is not None:
                resp.close()

    def _post_stream(self, payload):
        """POST with one automatic retry: drops `think` if the model rejects it."""
        for attempt in (1, 2):
            try:
                r = self._session.post(self.base + "/api/chat", json=payload, stream=True,
                                       timeout=(5, self.cfg.request_timeout))
            except requests.ConnectionError as exc:
                raise OllamaError(f"Can't reach Ollama at {self.base}. Is `ollama serve` running?") from exc
            if r.status_code == 400 and attempt == 1 and "think" in payload:
                body = r.text.lower()
                r.close()
                if "think" in body:
                    payload = {k: v for k, v in payload.items() if k != "think"}
                    self._caps[self.model] = self.capabilities() - {"thinking"}
                    continue
                raise OllamaError(f"Ollama rejected the request: {body[:200]}")
            if r.status_code == 404:
                r.close()
                raise OllamaError(f"Model '{self.model}' not found. Try: ollama pull {self.model}")
            if r.status_code >= 400:
                text = r.text[:200]
                r.close()
                raise OllamaError(f"Ollama error {r.status_code}: {text}")
            return r
        raise OllamaError("Ollama request failed")

    def complete_json(self, system: str, user: str, schema: dict, timeout: float = 60.0) -> dict:
        """One-shot structured output (used for fact extraction & summaries). Temperature 0."""
        payload = self._payload([{"role": "system", "content": system},
                                 {"role": "user", "content": user}],
                                None, False, json_schema=schema, temperature=0.0)
        payload["options"]["num_predict"] = 300
        try:
            r = self._session.post(self.base + "/api/chat", json=payload, timeout=timeout)
            if r.status_code == 400 and "think" in payload:
                payload.pop("think")
                r = self._session.post(self.base + "/api/chat", json=payload, timeout=timeout)
            r.raise_for_status()
            content = (r.json().get("message") or {}).get("content", "")
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
            return json.loads(content)
        except (requests.RequestException, json.JSONDecodeError, ValueError) as exc:
            raise OllamaError(f"structured completion failed: {exc}") from exc