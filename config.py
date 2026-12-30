"""Central configuration. Defaults are tuned for a 6 GB GPU; override anything in config.toml."""
from __future__ import annotations

import logging
import os
import tempfile
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import List, Optional
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
_LOG = logging.getLogger(__name__)


@dataclass
class Config:
    # ── LLM (Ollama) ── 6 GB VRAM budget: LLM gets the GPU, everything else runs on CPU ──
    ollama_url: str = "http://127.0.0.1:11434"
    model: Optional[str] = None            # pin a model, or leave None to auto-pick from the list below
    model_preference: list = field(default_factory=lambda: [
        "qwen3.5:4b", "qwen3:4b", "gemma3:4b", "llama3.2:3b", "qwen3:1.7b",
    ])                                      # all <= ~3.5 GB, so weights + KV cache stay fully on the GPU
    num_ctx: int = 4096                    # bigger context is what pushes a 6 GB card into CPU offload
    num_predict: int = 300                 # voice replies are short; also caps worst-case latency
    temperature: float = 0.7
    top_p: float = 0.9
    keep_alive: str = "30m"
    preload_llm: bool = True
    summarize_on_start: bool = True
    request_timeout: float = 120.0
    think: bool = False                    # thinking off => first token in ~0.3 s instead of several seconds
    max_tool_rounds: int = 2

    # ── Background model: tiny, CPU-only, for housekeeping (fact extraction, conversation summaries) ──
    bg_model: Optional[str] = None
    bg_preference: list = field(default_factory=lambda: ["qwen3:1.7b", "llama3.2:1b", "qwen3:0.6b", "gemma3:270m"])
    bg_num_ctx: int = 2048
    bg_threads: int = 4                    # leave the other cores for speech recognition / voice output
    bg_keep_alive: str = "10m"             # unloads from RAM when idle

    # ── Memory ──
    data_dir: Path = ROOT / "data"
    embed_model: str = "all-MiniLM-L6-v2"  # 90 MB, runs on CPU (embed_device) so it never touches VRAM
    embed_device: str = "cpu"
    history_turns: int = 6
    recall_top_k: int = 4
    recall_min_score: float = 0.38
    resume_session_minutes: int = 180
    summarize_min_user_turns: int = 3
    facts_min_confidence: float = 0.5
    llm_fact_extraction: bool = True

    # ── Personality ──
    persona: str = "jarvis"                # jarvis | friday | friend
    honorific: str = ""                    # e.g. "sir" — JARVIS will use it now and then; empty = use your name

    # ── Voice output (Kokoro-82M, CPU) ──
    tts_backend: str = "auto"              # auto (kokoro > system voice) | kokoro | pyttsx3 | none
    kokoro_model: Optional[str] = None     # auto-detected: ./models/kokoro*.onnx
    kokoro_voices: Optional[str] = None    # auto-detected: ./models/voices*.bin
    # One voice, or a blend: "bm_george:0.6,bm_lewis:0.4". British male = JARVIS. Female: "bf_emma" / "af_heart" / "af_nova".
    kokoro_voice: str = "bf_alice"
    kokoro_voice_hi: str = "hf_alpha"      # used automatically for Devanagari text
    tts_speed: float = 1.0                 # 0.8 (calm) .. 1.2 (brisk)
    tts_threads: int = 4
    output_device: Optional[int] = None
    thinking_fillers: bool = True          # a short "Mm, one moment." if the answer takes more than ~1 s

    # ── Voice input (Silero VAD + faster-whisper, CPU) ──
    stt_backend: str = "auto"              # auto | faster-whisper | none
    whisper_model: str = "small.en"        # base.en = faster; distil-small.en = faster, a bit less accurate
    whisper_device: str = "cpu"            # keep off the GPU: the LLM needs that memory
    whisper_threads: int = 6
    stt_language: str = "en"               # "en" | "hi" | "auto" (non-English needs a multilingual whisper_model)
    vad_threshold: float = 0.5
    end_silence_ms: int = 650              # pause that ends a finished-sounding sentence
    end_silence_incomplete_ms: int = 1150  # longer wait when it sounds unfinished ("and…", "so…", no full stop)
    mic_device: Optional[int] = None

    # ── Conversation feel ──
    wake_mode: str = "name"                # "name": say "Alice…" (then she keeps listening for follow_up_s) | "always"
    wake_names: list = field(default_factory=lambda: ["alice", "alice's", "alis", "allis", "alyss", "alicia"])
    follow_up_s: float = 25.0              # after she speaks, you can answer without her name for this long
    barge_in: str = "auto"                 # auto (speakers) | headphones | off — talk over her to stop her
    barge_in_ratio: float = 1.8            # "auto": your voice must be this much louder than her echo in the mic
    speak_replies: bool = True

    # ── Actions ──
    apps: dict = field(default_factory=dict)

    @property
    def db_path(self) -> Path:
        return Path(self.data_dir) / "alice_memory.db"

    @property
    def notes_path(self) -> Path:
        return Path(self.data_dir) / "notes.md"


def load_config(path: Optional[Path] = None) -> Config:
    path = Path(path) if path else ROOT / "config.toml"
    cfg = Config()
    if path.exists():
        try:
            raw = tomllib.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            _LOG.error("Could not parse %s: %s (using defaults)", path, exc)
            raw = {}
        known = {f.name for f in fields(Config)}
        for k, v in raw.items():
            if k in known:
                setattr(cfg, k, Path(v) if k == "data_dir" else v)
            else:
                _LOG.warning("Unknown config key ignored: %s", k)
    Path(cfg.data_dir).mkdir(parents=True, exist_ok=True)
    return cfg


VALID_PERSONAS = ("jarvis", "friday", "friend")
VALID_WAKE_MODES = ("name", "always")
VALID_BARGE_IN = ("auto", "headphones", "off")
VALID_TTS_BACKENDS = ("auto", "kokoro", "pyttsx3", "none")
VALID_STT_BACKENDS = ("auto", "faster-whisper", "none")


def validate_config(cfg: Config) -> List[str]:
    """Return a list of human-readable validation errors (empty if valid)."""
    errors: List[str] = []
    if cfg.persona not in VALID_PERSONAS:
        errors.append(f"Persona must be one of: {', '.join(VALID_PERSONAS)}.")
    if cfg.wake_mode not in VALID_WAKE_MODES:
        errors.append(f"Wake mode must be one of: {', '.join(VALID_WAKE_MODES)}.")
    if cfg.barge_in not in VALID_BARGE_IN:
        errors.append(f"Barge-in mode must be one of: {', '.join(VALID_BARGE_IN)}.")
    if cfg.tts_backend not in VALID_TTS_BACKENDS:
        errors.append(f"TTS backend must be one of: {', '.join(VALID_TTS_BACKENDS)}.")
    if cfg.stt_backend not in VALID_STT_BACKENDS:
        errors.append(f"STT backend must be one of: {', '.join(VALID_STT_BACKENDS)}.")

    parsed = urlparse(cfg.ollama_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        errors.append("Ollama URL must start with http:// or https:// and include a host.")
    if not (512 <= int(cfg.num_ctx) <= 32768):
        errors.append("Context window (num_ctx) must be between 512 and 32768.")
    if not (32 <= int(cfg.num_predict) <= 4096):
        errors.append("Max reply tokens (num_predict) must be between 32 and 4096.")
    if not (0.5 <= float(cfg.tts_speed) <= 2.0):
        errors.append("Voice speed (tts_speed) must be between 0.5 and 2.0.")
    if not (0.05 <= float(cfg.vad_threshold) <= 0.95):
        errors.append("VAD threshold must be between 0.05 and 0.95.")
    if not (200 <= int(cfg.end_silence_ms) <= 5000):
        errors.append("End silence (ms) must be between 200 and 5000.")
    if int(cfg.end_silence_incomplete_ms) < int(cfg.end_silence_ms):
        errors.append("Incomplete-sentence pause must be >= end silence.")
    if not (1.0 <= float(cfg.barge_in_ratio) <= 10.0):
        errors.append("Barge-in ratio must be between 1.0 and 10.0.")
    if not (0.0 <= float(cfg.follow_up_s) <= 300.0):
        errors.append("Follow-up window (seconds) must be between 0 and 300.")
    if int(cfg.tts_threads) < 1 or int(cfg.whisper_threads) < 1:
        errors.append("CPU thread counts must be at least 1.")
    return errors


def _toml_value(val) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, Path):
        return f'"{val.as_posix()}"'
    if isinstance(val, str):
        escaped = val.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    if isinstance(val, list):
        return "[" + ", ".join(_toml_value(v) for v in val) + "]"
    if isinstance(val, dict):
        items = ", ".join(f'"{k}" = {_toml_value(v)}' for k, v in val.items())
        return "{ " + items + " }"
    return _toml_value(str(val))


def save_config(cfg: Config, path: Optional[Path] = None) -> Path:
    """Validate and atomically write editable settings to config.toml."""
    errors = validate_config(cfg)
    if errors:
        raise ValueError("; ".join(errors))
    target = Path(path) if path else ROOT / "config.toml"
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Alice v3 configuration (managed via Settings or edited directly).",
        "# Defaults are tuned for a 6 GB VRAM / 16 GB RAM laptop.",
        "",
        f"persona = {_toml_value(cfg.persona)}",
        f"honorific = {_toml_value(cfg.honorific)}",
        "",
        "# ── Voice Output (Kokoro-82M, CPU) ──",
        f"tts_backend = {_toml_value(cfg.tts_backend)}",
        f"tts_threads = {_toml_value(int(cfg.tts_threads))}",
        f"kokoro_voice = {_toml_value(cfg.kokoro_voice)}",
        f"kokoro_voice_hi = {_toml_value(cfg.kokoro_voice_hi)}",
        f"tts_speed = {_toml_value(round(float(cfg.tts_speed), 2))}",
        f"speak_replies = {_toml_value(bool(cfg.speak_replies))}",
        f"thinking_fillers = {_toml_value(bool(cfg.thinking_fillers))}",
        "",
        "# ── Voice Input (Silero VAD + faster-whisper, CPU) ──",
        f"stt_backend = {_toml_value(cfg.stt_backend)}",
        f"whisper_model = {_toml_value(cfg.whisper_model)}",
        f"whisper_threads = {_toml_value(int(cfg.whisper_threads))}",
        f"stt_language = {_toml_value(cfg.stt_language)}",
        f"vad_threshold = {_toml_value(round(float(cfg.vad_threshold), 2))}",
        f"end_silence_ms = {_toml_value(int(cfg.end_silence_ms))}",
        f"end_silence_incomplete_ms = {_toml_value(int(cfg.end_silence_incomplete_ms))}",
        "",
        "# ── Conversation Feel ──",
        f"wake_mode = {_toml_value(cfg.wake_mode)}",
        f"follow_up_s = {_toml_value(float(cfg.follow_up_s))}",
        f"barge_in = {_toml_value(cfg.barge_in)}",
        f"barge_in_ratio = {_toml_value(round(float(cfg.barge_in_ratio), 2))}",
        "",
        "# ── Brain (Ollama, GPU) ──",
        f"ollama_url = {_toml_value(cfg.ollama_url)}",
    ]
    if cfg.model:
        lines.append(f"model = {_toml_value(cfg.model)}")
    lines.extend([
        f"model_preference = {_toml_value(list(cfg.model_preference))}",
        f"preload_llm = {_toml_value(bool(cfg.preload_llm))}",
        f"keep_alive = {_toml_value(cfg.keep_alive)}",
        f"num_ctx = {_toml_value(int(cfg.num_ctx))}",
        f"num_predict = {_toml_value(int(cfg.num_predict))}",
        f"llm_fact_extraction = {_toml_value(bool(cfg.llm_fact_extraction))}",
        f"summarize_on_start = {_toml_value(bool(cfg.summarize_on_start))}",
    ])
    if cfg.apps:
        lines.extend(["", f"apps = {_toml_value(cfg.apps)}"])
    content = "\n".join(lines) + "\n"

    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=".config.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return target
