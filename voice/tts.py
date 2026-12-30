"""Speech output. Primary engine: Kokoro-82M (ONNX, CPU) — the most natural voice that still leaves your 6 GB of VRAM to the LLM.

What makes it sound like a person rather than a reader:
  * a blended voice (e.g. 65% bm_george + 35% bm_lewis) instead of a stock preset
  * every sentence is trimmed, faded and followed by a punctuation-aware pause (comma 0.10 s, full stop 0.20 s,
    question 0.24 s, ellipsis 0.35 s) so the rhythm breathes instead of running on
  * text is normalised for speaking (URLs, %, e.g., brackets…) so it doesn't trip over symbols
  * short pre-rendered "thinking" sounds ("Mm.", "One moment.") cover the gap when the model needs a second
  * Hindi (Devanagari) text switches to a Hindi voice automatically
"""
from __future__ import annotations

import logging
import random
import re
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

_LOG = logging.getLogger(__name__)
_DEVANAGARI = re.compile(r"[\u0900-\u097F]")

FILLERS: Dict[str, Dict[str, List[str]]] = {
    "jarvis": {"think": ["One moment.", "Let me see.", "Checking.", "Mm, one second."],
               "ack": ["Yes?", "I'm listening.", "Go ahead."]},
    "friday": {"think": ["Hmm, let me check.", "One sec.", "Okay, looking."],
               "ack": ["Yep?", "I'm here.", "What's up?"]},
    "friend": {"think": ["Hmm.", "Let me think.", "Okay."],
               "ack": ["Yeah?", "Hm?", "I'm here."]},
}


@dataclass
class Clip:
    pcm: np.ndarray            # int16 mono
    sr: int
    pause_s: float = 0.15


def speech_normalize(text: str) -> str:
    """Make written text speakable."""
    t = text or ""
    t = re.sub(r"https?://(?:www\.)?([^\s/]+)\S*", lambda m: m.group(1).replace(".", " dot "), t)
    t = re.sub(r"\be\.g\.", "for example", t, flags=re.I)
    t = re.sub(r"\bi\.e\.", "that is", t, flags=re.I)
    t = re.sub(r"\betc\.", "et cetera", t, flags=re.I)
    t = re.sub(r"\bvs\.?", "versus", t, flags=re.I)
    t = t.replace("&", " and ").replace("%", " percent").replace("°C", " degrees Celsius").replace("°F", " degrees Fahrenheit")
    t = re.sub(r"\(([^)]*)\)", r", \1,", t)
    t = t.replace("—", ", ").replace("–", ", ").replace(" - ", ", ")
    t = re.sub(r"[*_#`~]+", "", t)
    t = re.sub(r"([!?.])\1+", r"\1", t) if "..." not in t else t
    t = re.sub(r"\s+,", ",", t)
    t = re.sub(r",\s*,", ",", t)
    t = re.sub(r",\s*([.!?…])", r"\1", t)
    t = re.sub(r"\s+", " ", t).strip(" ,")
    return t


def pause_after(text: str) -> float:
    t = text.rstrip()
    if t.endswith(("…", "...")):
        return 0.35
    if t.endswith("?"):
        return 0.24
    if t.endswith(("!", ".", "।")):
        return 0.20
    if t.endswith((",", ";", ":")):
        return 0.10
    return 0.15


class TtsBackend(ABC):
    name = "tts"

    @abstractmethod
    def prepare(self, text: str, should_stop: Callable[[], bool]): ...

    @abstractmethod
    def play(self, item, should_stop: Callable[[], bool]) -> None: ...

    def stop(self) -> None:
        pass

    def close(self) -> None:
        pass

    def warm(self, persona: str = "jarvis") -> None:
        pass

    def filler(self, kind: str):
        return None


# ── Kokoro ────────────────────────────────────────────────────────────────
def parse_voice_spec(spec: str) -> List[Tuple[str, float]]:
    out = []
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        name, _, w = part.partition(":")
        try:
            out.append((name.strip(), float(w) if w else 1.0))
        except ValueError:
            out.append((name.strip(), 1.0))
    return out


class KokoroTts(TtsBackend):
    name = "kokoro"

    def __init__(self, model_path: str, voices_path: str, voice: str, voice_hi: str = "", speed: float = 1.0,
                 threads: int = 4, output_device: Optional[int] = None):
        import onnxruntime as ort
        from kokoro_onnx import Kokoro
        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = max(1, int(threads)), 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.add_session_config_entry("session.intra_op.allow_spinning", "1")
        sess = ort.InferenceSession(model_path, sess_options=so, providers=["CPUExecutionProvider"])
        self._k = Kokoro.from_session(sess, voices_path)
        self._phonemizers: Dict[str, object] = {}
        self._phon_lock = threading.Lock()
        have = set(self._k.get_voices())
        self._style, self._lang, self.voice_label = self._resolve(voice, have, "en")
        self._style_hi, self._lang_hi, _ = self._resolve(voice_hi, have, "hi") if voice_hi else (None, "hi", "")
        self.speed = max(0.7, min(1.4, float(speed)))
        self.output_device = output_device
        self._stream = None
        self._rate = None
        self._lock = threading.Lock()
        self._fillers: Dict[str, List[Clip]] = {}
        self._last_filler: Dict[str, int] = {}

    def _resolve(self, spec: str, have: set, lang: str):
        parts = [(n, w) for n, w in parse_voice_spec(spec) if n in have]
        if not parts:
            parts = [("af_heart", 1.0)] if lang == "en" else []
        if not parts:
            return None, lang, ""
        label = "+".join(n for n, _ in parts)
        if lang == "en":
            code = "en-gb" if parts[0][0].startswith("b") else "en-us"
        else:
            code = "hi"
        if len(parts) == 1:
            return parts[0][0], code, label
        total = sum(w for _, w in parts) or 1.0
        mix = sum(self._k.get_voice_style(n) * (w / total) for n, w in parts)
        return np.asarray(mix, dtype=np.float32), code, label

    def _pick(self, text: str):
        if self._style_hi is not None and _DEVANAGARI.search(text):
            return self._style_hi, self._lang_hi
        return self._style, self._lang

    def _phonemize_cached(self, text: str, lang: str) -> Optional[str]:
        """Reuse one EspeakBackend per language so espeak-ng isn't re-initialized on every sentence."""
        try:
            from phonemizer.backend import EspeakBackend
            with self._phon_lock:
                be = self._phonemizers.get(lang)
                if be is None:
                    phon_log = logging.getLogger("alice.phonemizer")
                    phon_log.setLevel(logging.ERROR)
                    be = EspeakBackend(lang, preserve_punctuation=True, with_stress=True,
                                       words_mismatch="ignore", logger=phon_log)
                    self._phonemizers[lang] = be
                raw = be.phonemize([text], strip=True)[0]
            vocab = self._k.tokenizer.vocab
            phonemes = "".join(c for c in raw if c in vocab).strip()
            return phonemes or None
        except Exception:
            return None

    def prepare(self, text, should_stop):
        spoken = speech_normalize(text)
        if not spoken or should_stop():
            return None
        style, lang = self._pick(spoken)
        phonemes = self._phonemize_cached(spoken, lang)
        from voice.latency import TRACKER
        TRACKER.mark_once("phonemize_done")
        if phonemes:
            samples, sr = self._k.create(phonemes, voice=style, speed=self.speed, lang=lang,
                                         is_phonemes=True, trim=True)
        else:
            samples, sr = self._k.create(spoken, voice=style, speed=self.speed, lang=lang, trim=True)
        if samples is None or len(samples) == 0:
            return None
        x = np.asarray(samples, dtype=np.float32)
        peak = float(np.max(np.abs(x))) or 1.0
        x = x * min(0.85 / peak, 2.5)
        n = min(int(sr * 0.006), len(x) // 4)                           # 6 ms fades: no clicks between sentences
        if n:
            ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
            x[:n] *= ramp
            x[-n:] *= ramp[::-1]
        return Clip((x * 32767).astype(np.int16), int(sr), pause_after(text))

    def play(self, item, should_stop, on_start: Optional[Callable[[], None]] = None):
        if item is None:
            return
        import sounddevice as sd
        clip: Clip = item
        try:
            with self._lock:
                if self._stream is None or self._rate != clip.sr:
                    if self._stream is not None:
                        self._stream.stop(); self._stream.close()
                    self._stream = sd.OutputStream(samplerate=clip.sr, channels=1, dtype="int16",
                                                   device=self.output_device, latency="low")
                    self._stream.start()
                    self._rate = clip.sr
                st = self._stream
            block = 1024
            pcm = np.concatenate([clip.pcm, np.zeros(int(clip.sr * clip.pause_s), dtype=np.int16)])
            started = False
            for i in range(0, len(pcm), block):
                if should_stop():
                    return
                if not started:
                    started = True
                    if on_start is not None:
                        on_start()
                st.write(pcm[i:i + block].reshape(-1, 1))
        except Exception as exc:                                         # stream aborted by stop(), or device went away
            _LOG.debug("playback ended early: %s", exc)

    def stop(self):
        with self._lock:
            st, self._stream = self._stream, None
        if st is not None:
            try:
                st.abort(); st.close()
            except Exception:
                pass

    close = stop

    def warm(self, persona: str = "jarvis"):
        """Load the model's caches with a first synthesis and render the short 'thinking' sounds."""
        try:
            self.prepare("Ready.", lambda: False)
            for kind, phrases in FILLERS.get(persona, FILLERS["jarvis"]).items():
                self._fillers[kind] = [c for c in (self.prepare(p, lambda: False) for p in phrases) if c is not None]
        except Exception:
            _LOG.exception("TTS warm-up failed")

    def filler(self, kind: str):
        clips = self._fillers.get(kind) or []
        if not clips:
            return None
        i = random.randrange(len(clips))
        if len(clips) > 1 and i == self._last_filler.get(kind):
            i = (i + 1) % len(clips)
        self._last_filler[kind] = i
        return clips[i]


# ── system voice fallback (Windows SAPI) ──────────────────────────────────
class Pyttsx3Tts(TtsBackend):
    name = "system voice"

    def __init__(self):
        import pyttsx3  # noqa: F401
        self._engine = None

    def prepare(self, text, should_stop):
        return speech_normalize(text) or None

    def play(self, item, should_stop):
        if not item or should_stop():
            return
        import pyttsx3
        try:
            self._engine = pyttsx3.init()
            self._engine.say(item)
            self._engine.runAndWait()
        except Exception as exc:
            _LOG.warning("system voice failed: %s", exc)

    def stop(self):
        try:
            if self._engine is not None:
                self._engine.stop()
        except Exception:
            pass


def _find_first(root: Path, patterns) -> Optional[str]:
    for folder in (root / "models", root, root / "data"):
        for pat in patterns:
            hits = sorted(folder.glob(pat)) if folder.exists() else []
            if hits:
                return str(hits[0])
    return None


def make_tts(cfg):
    """Returns (backend | None, status text)."""
    from config import ROOT
    choice = (cfg.tts_backend or "auto").lower()
    if choice == "none":
        return None, "off"
    errors = []
    if choice in ("auto", "kokoro"):
        model = cfg.kokoro_model or _find_first(ROOT, ["kokoro-v1.0.onnx", "kokoro*.onnx"])
        voices = cfg.kokoro_voices or _find_first(ROOT, ["voices*.bin"])
        if model and voices:
            try:
                t = KokoroTts(model, voices, cfg.kokoro_voice, cfg.kokoro_voice_hi, cfg.tts_speed,
                              cfg.tts_threads, cfg.output_device)
                return t, f"Kokoro ({t.voice_label})"
            except Exception as exc:
                errors.append(f"Kokoro failed: {exc}")
        else:
            errors.append("Kokoro files missing — run: python setup_models.py")
    if choice in ("auto", "pyttsx3"):
        try:
            return Pyttsx3Tts(), "system voice (basic — run setup_models.py for the natural voice)"
        except Exception as exc:
            errors.append(f"system voice: {exc}")
    return None, "voice output off: " + "; ".join(errors)
