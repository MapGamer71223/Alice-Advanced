"""Privacy-safe monotonic latency instrumentation for Alice voice turns.

Never stores or logs user text, transcripts, or memory contents — only numeric
stage timings in milliseconds using ``time.perf_counter()``.
"""
from __future__ import annotations

import itertools
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, Optional

_LOG = logging.getLogger("alice.latency")
_COUNTER = itertools.count(1)


@dataclass
class TurnTrace:
    turn_id: str
    marks: Dict[str, float] = field(default_factory=dict)
    durations_ms: Dict[str, float] = field(default_factory=dict)
    reported: bool = False
    cancelled: bool = False

    def mark(self, name: str, ts: Optional[float] = None) -> None:
        self.marks[name] = time.perf_counter() if ts is None else ts

    def mark_once(self, name: str, ts: Optional[float] = None) -> None:
        if name not in self.marks:
            self.marks[name] = time.perf_counter() if ts is None else ts

    def add_duration(self, name: str, ms: float) -> None:
        self.durations_ms[name] = round(max(0.0, float(ms)), 1)

    def _diff(self, start: str, end: str) -> Optional[float]:
        a, b = self.marks.get(start), self.marks.get(end)
        if a is None or b is None:
            return None
        return round(max(0.0, (b - a) * 1000.0), 1)

    def summary(self) -> dict:
        out: Dict[str, float] = {}
        pairs = [
            ("vad_finalization_ms", "last_speech", "stt_final"),
            ("stt_queue_ms", "stt_queued", "stt_start"),
            ("stt_processing_ms", "stt_start", "stt_done"),
            ("dispatch_ms", "stt_final", "service_ingress"),
            ("prompt_build_ms", "prompt_start", "prompt_done"),
            ("ollama_ttft_ms", "llm_start", "llm_first_token"),
            ("first_clause_ms", "llm_start", "first_clause"),
            ("llm_completion_ms", "llm_start", "llm_done"),
            ("tts_queue_ms", "tts_enqueued", "tts_synth_start"),
            ("phonemizer_ms", "tts_synth_start", "phonemize_done"),
            ("tts_synth_ms", "tts_synth_start", "tts_synth_done"),
            ("playback_queue_ms", "tts_synth_done", "play_start"),
            ("total_speech_end_to_audio_ms", "last_speech", "play_start"),
            ("total_ingress_to_audio_ms", "service_ingress", "play_start"),
        ]
        for key, s, e in pairs:
            v = self._diff(s, e)
            if v is not None:
                out[key] = v
        for k, v in self.durations_ms.items():
            out.setdefault(k, v)
        return out

    def format_report(self) -> str:
        s = self.summary()
        status = " (CANCELLED)" if self.cancelled else ""
        lines = [f"VOICE LATENCY REPORT [{self.turn_id}]{status}"]
        labels = [
            ("vad_finalization_ms", "VAD finalization"),
            ("stt_queue_ms", "STT queue"),
            ("stt_processing_ms", "STT processing"),
            ("dispatch_ms", "Dispatch to service"),
            ("prompt_build_ms", "Memory + prompt build"),
            ("ollama_ttft_ms", "Ollama TTFT"),
            ("first_clause_ms", "First speech clause"),
            ("llm_completion_ms", "LLM completion"),
            ("tts_queue_ms", "TTS queue"),
            ("phonemizer_ms", "Phonemizer"),
            ("tts_synth_ms", "First sentence synth"),
            ("playback_queue_ms", "Playback queue"),
            ("total_speech_end_to_audio_ms", "TOTAL SPEECH-END-TO-FIRST-PLAYBACK"),
            ("total_ingress_to_audio_ms", "TOTAL INGRESS-TO-FIRST-PLAYBACK"),
        ]
        for key, label in labels:
            if key in s:
                lines.append(f"  {label}: {s[key]:.1f} ms")
        if "play_start" not in self.marks and not self.cancelled:
            lines.append("  Playback start: <missing>")
        return "\n".join(lines)


class LatencyTracker:
    """Thread-safe container for the active voice turn trace."""

    def __init__(self):
        self._lock = threading.Lock()
        self._current: Optional[TurnTrace] = None
        self.last_report: Optional[dict] = None

    def new_turn(self, last_speech_ts: Optional[float] = None) -> TurnTrace:
        tid = f"turn-{next(_COUNTER)}"
        trace = TurnTrace(turn_id=tid)
        trace.mark("last_speech", last_speech_ts)
        with self._lock:
            self._current = trace
        return trace

    @property
    def current(self) -> Optional[TurnTrace]:
        with self._lock:
            return self._current

    def mark(self, name: str, ts: Optional[float] = None) -> None:
        t = self.current
        if t is not None:
            t.mark(name, ts)

    def mark_once(self, name: str, ts: Optional[float] = None) -> None:
        t = self.current
        if t is not None and not t.reported:
            t.mark_once(name, ts)

    def cancel_current(self) -> Optional[str]:
        with self._lock:
            t = self._current
            if t is None or t.reported:
                return None
            t.cancelled = True
            t.reported = True
            rep = t.summary()
            rep["cancelled"] = True
            self.last_report = rep
        report = t.format_report()
        _LOG.info("\n%s", report)
        return report

    def finish_playback_start(self, trace: Optional[TurnTrace] = None) -> Optional[str]:
        with self._lock:
            t = trace if trace is not None else self._current
            if t is None or t.reported:
                return None
            t.mark("play_start")
            t.reported = True
            self.last_report = t.summary()
        report = t.format_report()
        _LOG.info("\n%s", report)
        return report


TRACKER = LatencyTracker()
