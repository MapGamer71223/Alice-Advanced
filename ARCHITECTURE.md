# Architecture — Alice v3

Alice is designed around a strict **single-entry, event-driven desktop architecture** optimized for consumer laptops (6 GB VRAM / 16 GB RAM). The GPU is reserved exclusively for the local LLM, while audio capture, VAD, speech recognition, speech synthesis, and embeddings execute on bounded CPU thread pools.

---

## 1. System Data Flow

```text
  [Typed Input]                          [Microphone PCM Stream]
       │                                            │
       │                                   Silero VAD (ONNX, CPU)
       │                                            │
       │                                   Semantic Endpointer
       │                                (short vs. mid-thought pause)
       │                                            │
       │                               faster-whisper (int8, CPU)
       │                                            │
       │                                Wake-Word / Follow-Up Gate
       │                                            │
       └──────────────► ServiceContainer.handle_user_input(text, source)
                                    │
                       ┌────────────┴────────────┐
                       ▼                         ▼
             Offline Fast-Path            LLM Streaming Path
              (IntentRouter)             (PromptBuilder + Ollama)
              reminders, timers,         semantic memory recall +
              apps, web search,          persona + recent turns
              system status                      │
                       │                 sentence splitter
                       │                         │
                       └────────────┬────────────┘
                                    ▼
                        VoiceController.speak_sentence()
                        Kokoro-82M (ONNX, CPU, pipelined)
                         └─► Barge-in monitor (cancels TTS + LLM)
```

---

## 2. Core Invariants

1. **Single input ingress:** Both typed messages and voice transcripts enter exclusively through `ServiceContainer.handle_user_input(text, source)`. The UI only listens to Qt signals (`user_message`, `chunk_ready`, `response_done`) and never invokes the pipeline directly.
2. **Read-only prompt assembly:** `PromptBuilder` reads memory tiers and formats messages without mutating database state.
3. **Offline fast-path first:** Deterministic intents (timers, reminders, app launches, web searches, CPU/RAM status, saving notes) bypass the LLM entirely via `IntentRouter`, guaranteeing instant execution even when Ollama is offline.
4. **Safe app execution:** `AppLauncher` uses an explicit allowlist and `subprocess.Popen(..., shell=False)`—never passing user or LLM text through a shell.
5. **Cancellation propagation:** When the user talks over Alice (`user_interrupted`), both Kokoro playback and active Ollama token streaming are cancelled immediately.

---

## 3. Full-Duplex Voice Pipeline (`voice/`)

| Stage | Implementation | Why |
|---|---|---|
| **VAD** | Silero VAD (ONNX, CPU) | Rejects clicks, coughs, and background noise before Whisper runs |
| **Endpointing** | Dual-threshold semantic pause (`650 ms` / `1150 ms`) | Commits complete sentences quickly; waits longer if the user sounds mid-thought |
| **STT** | `faster-whisper` (`base.en`, `int8`, 3 CPU threads) | Runs asynchronously inside the trailing pause to hide transcription latency |
| **Wake / Presence** | Name gate + 25 s follow-up window | Avoids accidental triggers while keeping multi-turn conversation natural |
| **TTS** | Kokoro-82M (ONNX, CPU, 2 threads) | Synthesizes sentence *N+1* while sentence *N* plays; auto-switches to Hindi voice on Devanagari text |
| **Barge-in** | Loudness ratio heuristic (`barge_in = "auto"`) | Distinguishes user speech from speaker echo (configurable or `"headphones"` / `"off"`) |

---

## 4. Multi-Tier Memory (`memory/`)

All state persists locally in SQLite (`data/alice_memory.db`) with semantic indexing via a thread-safe in-memory NumPy cosine index (`memory/vector_index.py` — O(1) swap-remove, fast for thousands of personal memories without extra native dependencies):

- **Short-term / session history:** Resumes recent turns across restarts.
- **Persistent facts & notes:** Extracted via `HybridFactExtractor` (zero-latency rule-based extractor by default; optional background LLM extractor).
- **Semantic recall:** Embeds memories on CPU (`all-MiniLM-L6-v2` with explicit `hash-fallback (hash-v1)` reporting if `sentence-transformers` is unavailable).
- **Reminders & schedules:** Stored locally in SQLite with overdue detection and daily recurrence across restarts.

## 4.1 Configuration & Atomic Persistence (`config.py`)

Settings edited in the PyQt5 **Settings** tab are validated via `validate_config()` (persona, URL scheme, `num_ctx`, `tts_speed`, `end_silence_ms`, `barge_in_ratio`, `follow_up_s`, thread counts) and written atomically using a temp file + `os.replace()` so a crash cannot corrupt `config.toml`.

---

## 5. Hardware Budget (6 GB VRAM / 16 GB RAM)

| Component | Device | Notes |
|---|---|---|
| **Ollama (`qwen3.5:4b`)** | GPU | `num_ctx = 4096`, `think = false`, `OLLAMA_KV_CACHE_TYPE=q8_0`, unloads after 2 min idle |
| **Silero VAD** | CPU (ONNX) | ~2.3 MB model, negligible overhead |
| **faster-whisper (`base.en`)** | CPU (`int8`) | 3 threads; keeps VRAM free for LLM KV cache |
| **Kokoro-82M TTS** | CPU (ONNX) | 2 threads; pipelined sentence-by-sentence |
| **Embeddings (`MiniLM-L6-v2`)** | CPU | 90 MB, never touches VRAM |

---

## 6. Test Architecture (`tests/`)

| Test File | Scope |
|---|---|
| `test_e2e.py` | Single-ingress rule, offline fast-path routing, intent matching, sentence splitter, reminder persistence across restarts |
| `test_voice_logic.py` | Endpointer pause merging, noise rejection, wake-word stripping, barge-in echo logic, speech normalization |
| `test_voice_controller.py` | Pipelined TTS synthesis, mid-speech interruption, follow-up window, slow-LLM thinking fillers |
| `test_background.py` | CPU-only background LLM client constraints |
| `test_migration.py` | Memory visibility and DB migration checks |
| `test_voice_models.py` | Integration test against local Kokoro-82M + Silero VAD ONNX models |
