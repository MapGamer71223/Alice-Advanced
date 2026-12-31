<div align="center">

# Alice v3

**A local-first, full-duplex desktop AI voice assistant engineered for 6 GB VRAM laptops.**

No cloud APIs. Zero subscriptions. Your voice, memory, and conversations stay on your machine.

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![UI](https://img.shields.io/badge/UI-PyQt5-41CD52?logo=qt&logoColor=white)
![LLM](https://img.shields.io/badge/LLM-Ollama%20%7C%20Qwen3.5-000000)
![STT](https://img.shields.io/badge/STT-faster--whisper%20%7C%20Silero%20VAD-blue)
![TTS](https://img.shields.io/badge/TTS-Kokoro--82M%20ONNX-teal)
![Tests](https://img.shields.io/badge/Tests-37%20passed-brightgreen)

</div>

---

## Screenshots

| Chat & Voice Loop | Memory Inspector |
|---|---|
| ![Alice Chat](docs/screenshots/chat.png) | ![Alice Memory](docs/screenshots/memory.png) |

| Settings | Diagnostics & Telemetry |
|---|---|
| ![Alice Settings](docs/screenshots/settings.png) | ![Alice Debug](docs/screenshots/debug.png) |

---

## Highlights

- **Full-duplex voice loop** — Silero VAD detects speech, a semantic endpointer waits longer when you sound mid-thought, `faster-whisper` transcribes asynchronously inside the pause, and Kokoro-82M synthesizes sentence *N+1* while sentence *N* plays.
- **Interrupt anytime (barge-in)** — Talk over Alice (or say *"stop"*, *"quiet"*, *"never mind"*) to cut off both audio playback and in-flight LLM generation.
- **Local 6 GB VRAM budget** — Reserves the GPU exclusively for the LLM (`qwen3.5:4b`, `q8_0` KV cache, 2-minute idle unload) while running VAD, STT, TTS, and embeddings on CPU threads.
- **Offline fast-path commands** — Timers, recurring reminders, app launches (strict allowlist, `shell=False`), web searches, CPU/RAM checks, and notes work instantaneously without an LLM.
- **Persistent memory** — SQLite-backed conversation history, reminders, notes, and rule-based/optional-LLM fact extraction with an in-memory **NumPy cosine `VectorIndex`** (optional `all-MiniLM-L6-v2` neural embeddings on CPU, or automatic `hash-v1` fallback).
- **Settings & diagnostics UI** — Dedicated PyQt5 **Settings** tab with validated atomic writes to `config.toml`, animated `VoiceOrb`, timestamped Chat (`Copy Reply`, `Regenerate`, `Clear`), live Memory search/deletion, and 8 diagnostic metric cards.
- **English + Hindi speech output** — Automatically switches to Kokoro's Hindi voice when output contains Devanagari text.
- **Tested end-to-end** — `37 passed, 1 skipped` covering intent routing, voice logic, pipelined TTS, barge-in, persistence across restarts, and real ONNX model integration.

---

## Architecture

```text
  [Typed Input]                        [Microphone PCM]
        │                                     │
        │                            Silero VAD (ONNX, CPU)
        │                                     │
        │                          Semantic Endpointer (650/1150 ms)
        │                                     │
        │                           faster-whisper (int8, CPU)
        │                                     │
        └────────► ServiceContainer.handle_user_input(text, source)
                               │
                 ┌─────────────┴─────────────┐
                 ▼                           ▼
       Offline Fast-Path              Ollama Streaming LLM
        (IntentRouter)            (PromptBuilder + Qwen3.5 4B)
                 │                           │
                 └─────────────┬─────────────┘
                               ▼
                   Kokoro-82M Streaming TTS (CPU)
                    └─► Barge-in cuts TTS + LLM
```

For thread invariants, memory tiers, and endpointing design, see [ARCHITECTURE.md](ARCHITECTURE.md).

---

## v2 → v3 Improvements

| Area | v2 | v3 |
|---|---|---|
| **Voice synthesis** | Piper / system voice | **Kokoro-82M ONNX**, blended British voice, punctuation-aware pauses, Hindi Devanagari switch |
| **Speech detection** | Fixed-timer Vosk | **Silero VAD + `faster-whisper` (`base.en`)** with dual-threshold semantic endpointing |
| **Interrupting** | Typing / Stop button only | **Full-duplex barge-in** (cuts both TTS and LLM streaming) + voice stop words |
| **Presence** | Always answered everything | Wake-name gate (`"Alice, ..."`) + **25 s follow-up window** |
| **Latency feel** | Silence while LLM thinks | Short thinking filler (*"One moment."*) after ~1 s |
| **Personality** | Single generic prompt | Configurable `jarvis` / `friday` / `friend` personas |

---

## Hardware Budget (RTX 3050 6 GB / 16 GB RAM)

| Component | Device | Configuration |
|---|---|---|
| **LLM** (`qwen3.5:4b`) | GPU | `num_ctx = 4096`, `OLLAMA_KV_CACHE_TYPE=q8_0`, unloads after 2m idle |
| **VAD** (Silero VAD) | CPU | ONNX runtime (~2.3 MB) |
| **STT** (`faster-whisper`) | CPU | `base.en`, `int8`, 3 threads |
| **TTS** (Kokoro-82M) | CPU | ONNX runtime, 2 threads |
| **Embeddings** (`all-MiniLM-L6-v2`) | CPU | Optional; automatic hash-embedding fallback |

---

## Built-In Offline Commands

These work with or without Ollama running, and persist reminders across restarts:

- *"Alice, good morning"* — Today's date and your next three reminders.
- *"Remind me in ten minutes to check the oven."*
- *"Remind me tomorrow at 9 AM to call Alex."*
- *"Remind me every day at 6 PM to stretch."*
- *"List my reminders."* / *"Cancel reminder 2."*
- *"Set a timer for 5 minutes."*
- *"Open YouTube"* / *"Search Python asyncio on YouTube"*
- *"How is my CPU?"*
- *"Remember that my locker code is 4412."*

---

## Quick Start

### Prerequisites
- Windows (tested) — Python **3.11+** (Conda env `alice311` recommended)
- [Ollama](https://ollama.com/) installed locally

### 1. Pull a local model
```bash
ollama pull qwen3.5:4b
```

### 2. Install dependencies & models
```bash
pip install -r requirements.txt
python setup_models.py --hq
```

### 3. Run Alice
On Windows, use the launcher (sets Ollama flash-attention/KV-cache env vars and verifies dependencies):
```bat
start.bat --check   # Verify imports, Ollama status, and voice models
start.bat           # Launch Alice
```

Or launch directly:
```bash
python main.py
```

---

## Configuration

Copy [`config.example.toml`](config.example.toml) to `config.toml` (already present locally) to tune personas, voices, wake mode, barge-in sensitivity, or app allowlists.

Common tweaks:
- **Speakers self-interrupting?** Raise `barge_in_ratio` to `2.5` or set `barge_in = "headphones"`.
- **Cutting you off mid-sentence?** Raise `end_silence_ms` above `650`.
- **Want Alice to answer without her name?** Set `wake_mode = "always"`.

---

## Testing

```bash
pytest -v
```

Latest run on Python 3.11.14 (`alice311`):
```text
48 passed, 1 skipped
```
Includes unit tests for endpointer/barge-in/wake-word logic, offline command persistence across restarts, pipelined TTS synthesis, headless GUI & Settings validation tests, URL/allowlist security checks, and live integration tests against local Kokoro-82M and Silero VAD ONNX models. *(1 test skipped: optional legacy v1 DB migration test because the original v1 DB is not stored in the repo.)*

---

## Project Structure

```text
.
├── main.py                # PyQt5 entry point & crash logging hook
├── service_container.py   # Single-ingress wiring (UI, voice, memory, LLM, actions)
├── config.py              # Typed dataclass config loader (config.toml)
├── config.example.toml    # Documented configuration template
├── setup_models.py        # Downloads Kokoro-82M & Silero VAD ONNX models
├── start.bat              # Windows launcher with Ollama memory flags & --check
├── actions/               # Offline IntentRouter, allowlisted apps, SQLite reminders
├── ai/                    # Ollama client, streaming pipeline, read-only PromptBuilder
├── memory/                # SQLite schema, hybrid fact extraction, embeddings, recall
├── ui/                    # Compact PyQt5 Chat / Memory / Debug window
├── voice/                 # Silero VAD, semantic endpointer, faster-whisper, Kokoro TTS
└── tests/                 # Unit, E2E, migration, and ONNX model integration tests
```

---

## Performance (Measured on i5-13450HX · 16 GB RAM · RTX 3050 6 GB)

- **Fast-path commands** (`what time is it`, `what is my cpu usage`, `set a timer`): **`0.01–1.50 ms`** intent routing (`0 ms` LLM).
- **Speech recognition (`faster-whisper base.en`, CPU `int8`, `whisper_threads=6`):** **`1,480.2 ms` median** (`1,576.4 ms` P95) on a 2.5 s utterance.
- **Ollama (`qwen3.5:4b`, GPU):** **`466.4 ms` median TTFT** (`833.4 ms` P95) across 30 warm turns; cold model load `~7.7–9.4 s`.
- **Phonemizer (cached `EspeakBackend`):** **`0.6 ms` median** (`1.3 ms` P95).
- **Kokoro-82M (`bf_alice`, CPU ONNX, `tts_threads=4`, `allow_spinning=1`):** **`~1.6–2.1 s` uncontended** first-sentence synthesis.

---

## Security & Privacy

- **100% local runtime:** Voice audio, SQLite memories, and LLM inference stay on your machine. Initial setup requires downloading models (`ollama pull`, `setup_models.py`, optional Hugging Face `all-MiniLM-L6-v2`).
- **Allowlisted app launching:** `AppLauncher` only launches explicitly allowlisted apps using `subprocess.Popen(..., shell=False)`.
- **URL & config validation:** `normalize_url()` blocks `javascript:` / `file://` schemes; `save_config()` validates bounds and writes atomically.
- **Privacy-safe telemetry:** `voice/latency.py` logs numeric timings only—never user transcripts or memories.

---

## Troubleshooting

- **Neural embeddings show `hash-fallback (hash-v1)`:** Ensure `transformers` and `numpy` versions match (verified clean in a fresh venv with `numpy 2.4.6`, `sentence-transformers 6.3.0`, `transformers 5.27.1`, `torch 2.16.0`, `kokoro-onnx 0.7.0`).
- **Slow Kokoro synthesis:** Keep at least 3–4 GB of free system RAM so Windows does not page during ONNX inference, and keep `tts_threads = 4` on hybrid Intel CPUs.
- **Ollama offline at launch:** Built-in commands (timers, reminders, apps, web search, CPU/RAM checks, notes) still work; the header pill shows `Offline (fast-path)`.

---

## Known Limitations & Roadmap

- **Hindi speech recognition:** Kokoro automatically *speaks* Hindi (Devanagari), but *understanding* spoken Hindi requires switching `whisper_model` to a multilingual model and setting `stt_language = "hi"`.
- **No acoustic echo cancellation (AEC):** In speaker mode, barge-in uses a loudness-ratio heuristic. Headphones provide the most reliable full-duplex interruption.
- **Roadmap:** Optional CUDA execution for Kokoro (when VRAM budget permits), multi-room/tray minimize mode, and additional offline desktop tools.

---

## Contributing & License

Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) and [LICENSE](LICENSE) (MIT).
