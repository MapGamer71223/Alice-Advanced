# Contributing to Alice

Thank you for your interest in contributing to Alice v3!

## Development Setup

1. Create a Python 3.11+ virtual environment:
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # Linux/macOS: source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Copy `config.example.toml` to `config.toml` and download voice models:
   ```bash
   python setup_models.py --hq
   ```

## Running Tests

- Run the headless unit, GUI, and E2E suite:
  ```bash
  pytest -v --ignore=tests/test_voice_models.py
  ```
- Run the full suite (requires local Kokoro-82M & Silero VAD models in `models/`):
  ```bash
  pytest -v
  ```

## Architecture Guidelines

- Preserve the **single-ingress invariant**: all user input (typed or spoken) must enter through `ServiceContainer.handle_user_input(text, source)`.
- Keep `PromptBuilder` read-only with respect to memory state.
- Never execute LLM-generated or user-supplied text through a shell (`shell=False` + allowlist in `actions/builtin.py`).
- Never log user transcripts or personal memory contents in latency/diagnostic logs.
