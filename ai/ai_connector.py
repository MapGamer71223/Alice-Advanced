import time
import logging
import requests
import json

from typing import Generator, List

# --- Logging setup ---
logging.basicConfig(
    format="[%(asctime)s] %(levelname)s: %(message)s",
    level=logging.INFO
)

_LOG = logging.getLogger(__name__)

OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "phi3:mini"
OLLAMA_TIMEOUT = 120


def warm_ollama(model: str = OLLAMA_MODEL, ollama_url: str = OLLAMA_URL):
    try:
        logging.info("Warming Ollama model...")
        requests.post(
            ollama_url,
            json={
                "model": model,
                "messages": [{"role": "user", "content": "System warm-up"}],
                "stream": False
            },
            timeout=30
        )
        logging.info("Ollama warm load complete.")
    except Exception as e:
        logging.warning(f"Ollama warm load failed: {e}")


def stream_response(
    messages: List[dict],
    model: str = OLLAMA_MODEL,
    ollama_url: str = OLLAMA_URL,
    timeout: int = OLLAMA_TIMEOUT,
) -> Generator[str, None, None]:
    """
    Stream a response from Ollama using proper role-based messages.

    Args:
        messages: List of {"role": ..., "content": ...} dicts
                  with system/user/assistant roles
        model: Ollama model name
        ollama_url: Ollama API endpoint
        timeout: Request timeout in seconds
    """
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "options": {
            "temperature": 0.8,
            "top_p": 0.9,
            "repeat_penalty": 1.1,
            "num_predict": 512,
        }
    }

    try:
        with requests.post(
            ollama_url, json=payload, stream=True, timeout=timeout
        ) as r:
            r.raise_for_status()
            buffer = ""
            for chunk in r.iter_content(chunk_size=512):
                if not chunk:
                    continue
                buffer += chunk.decode("utf-8", errors="ignore")
                while True:
                    try:
                        data, idx = json.JSONDecoder().raw_decode(buffer)
                        buffer = buffer[idx:].lstrip()
                        piece = data.get("message", {}).get("content", "")
                        if piece:
                            yield piece
                        if data.get("done"):
                            return
                    except json.JSONDecodeError:
                        break
    except Exception as e:
        _LOG.error(f"Ollama error: {e}")
        yield "Sorry, I'm having trouble right now."