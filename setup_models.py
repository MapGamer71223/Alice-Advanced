"""One-time model download for Alice's voice.  Run:  python setup_models.py   (add --hq for the higher-quality voice)

  * Kokoro-82M voice (ONNX int8, ~92 MB)  +  voice pack (~28 MB)   -> ./models
  * Whisper speech recognition (default small.en, ~480 MB int8)     -> Hugging Face cache
Silero VAD (2 MB) already ships in ./models.
"""
import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
BASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"


def fetch(url: str, dest: Path):
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"  have {dest.name}")
        return
    print(f"  downloading {dest.name} …")
    tmp = dest.with_suffix(dest.suffix + ".part")

    def hook(blocks, size, total):
        if total > 0:
            sys.stdout.write(f"\r    {min(100, blocks * size * 100 // total)}%")
            sys.stdout.flush()
    urllib.request.urlretrieve(url, tmp, hook)
    tmp.replace(dest)
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hq", action="store_true", help="full-precision Kokoro (326 MB): slightly cleaner voice, a bit slower")
    ap.add_argument("--whisper", default=None, help="whisper model to pre-download (default: from config.toml / small.en)")
    ap.add_argument("--skip-whisper", action="store_true")
    a = ap.parse_args()
    MODELS.mkdir(exist_ok=True)
    print("Voice (Kokoro):")
    fetch(BASE + ("kokoro-v1.0.onnx" if a.hq else "kokoro-v1.0.int8.onnx"),
          MODELS / ("kokoro-v1.0.onnx" if a.hq else "kokoro-v1.0.int8.onnx"))
    fetch(BASE + "voices-v1.0.bin", MODELS / "voices-v1.0.bin")
    if not a.skip_whisper:
        name = a.whisper
        if name is None:
            try:
                from config import load_config
                name = load_config().whisper_model
            except Exception:
                name = "small.en"
        print(f"Speech recognition (Whisper {name}) …")
        try:
            from faster_whisper import download_model
            download_model(name)
            print("  ok")
        except Exception as exc:
            print(f"  could not pre-download ({exc}); it will download on first start instead.")
    print("\nDone. Run start.bat")


if __name__ == "__main__":
    main()
