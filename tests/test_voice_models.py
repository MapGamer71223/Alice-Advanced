"""Runs the REAL Silero VAD and Kokoro models when their files are present (skipped otherwise)."""
from pathlib import Path
import numpy as np
import pytest

from config import ROOT
from voice.vad import FRAME, SAMPLE_RATE, SileroVad, find_vad_model
from voice.stt import Endpointer

K = next((p for p in (ROOT / "models", Path("/tmp/k")) if (p / "voices.bin").exists() or list(p.glob("voices*.bin"))), None)
KOKORO = (next(iter(sorted(K.glob("kokoro*.onnx"))), None), next(iter(sorted(K.glob("voices*.bin"))), None)) if K else (None, None)
need_kokoro = pytest.mark.skipif(not all(KOKORO), reason="kokoro files not present")
need_vad = pytest.mark.skipif(find_vad_model(ROOT) is None, reason="silero_vad.onnx not present")


@pytest.fixture(scope="module")
def tts():
    from voice.tts import KokoroTts
    return KokoroTts(str(KOKORO[0]), str(KOKORO[1]), "bm_george:0.65,bm_lewis:0.35", "hm_omega", 1.0, threads=4)


@need_kokoro
def test_kokoro_blend_hindi_switch_pause_and_level(tts):
    assert tts.voice_label == "bm_george+bm_lewis" and tts._lang == "en-gb"
    c = tts.prepare("Right, that's sorted. Anything else?", lambda: False)
    assert c.sr == 24000 and c.pcm.dtype == np.int16 and len(c.pcm) > c.sr // 2
    assert c.pause_s == 0.24 and 0.7 < np.abs(c.pcm).max() / 32767 <= 0.86      # normalised loudness
    assert abs(int(c.pcm[0])) < 400 and abs(int(c.pcm[-1])) < 400               # faded edges, no clicks
    hi = tts.prepare("नमस्ते, कैसे हैं आप?", lambda: False)
    assert hi is not None and len(hi.pcm) > hi.sr // 2
    assert tts.prepare("   ", lambda: False) is None
    assert tts.prepare("Skipped.", lambda: True) is None                        # honours interruption before synthesising


@need_kokoro
@need_vad
def test_real_vad_hears_real_speech_and_endpointer_gets_exactly_one_utterance(tts):
    clip = tts.prepare("Hello there, could you open YouTube for me please.", lambda: False)
    x = clip.pcm.astype(np.float32) / 32768.0
    x16 = np.interp(np.arange(0, len(x), clip.sr / SAMPLE_RATE), np.arange(len(x)), x).astype(np.float32)
    rng = np.random.default_rng(0)
    quiet = (rng.standard_normal(SAMPLE_RATE) * 0.002).astype(np.float32)        # 1 s of room noise
    sig = np.concatenate([quiet, x16, quiet, quiet])
    vad = SileroVad(find_vad_model(ROOT))
    probs = [vad.prob(sig[i:i + FRAME]) for i in range(0, len(sig) - FRAME, FRAME)]
    n_q = SAMPLE_RATE // FRAME
    assert max(probs[:n_q - 2]) < 0.3                                            # silence is silence
    speech = probs[n_q + 3: n_q + len(x16) // FRAME - 3]
    assert np.mean(np.array(speech) > 0.5) > 0.7                                 # speech is speech

    ev = []
    ep = Endpointer(lambda a: "Hello there, could you open YouTube for me please.", lambda k, t: ev.append((k, t)), sync=True)
    for i, p in enumerate(probs):
        ep.feed(sig[i * FRAME:(i + 1) * FRAME], p)
    assert [k for k, _ in ev].count("start") == 1 and [k for k, _ in ev].count("final") == 1
