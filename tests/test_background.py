import pytest
from ai.ollama_client import OllamaClient, OllamaError
from config import Config


def test_background_client_is_cpu_only_and_strict(tmp_path):
    cfg = Config(data_dir=tmp_path)
    bg = OllamaClient(cfg, background=True)
    bg.list_models = lambda: ["qwen3:4b", "gemma3:4b"]          # only big models installed
    with pytest.raises(OllamaError):
        bg.pick_model()                                          # must NOT fall back to a big model
    bg.list_models = lambda: ["qwen3:4b", "qwen3:1.7b"]
    assert bg.pick_model() == "qwen3:1.7b"
    bg._model = "qwen3:1.7b"; bg._caps["qwen3:1.7b"] = {"thinking"}
    p = bg._payload([{"role": "user", "content": "x"}], None, False)
    assert p["options"]["num_gpu"] == 0 and p["options"]["num_ctx"] == cfg.bg_num_ctx and p["think"] is False
    main = OllamaClient(cfg); main._model = "qwen3:4b"; main._caps["qwen3:4b"] = set()
    assert "num_gpu" not in main._payload([], None, False)["options"]
