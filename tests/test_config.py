import json
from pathlib import Path
from app.config import DEFAULTS, load_config, save_config


def test_defaults_have_expected_keys_and_values():
    assert DEFAULTS["whisper_model"] == "medium"
    assert DEFAULTS["ollama_model"] == "llama3.1:8b"
    assert DEFAULTS["keep_audio"] is False
    assert DEFAULTS["default_source"] == "mic"
    assert DEFAULTS["root_dir"].endswith("AudioNotes")


def test_load_missing_file_returns_defaults(tmp_path):
    cfg = load_config(tmp_path / "config.json")
    assert cfg == DEFAULTS


def test_load_merges_partial_file_with_defaults(tmp_path):
    p = tmp_path / "config.json"
    p.write_text(json.dumps({"whisper_model": "large-v3"}), encoding="utf-8")
    cfg = load_config(p)
    assert cfg["whisper_model"] == "large-v3"
    assert cfg["ollama_model"] == "llama3.1:8b"  # default filled in


def test_save_then_load_round_trip(tmp_path):
    p = tmp_path / "config.json"
    cfg = dict(DEFAULTS, keep_audio=True)
    save_config(cfg, p)
    assert load_config(p)["keep_audio"] is True
