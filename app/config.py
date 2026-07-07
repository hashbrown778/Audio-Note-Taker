import json
from pathlib import Path

DEFAULTS = {
    "root_dir": str(Path.home() / "Documents" / "AudioNotes"),
    "whisper_model": "medium",
    "ollama_model": "llama3.1:8b",
    "keep_audio": False,
    "default_source": "mic",
}

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"


def load_config(path: Path = CONFIG_PATH) -> dict:
    cfg = dict(DEFAULTS)
    if path.exists():
        cfg.update(json.loads(path.read_text(encoding="utf-8")))
    return cfg


def save_config(cfg: dict, path: Path = CONFIG_PATH) -> None:
    path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
