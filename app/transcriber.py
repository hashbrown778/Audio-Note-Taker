# app/transcriber.py
import os
import site
from pathlib import Path

_models: dict[str, object] = {}


def _add_nvidia_dll_dirs() -> None:
    """Put pip-installed CUDA DLLs (nvidia-cublas-cu12, nvidia-cudnn-cu12) on the
    Windows DLL search path so CTranslate2 can load them."""
    candidates = site.getsitepackages() + [site.getusersitepackages()]
    for sp in candidates:
        nvidia = Path(sp) / "nvidia"
        if not nvidia.is_dir():
            continue
        for bin_dir in nvidia.glob("*/bin"):
            os.add_dll_directory(str(bin_dir))


def _get_model(model_size: str):
    if model_size not in _models:
        from faster_whisper import WhisperModel
        _add_nvidia_dll_dirs()
        try:
            _models[model_size] = WhisperModel(
                model_size, device="cuda", compute_type="float16"
            )
        except Exception:
            # No CUDA / driver problem: slower but functional
            _models[model_size] = WhisperModel(
                model_size, device="cpu", compute_type="int8"
            )
    return _models[model_size]


def transcribe(wav_path: Path, model_size: str = "medium") -> str:
    model = _get_model(model_size)
    segments, _info = model.transcribe(
        str(wav_path), language="en", vad_filter=True
    )
    return "\n".join(seg.text.strip() for seg in segments)
