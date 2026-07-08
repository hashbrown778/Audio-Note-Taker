# app/main.py
from functools import partial
from pathlib import Path

from app import notegen, transcriber
from app.config import load_config
from app.notegen import OllamaBackend
from app.queue_worker import QueueWorker
from app.recorder import Recorder
from app.ui.app_window import AppWindow


def main():
    cfg = load_config()
    Path(cfg["root_dir"]).mkdir(parents=True, exist_ok=True)

    backend = OllamaBackend(cfg["ollama_model"])
    recorder = Recorder()
    worker = QueueWorker(
        transcribe_fn=lambda wav: transcriber.transcribe(wav, cfg["whisper_model"]),
        generate_fn=partial(notegen.generate_notes, complete_fn=backend.complete),
        on_update=lambda s: window.on_session_update(s),
        keep_audio_fn=lambda: cfg["keep_audio"],
    )
    window = AppWindow(cfg, worker, recorder, backend)
    worker.start()
    window.mainloop()
    worker.shutdown()


if __name__ == "__main__":
    main()
