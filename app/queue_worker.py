import queue
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

from app.storage import SessionPaths, atomic_write


@dataclass
class Session:
    topic: str
    when: datetime
    source: str
    paths: SessionPaths
    status: str = "Queued"
    error: str | None = None

    @property
    def label(self) -> str:
        return f"{self.topic}  {self.when:%Y-%m-%d %H-%M}"


class QueueWorker:
    def __init__(
        self,
        transcribe_fn: Callable[[Path], str],
        generate_fn: Callable[[str], str],
        on_update: Callable[[Session], None],
        keep_audio_fn: Callable[[], bool],
    ):
        self._transcribe = transcribe_fn
        self._generate = generate_fn
        self._on_update = on_update
        self._keep_audio = keep_audio_fn
        self._q: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def enqueue(self, session: Session) -> None:
        session.status = "Queued"
        session.error = None
        self._on_update(session)
        self._q.put(session)

    def shutdown(self) -> None:
        self._q.put(None)
        self._thread.join(timeout=10)

    def _run(self) -> None:
        while True:
            session = self._q.get()
            if session is None:
                return
            try:
                self._process(session)
                session.status = "Done"
            except Exception as e:
                session.status = "Failed"
                session.error = str(e)
            self._on_update(session)

    def _process(self, session: Session) -> None:
        if session.paths.transcript.exists():
            text = session.paths.transcript.read_text(encoding="utf-8")
        else:
            session.status = "Transcribing"
            self._on_update(session)
            text = self._transcribe(session.paths.wav)
            atomic_write(session.paths.transcript, text)
            if not self._keep_audio():
                session.paths.wav.unlink(missing_ok=True)
        session.status = "Generating notes"
        self._on_update(session)
        notes = self._generate(text)
        atomic_write(session.paths.notes, notes)
