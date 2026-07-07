# app/recorder.py
import ctypes
import threading
from pathlib import Path

import soundfile as sf

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001

MIC_SAMPLERATE = 16000       # whisper-native; small files
LOOPBACK_SAMPLERATE = 48000  # WASAPI native; faster-whisper resamples internally
BLOCK_SECONDS = 0.2


class Recorder:
    def __init__(self):
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._out_path: Path | None = None
        self._error: Exception | None = None

    @property
    def is_recording(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, source: str, out_path: Path) -> None:
        if self.is_recording:
            raise RuntimeError("Already recording.")
        self._stop_event.clear()
        self._error = None
        self._out_path = out_path
        started = threading.Event()
        target = self._record_mic if source == "mic" else self._record_system
        self._thread = threading.Thread(
            target=self._guard, args=(target, started), daemon=True
        )
        self._thread.start()
        started.wait(timeout=5)
        if self._error is not None:
            self._thread.join()
            raise RuntimeError(self._describe(source, self._error))

    def stop(self) -> Path:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
        if self._error is not None:
            raise RuntimeError(f"Recording failed: {self._error}")
        return self._out_path

    def _guard(self, target, started: threading.Event) -> None:
        # Keep-awake is per-thread; hold it for the life of the recording thread.
        ctypes.windll.kernel32.SetThreadExecutionState(
            ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        )
        try:
            target(started)
        except Exception as e:
            self._error = e
        finally:
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
            started.set()  # unblock start() even on immediate failure

    def _record_mic(self, started: threading.Event) -> None:
        import sounddevice as sd
        with sf.SoundFile(
            self._out_path, mode="w", samplerate=MIC_SAMPLERATE,
            channels=1, subtype="PCM_16",
        ) as f:
            def callback(indata, frames, time_info, status):
                f.write(indata.copy())

            with sd.InputStream(
                samplerate=MIC_SAMPLERATE, channels=1, callback=callback
            ):
                started.set()
                self._stop_event.wait()

    def _record_system(self, started: threading.Event) -> None:
        import soundcard as sc
        speaker = sc.default_speaker()
        loopback = sc.get_microphone(speaker.name, include_loopback=True)
        frames = int(LOOPBACK_SAMPLERATE * BLOCK_SECONDS)
        with sf.SoundFile(
            self._out_path, mode="w", samplerate=LOOPBACK_SAMPLERATE,
            channels=2, subtype="PCM_16",
        ) as f:
            with loopback.recorder(samplerate=LOOPBACK_SAMPLERATE) as rec:
                started.set()
                while not self._stop_event.is_set():
                    f.write(rec.record(numframes=frames))

    @staticmethod
    def _describe(source: str, error: Exception) -> str:
        if source == "mic":
            return (
                "Could not open the microphone. Check that a mic is connected and "
                f"that Windows microphone permission is enabled. ({error})"
            )
        return f"Could not capture system audio. ({error})"
