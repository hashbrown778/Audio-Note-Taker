# app/recorder.py
import ctypes
import threading
from pathlib import Path

import soundfile as sf

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001

MIC_SAMPLERATE = 16000       # whisper-native; small files
BLOCK_SECONDS = 0.2          # loopback capture block size; native rate/channels read from the device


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
        import pyaudiowpatch as pyaudio

        p = pyaudio.PyAudio()
        try:
            wasapi = p.get_host_api_info_by_type(pyaudio.paWASAPI)
            default_spk = p.get_device_info_by_index(wasapi["defaultOutputDevice"])
            loopback = next(
                lb for lb in p.get_loopback_device_info_generator()
                if default_spk["name"] in lb["name"]
            )
            samplerate = int(loopback["defaultSampleRate"])
            channels = loopback["maxInputChannels"]

            with sf.SoundFile(
                self._out_path, mode="w", samplerate=samplerate,
                channels=channels, subtype="PCM_16",
            ) as f:
                def callback(in_data, frame_count, time_info, status):
                    f.buffer_write(in_data, dtype="int16")
                    return (None, pyaudio.paContinue)

                stream = p.open(
                    format=pyaudio.paInt16,
                    channels=channels,
                    rate=samplerate,
                    input=True,
                    input_device_index=loopback["index"],
                    frames_per_buffer=int(samplerate * BLOCK_SECONDS),
                    stream_callback=callback,
                    start=False,
                )
                try:
                    stream.start_stream()
                    started.set()
                    self._stop_event.wait()
                finally:
                    stream.stop_stream()
                    stream.close()
        finally:
            p.terminate()

    @staticmethod
    def _describe(source: str, error: Exception) -> str:
        if source == "mic":
            return (
                "Could not open the microphone. Check that a mic is connected and "
                f"that Windows microphone permission is enabled. ({error})"
            )
        return f"Could not capture system audio. ({error})"
