import time
from datetime import datetime
from pathlib import Path
from app.storage import session_paths, atomic_write
from app.queue_worker import Session, QueueWorker

WHEN = datetime(2026, 7, 6, 14, 30)


def make_session(tmp_path, topic="Bio101", when=WHEN):
    paths = session_paths(tmp_path, topic, when)
    paths.wav.write_bytes(b"fake wav")
    return Session(topic=topic, when=when, source="mic", paths=paths)


def wait_for(predicate, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def run_worker(sessions, transcribe_fn, generate_fn, keep_audio=False):
    updates = []
    worker = QueueWorker(
        transcribe_fn=transcribe_fn,
        generate_fn=generate_fn,
        on_update=lambda s: updates.append((s.label, s.status)),
        keep_audio_fn=lambda: keep_audio,
    )
    worker.start()
    for s in sessions:
        worker.enqueue(s)
    done = wait_for(lambda: all(s.status in ("Done", "Failed") for s in sessions))
    worker.shutdown()
    assert done, f"worker did not finish: {[s.status for s in sessions]}"
    return updates


def test_happy_path_statuses_and_files(tmp_path):
    s = make_session(tmp_path)
    updates = run_worker([s], lambda wav: "the transcript", lambda text: "# notes")
    statuses = [st for (_, st) in updates]
    assert statuses == ["Queued", "Transcribing", "Generating notes", "Done"]
    assert s.paths.transcript.read_text(encoding="utf-8") == "the transcript"
    assert s.paths.notes.read_text(encoding="utf-8") == "# notes"
    assert not s.paths.wav.exists()  # deleted after transcription


def test_keep_audio_preserves_wav(tmp_path):
    s = make_session(tmp_path)
    run_worker([s], lambda wav: "t", lambda text: "n", keep_audio=True)
    assert s.paths.wav.exists()


def test_transcription_failure_keeps_wav_and_marks_failed(tmp_path):
    s = make_session(tmp_path)

    def bad_transcribe(wav):
        raise RuntimeError("CUDA exploded")

    run_worker([s], bad_transcribe, lambda text: "n")
    assert s.status == "Failed"
    assert "CUDA exploded" in s.error
    assert s.paths.wav.exists()
    assert not s.paths.transcript.exists()


def test_notes_failure_keeps_transcript_and_queue_continues(tmp_path):
    s1 = make_session(tmp_path, when=datetime(2026, 7, 6, 9, 0))
    s2 = make_session(tmp_path, when=datetime(2026, 7, 6, 11, 0))

    calls = {"n": 0}

    def flaky_generate(text):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("Ollama isn't running")
        return "notes"

    run_worker([s1, s2], lambda wav: "t", flaky_generate)
    assert s1.status == "Failed" and "Ollama" in s1.error
    assert s1.paths.transcript.exists()  # transcript survived the notes failure
    assert s2.status == "Done"  # queue kept going


def test_retry_skips_transcription_when_transcript_exists(tmp_path):
    s = make_session(tmp_path)
    atomic_write(s.paths.transcript, "existing transcript")
    s.paths.wav.unlink()  # audio already gone

    def boom(wav):
        raise AssertionError("must not re-transcribe")

    seen = {}

    def fake_generate(text):
        seen["text"] = text
        return "notes v2"

    run_worker([s], boom, fake_generate)
    assert s.status == "Done"
    assert seen["text"] == "existing transcript"
    assert s.paths.notes.read_text(encoding="utf-8") == "notes v2"
