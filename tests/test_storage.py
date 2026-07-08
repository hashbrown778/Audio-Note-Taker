import os
import time
from datetime import datetime
from pathlib import Path
from app.storage import (
    SessionPaths, session_paths, list_topics, atomic_write,
    RecentSession, list_recent_sessions, find_orphaned_recordings,
)

WHEN = datetime(2026, 7, 6, 14, 30)


def test_session_paths_layout(tmp_path):
    sp = session_paths(tmp_path, "Bio101", WHEN)
    assert sp.wav == tmp_path / "Transcripts" / "Bio101" / "2026-07-06" / "14-30_audio.wav"
    assert sp.transcript == tmp_path / "Transcripts" / "Bio101" / "2026-07-06" / "14-30_transcript.txt"
    assert sp.notes == tmp_path / "Notes" / "Bio101" / "2026-07-06" / "14-30_notes.md"
    assert sp.wav.parent.is_dir()
    assert sp.notes.parent.is_dir()


def test_same_day_second_session_gets_distinct_names(tmp_path):
    a = session_paths(tmp_path, "Bio101", WHEN)
    b = session_paths(tmp_path, "Bio101", datetime(2026, 7, 6, 16, 5))
    assert a.transcript != b.transcript
    assert b.transcript.name == "16-05_transcript.txt"


def test_list_topics_empty_root(tmp_path):
    assert list_topics(tmp_path) == []


def test_list_topics_sorted(tmp_path):
    session_paths(tmp_path, "Chem", WHEN)
    session_paths(tmp_path, "Bio101", WHEN)
    assert list_topics(tmp_path) == ["Bio101", "Chem"]


def test_atomic_write_creates_file_and_no_tmp_left(tmp_path):
    target = tmp_path / "out.txt"
    atomic_write(target, "hello")
    assert target.read_text(encoding="utf-8") == "hello"
    assert list(tmp_path.glob("*.tmp")) == []


def test_atomic_write_overwrites(tmp_path):
    target = tmp_path / "out.txt"
    atomic_write(target, "one")
    atomic_write(target, "two")
    assert target.read_text(encoding="utf-8") == "two"


def test_list_recent_sessions(tmp_path):
    sp = session_paths(tmp_path, "Bio101", WHEN)
    atomic_write(sp.transcript, "transcript text")
    atomic_write(sp.notes, "notes text")
    sp2 = session_paths(tmp_path, "Chem", datetime(2026, 7, 6, 16, 5))
    atomic_write(sp2.transcript, "only transcript")
    # Force distinct mtimes so newest-first ordering is deterministic
    now = time.time()
    os.utime(sp.transcript, (now - 100, now - 100))
    os.utime(sp2.transcript, (now, now))

    sessions = list_recent_sessions(tmp_path)
    assert len(sessions) == 2
    assert [s.topic for s in sessions] == ["Chem", "Bio101"]  # newest first
    bio = next(s for s in sessions if s.topic == "Bio101")
    assert bio.notes is not None and bio.notes.exists()
    chem = next(s for s in sessions if s.topic == "Chem")
    assert chem.notes is None
    assert "2026-07-06" in bio.label and "14-30" in bio.label


def test_find_orphaned_recordings_wav_without_transcript(tmp_path):
    sp = session_paths(tmp_path, "Bio101", WHEN)
    sp.wav.write_bytes(b"fake wav data")
    assert find_orphaned_recordings(tmp_path) == [sp.wav]


def test_find_orphaned_recordings_excludes_wav_with_transcript(tmp_path):
    sp = session_paths(tmp_path, "Bio101", WHEN)
    sp.wav.write_bytes(b"fake wav data")
    atomic_write(sp.transcript, "transcript text")
    assert find_orphaned_recordings(tmp_path) == []


def test_find_orphaned_recordings_empty_root(tmp_path):
    assert find_orphaned_recordings(tmp_path) == []
