import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass
class SessionPaths:
    wav: Path
    transcript: Path
    notes: Path


def session_paths(root: Path, topic: str, when: datetime) -> SessionPaths:
    date = when.strftime("%Y-%m-%d")
    time = when.strftime("%H-%M")
    tdir = root / "Transcripts" / topic / date
    ndir = root / "Notes" / topic / date
    tdir.mkdir(parents=True, exist_ok=True)
    ndir.mkdir(parents=True, exist_ok=True)
    return SessionPaths(
        wav=tdir / f"{time}_audio.wav",
        transcript=tdir / f"{time}_transcript.txt",
        notes=ndir / f"{time}_notes.md",
    )


def list_topics(root: Path) -> list[str]:
    tdir = root / "Transcripts"
    if not tdir.is_dir():
        return []
    return sorted(p.name for p in tdir.iterdir() if p.is_dir())


def atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


@dataclass
class RecentSession:
    topic: str
    label: str
    transcript: Path
    notes: Path | None


def find_orphaned_recordings(root: Path) -> list[Path]:
    """WAV files under Transcripts/ with no sibling transcript — recorded but never processed."""
    tdir = root / "Transcripts"
    if not tdir.is_dir():
        return []
    orphans = []
    for wav in tdir.glob("*/*/*_audio.wav"):
        transcript = wav.with_name(wav.name.replace("_audio.wav", "_transcript.txt"))
        if not transcript.exists():
            orphans.append(wav)
    return orphans


def list_recent_sessions(root: Path, limit: int = 30) -> list[RecentSession]:
    tdir = root / "Transcripts"
    if not tdir.is_dir():
        return []
    found = sorted(
        tdir.glob("*/*/*_transcript.txt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )[:limit]
    sessions = []
    for t in found:
        topic = t.parent.parent.name
        date = t.parent.name
        time = t.name.removesuffix("_transcript.txt")
        notes = root / "Notes" / topic / date / f"{time}_notes.md"
        sessions.append(RecentSession(
            topic=topic,
            label=f"{topic}  {date} {time}",
            transcript=t,
            notes=notes if notes.exists() else None,
        ))
    return sessions
