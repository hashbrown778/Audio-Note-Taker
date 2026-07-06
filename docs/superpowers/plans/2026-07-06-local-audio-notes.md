# Local Audio Notes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A personal Windows desktop app that records lectures (mic or system audio), transcribes them locally with faster-whisper on the GPU, and generates editable study notes via a local Ollama model — with a FIFO background queue so back-to-back classes never block.

**Architecture:** CustomTkinter single-window app. Four pure-Python modules (`config`, `storage`, `notegen`, plus thin `transcriber`/`recorder` hardware wrappers) feed a single background `QueueWorker` thread that processes one session at a time (Transcribe → save → delete WAV → Generate notes → save). UI thread never blocks; worker posts status updates back via a callback marshalled with `.after()`.

**Tech Stack:** Python 3.12 (venv), CustomTkinter, sounddevice + soundfile (mic→WAV), soundcard (WASAPI loopback), faster-whisper (CUDA FP16, fallback CPU int8), Ollama HTTP API via requests, pytest.

**Spec:** `docs/superpowers/specs/2026-07-06-local-audio-notes-design.md`

## Global Constraints

- Platform: Windows 11; Python 3.11+ (3.12.10 verified on machine); venv at `.venv` in repo root.
- Activate venv before every command: `.venv\Scripts\activate` (or call `.venv\Scripts\python` directly). All `python`/`pytest` commands below assume the venv.
- Transcription locked to English: every faster-whisper call passes `language="en"`.
- Session status strings, exact: `Recording`, `Queued`, `Transcribing`, `Generating notes`, `Done`, `Failed`.
- File naming, exact: `<root>/Transcripts/<Topic>/<YYYY-MM-DD>/HH-MM_audio.wav`, same folder `HH-MM_transcript.txt`; `<root>/Notes/<Topic>/<YYYY-MM-DD>/HH-MM_notes.md`.
- Config defaults, verbatim: root_dir=`~/Documents/AudioNotes`, whisper_model=`medium`, ollama_model=`llama3.1:8b`, keep_audio=`false`, default_source=`mic`.
- All text files written via `storage.atomic_write` (temp file + `os.replace`) — never a bare `open(...).write()`.
- WAV is deleted only after transcription succeeds, and only if keep_audio is false.
- A failed job never blocks the queue; later jobs keep processing.
- Commit at the end of every task.

## File Structure

```
app/
├── __init__.py
├── main.py            — entry point; loads config, wires modules, starts UI
├── config.py          — config.json load/save with defaults
├── storage.py         — SessionPaths, folder layout, topic scan, atomic writes, recent sessions
├── recorder.py        — Recorder class: mic (sounddevice) / system loopback (soundcard) → WAV; keep-awake
├── transcriber.py     — faster-whisper wrapper (model cache, CUDA→CPU fallback, NVIDIA DLL paths)
├── notegen.py         — chunk_transcript, generate_notes (map-reduce), OllamaBackend
├── queue_worker.py    — Session dataclass + QueueWorker FIFO thread
└── ui/
    ├── __init__.py
    ├── app_window.py      — main window: record controls, sessions panel, transcript/notes panes
    └── settings_dialog.py — settings editor over config.json
tests/
├── test_config.py
├── test_storage.py
├── test_notegen.py
└── test_queue_worker.py
requirements.txt
.gitignore
README.md
```

---

### Task 1: Project scaffold

**Files:**
- Create: `requirements.txt`, `.gitignore`, `app/__init__.py`, `app/ui/__init__.py`, `tests/__init__.py`

**Interfaces:**
- Produces: a working venv with all dependencies installed and pytest runnable; the `app` and `app.ui` packages importable.

- [ ] **Step 1: Create venv and package skeleton**

```powershell
python -m venv .venv
New-Item -ItemType Directory -Force app, app\ui, tests
New-Item -ItemType File app\__init__.py, app\ui\__init__.py, tests\__init__.py
```

- [ ] **Step 2: Write `.gitignore`**

```gitignore
.venv/
__pycache__/
*.pyc
config.json
.pytest_cache/
```

- [ ] **Step 3: Write `requirements.txt`**

```
customtkinter>=5.2
sounddevice>=0.4.6
soundfile>=0.12
SoundCard>=0.4.3
faster-whisper>=1.0
nvidia-cublas-cu12
nvidia-cudnn-cu12
requests>=2.31
numpy
pytest>=8.0
```

(`nvidia-cublas-cu12` / `nvidia-cudnn-cu12` provide the CUDA DLLs faster-whisper's CTranslate2 needs on Windows; Task 6 wires them onto the DLL search path.)

- [ ] **Step 4: Install and verify**

```powershell
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -c "import customtkinter, sounddevice, soundfile, soundcard, faster_whisper, requests; print('ok')"
.venv\Scripts\python -m pytest --collect-only
```

Expected: `ok`, then pytest reports "no tests ran" without import errors.

- [ ] **Step 5: Commit**

```bash
git add .gitignore requirements.txt app tests
git commit -m "chore: project scaffold with venv dependencies"
```

---

### Task 2: Config module

**Files:**
- Create: `app/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces:
  - `DEFAULTS: dict` — keys `root_dir` (str), `whisper_model` (str), `ollama_model` (str), `keep_audio` (bool), `default_source` (str)
  - `load_config(path: Path) -> dict` — missing file or missing keys → defaults merged in
  - `save_config(cfg: dict, path: Path) -> None`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_config.py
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv\Scripts\python -m pytest tests/test_config.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'app.config'`

- [ ] **Step 3: Write the implementation**

```python
# app/config.py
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv\Scripts\python -m pytest tests/test_config.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add app/config.py tests/test_config.py
git commit -m "feat: config load/save with defaults"
```

---

### Task 3: Storage module

**Files:**
- Create: `app/storage.py`
- Test: `tests/test_storage.py`

**Interfaces:**
- Consumes: nothing (stdlib only).
- Produces:
  - `SessionPaths` dataclass — fields `wav: Path`, `transcript: Path`, `notes: Path`
  - `session_paths(root: Path, topic: str, when: datetime) -> SessionPaths` — creates both dirs
  - `list_topics(root: Path) -> list[str]` — sorted topic folder names under `<root>/Transcripts`
  - `atomic_write(path: Path, text: str) -> None`
  - `RecentSession` dataclass — fields `topic: str`, `label: str`, `transcript: Path`, `notes: Path | None`
  - `list_recent_sessions(root: Path, limit: int = 30) -> list[RecentSession]` — newest first

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_storage.py
from datetime import datetime
from pathlib import Path
from app.storage import (
    SessionPaths, session_paths, list_topics, atomic_write,
    RecentSession, list_recent_sessions,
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

    sessions = list_recent_sessions(tmp_path)
    assert len(sessions) == 2
    topics = {s.topic for s in sessions}
    assert topics == {"Bio101", "Chem"}
    bio = next(s for s in sessions if s.topic == "Bio101")
    assert bio.notes is not None and bio.notes.exists()
    chem = next(s for s in sessions if s.topic == "Chem")
    assert chem.notes is None
    assert "2026-07-06" in bio.label and "14-30" in bio.label
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv\Scripts\python -m pytest tests/test_storage.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'app.storage'`

- [ ] **Step 3: Write the implementation**

```python
# app/storage.py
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv\Scripts\python -m pytest tests/test_storage.py -v`
Expected: 7 passed

- [ ] **Step 5: Commit**

```bash
git add app/storage.py tests/test_storage.py
git commit -m "feat: storage layout, atomic writes, topic and session scanning"
```

---

### Task 4: Note generation — chunking and map-reduce

**Files:**
- Create: `app/notegen.py` (chunking + generate_notes + prompts; the Ollama backend is Task 5 in this same file)
- Test: `tests/test_notegen.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `chunk_transcript(text: str, max_words: int = 3000) -> list[str]` — splits at sentence boundaries, each chunk ≤ max_words (a single sentence longer than max_words becomes its own chunk)
  - `generate_notes(transcript: str, complete_fn: Callable[[str], str]) -> str` — single chunk → one `NOTES_PROMPT` call; multiple chunks → `CHUNK_PROMPT` per chunk then one `COMBINE_PROMPT` call; empty transcript → `""`
  - Module constants `NOTES_PROMPT`, `CHUNK_PROMPT`, `COMBINE_PROMPT` (each contains a `{text}` placeholder)

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_notegen.py
from app.notegen import chunk_transcript, generate_notes


def make_text(n_sentences, words_per_sentence=10):
    sentence = " ".join(["word"] * (words_per_sentence - 1)) + " end."
    return " ".join([sentence] * n_sentences)


def test_short_text_is_single_chunk():
    text = make_text(5)
    assert chunk_transcript(text, max_words=3000) == [text]


def test_empty_text_gives_no_chunks():
    assert chunk_transcript("   ") == []


def test_long_text_splits_within_budget():
    text = make_text(100, words_per_sentence=10)  # 1000 words
    chunks = chunk_transcript(text, max_words=300)
    assert len(chunks) == 4  # 30 sentences per chunk
    for c in chunks:
        assert len(c.split()) <= 300
        assert c.rstrip().endswith("end.")  # splits at sentence boundaries
    assert " ".join(chunks).split() == text.split()  # nothing lost


def test_generate_notes_single_chunk_one_call():
    calls = []

    def fake(prompt):
        calls.append(prompt)
        return "NOTES"

    result = generate_notes("Short lecture. Two sentences.", fake)
    assert result == "NOTES"
    assert len(calls) == 1
    assert "Short lecture." in calls[0]


def test_generate_notes_map_reduce_for_long_transcript(monkeypatch):
    import app.notegen as ng
    monkeypatch.setattr(ng, "MAX_CHUNK_WORDS", 300)
    text = make_text(100, words_per_sentence=10)  # 1000 words -> 4 chunks
    calls = []

    def fake(prompt):
        calls.append(prompt)
        return f"SUMMARY{len(calls)}"

    result = generate_notes(text, fake)
    assert len(calls) == 5  # 4 chunk summaries + 1 combine
    assert "SUMMARY1" in calls[-1] and "SUMMARY4" in calls[-1]
    assert result == "SUMMARY5"


def test_generate_notes_empty_transcript():
    def boom(prompt):
        raise AssertionError("should not be called")
    assert generate_notes("", boom) == ""
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv\Scripts\python -m pytest tests/test_notegen.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'app.notegen'`

- [ ] **Step 3: Write the implementation**

```python
# app/notegen.py
import re
from typing import Callable

MAX_CHUNK_WORDS = 3000  # ~4000 tokens; fits an 8192 num_ctx with prompt + output room

NOTES_PROMPT = """You are turning a lecture transcript into structured study notes.
Write Markdown with: key topics as ## headings, bullet-point explanations under each,
an "## Important terms" section defining key terms, and a "## Mentions" section listing
any assignments, exams, or deadlines the speaker called out (write "None" if there are none).
Be faithful to the transcript; do not invent content.

Transcript:
{text}

Study notes:"""

CHUNK_PROMPT = """Summarize this segment of a lecture transcript. Capture the main points,
key terms with definitions, and any assignments/exams/deadlines mentioned. Use concise bullets.

Segment:
{text}

Segment summary:"""

COMBINE_PROMPT = """Below are ordered summaries of consecutive segments of one lecture.
Combine them into a single set of structured study notes in Markdown with: key topics as
## headings, bullet-point explanations, an "## Important terms" section, and a "## Mentions"
section listing any assignments, exams, or deadlines (write "None" if there are none).
Merge duplicate topics; keep the lecture's order.

Segment summaries:
{text}

Study notes:"""


def chunk_transcript(text: str, max_words: int = None) -> list[str]:
    if max_words is None:
        max_words = MAX_CHUNK_WORDS
    if not text.strip():
        return []
    if len(text.split()) <= max_words:
        return [text]
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    current: list[str] = []
    count = 0
    for sentence in sentences:
        n = len(sentence.split())
        if current and count + n > max_words:
            chunks.append(" ".join(current))
            current, count = [], 0
        current.append(sentence)
        count += n
    if current:
        chunks.append(" ".join(current))
    return chunks


def generate_notes(transcript: str, complete_fn: Callable[[str], str]) -> str:
    chunks = chunk_transcript(transcript)
    if not chunks:
        return ""
    if len(chunks) == 1:
        return complete_fn(NOTES_PROMPT.format(text=chunks[0]))
    summaries = [complete_fn(CHUNK_PROMPT.format(text=c)) for c in chunks]
    return complete_fn(COMBINE_PROMPT.format(text="\n\n---\n\n".join(summaries)))
```

Note: `chunk_transcript`'s `max_words=None` default defers to the module constant so the map-reduce test can monkeypatch `MAX_CHUNK_WORDS` and `generate_notes` picks it up.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv\Scripts\python -m pytest tests/test_notegen.py -v`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add app/notegen.py tests/test_notegen.py
git commit -m "feat: transcript chunking and map-reduce note generation"
```

---

### Task 5: Ollama backend

**Files:**
- Modify: `app/notegen.py` (append the backend class)
- Test: `tests/test_notegen.py` (append backend tests)

**Interfaces:**
- Consumes: `requests` (HTTP to local Ollama).
- Produces:
  - `OllamaBackend(model: str, host: str = "http://localhost:11434")`
  - `.complete(prompt: str) -> str` — POST `/api/generate` with `stream: False`, `options: {"num_ctx": 8192}`; returns `response` field; connection error → `RuntimeError("Ollama isn't running — start the Ollama app and retry.")`
  - `.ensure_model(status_cb: Callable[[str], None]) -> None` — checks GET `/api/tags`; if model absent, blocking POST `/api/pull`, reporting via `status_cb`

- [ ] **Step 1: Write the failing tests (append to `tests/test_notegen.py`)**

```python
# append to tests/test_notegen.py
import requests
from app.notegen import OllamaBackend


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def json(self):
        return self._payload

    def raise_for_status(self):
        pass


def test_ollama_complete_posts_prompt(monkeypatch):
    captured = {}

    def fake_post(url, json=None, timeout=None):
        captured["url"] = url
        captured["json"] = json
        return FakeResponse({"response": " generated text "})

    monkeypatch.setattr(requests, "post", fake_post)
    backend = OllamaBackend("llama3.1:8b")
    result = backend.complete("my prompt")
    assert result == "generated text"
    assert captured["url"] == "http://localhost:11434/api/generate"
    assert captured["json"]["model"] == "llama3.1:8b"
    assert captured["json"]["prompt"] == "my prompt"
    assert captured["json"]["stream"] is False
    assert captured["json"]["options"]["num_ctx"] == 8192


def test_ollama_complete_connection_error_message(monkeypatch):
    def fake_post(url, json=None, timeout=None):
        raise requests.ConnectionError()

    monkeypatch.setattr(requests, "post", fake_post)
    backend = OllamaBackend("llama3.1:8b")
    try:
        backend.complete("x")
        assert False, "expected RuntimeError"
    except RuntimeError as e:
        assert "Ollama isn't running" in str(e)


def test_ensure_model_pulls_when_missing(monkeypatch):
    events = []

    def fake_get(url, timeout=None):
        return FakeResponse({"models": [{"name": "other:latest"}]})

    def fake_post(url, json=None, timeout=None):
        events.append(("pull", json["model"]))
        return FakeResponse({"status": "success"})

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(requests, "post", fake_post)
    backend = OllamaBackend("llama3.1:8b")
    backend.ensure_model(status_cb=lambda msg: events.append(("status", msg)))
    assert ("pull", "llama3.1:8b") in events


def test_ensure_model_skips_when_present(monkeypatch):
    def fake_get(url, timeout=None):
        return FakeResponse({"models": [{"name": "llama3.1:8b"}]})

    def fake_post(url, json=None, timeout=None):
        raise AssertionError("should not pull")

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(requests, "post", fake_post)
    OllamaBackend("llama3.1:8b").ensure_model(status_cb=lambda m: None)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv\Scripts\python -m pytest tests/test_notegen.py -v`
Expected: first 6 pass; the 4 new tests FAIL with `ImportError: cannot import name 'OllamaBackend'`

- [ ] **Step 3: Append the implementation to `app/notegen.py`**

```python
# append to app/notegen.py
import requests


class OllamaBackend:
    def __init__(self, model: str, host: str = "http://localhost:11434"):
        self.model = model
        self.host = host

    def complete(self, prompt: str) -> str:
        try:
            r = requests.post(
                f"{self.host}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"num_ctx": 8192},
                },
                timeout=600,
            )
        except requests.ConnectionError:
            raise RuntimeError(
                "Ollama isn't running — start the Ollama app and retry."
            )
        r.raise_for_status()
        return r.json()["response"].strip()

    def ensure_model(self, status_cb: Callable[[str], None]) -> None:
        try:
            r = requests.get(f"{self.host}/api/tags", timeout=10)
        except requests.ConnectionError:
            raise RuntimeError(
                "Ollama isn't running — start the Ollama app and retry."
            )
        names = [m["name"] for m in r.json().get("models", [])]
        if any(n == self.model or n.split(":")[0] == self.model for n in names):
            return
        status_cb(f"Downloading model {self.model} (several GB, one-time)...")
        r = requests.post(
            f"{self.host}/api/pull",
            json={"model": self.model, "stream": False},
            timeout=3600,
        )
        r.raise_for_status()
        status_cb(f"Model {self.model} ready.")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv\Scripts\python -m pytest tests/test_notegen.py -v`
Expected: 10 passed

- [ ] **Step 5: Manual smoke test against real Ollama**

```powershell
.venv\Scripts\python -c "from app.notegen import OllamaBackend; b = OllamaBackend('llama3.1:8b'); b.ensure_model(print); print(b.complete('Say hello in five words.'))"
```

Expected: on first run, a download message then a short completion. (Ollama app must be running; the model download is ~4.7 GB — let it finish, later tasks need it.)

- [ ] **Step 6: Commit**

```bash
git add app/notegen.py tests/test_notegen.py
git commit -m "feat: Ollama backend with model auto-pull"
```

---

### Task 6: Transcriber

**Files:**
- Create: `app/transcriber.py`

**Interfaces:**
- Consumes: `faster_whisper.WhisperModel`.
- Produces: `transcribe(wav_path: Path, model_size: str = "medium") -> str` — English-locked, model cached per size, CUDA float16 first then CPU int8 fallback.

No unit tests — this wraps GPU hardware; verification is a manual smoke test with real audio. (Queue integration is tested with fakes in Task 7.)

- [ ] **Step 1: Write the implementation**

```python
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
```

- [ ] **Step 2: Manual smoke test**

Record a short WAV with the stock Windows Voice Recorder app (or any existing speech WAV/MP3 — faster-whisper accepts both), save as `scratch_test.wav` in the repo root, then:

```powershell
.venv\Scripts\python -c "from pathlib import Path; from app.transcriber import transcribe; print(transcribe(Path('scratch_test.wav')))"
```

Expected: first run downloads the `medium` model (~1.5 GB, one-time, cached in `~/.cache/huggingface`), then prints a correct transcript of the clip. Confirm it used CUDA: run again and it should transcribe a 30-second clip in a few seconds. Delete `scratch_test.wav` afterward.

- [ ] **Step 3: Commit**

```bash
git add app/transcriber.py
git commit -m "feat: faster-whisper transcriber with CUDA and CPU fallback"
```

---

### Task 7: Queue worker

**Files:**
- Create: `app/queue_worker.py`
- Test: `tests/test_queue_worker.py`

**Interfaces:**
- Consumes: `storage.SessionPaths`, `storage.atomic_write`.
- Produces:
  - `Session` dataclass — fields `topic: str`, `when: datetime`, `source: str`, `paths: SessionPaths`, `status: str = "Queued"`, `error: str | None = None`; property `label -> str` (`f"{topic}  {when:%Y-%m-%d %H-%M}"`)
  - `QueueWorker(transcribe_fn: Callable[[Path], str], generate_fn: Callable[[str], str], on_update: Callable[[Session], None], keep_audio_fn: Callable[[], bool])`
  - `.start()`, `.enqueue(session: Session)`, `.shutdown()` (drains nothing; just stops the thread after current job)
  - Behavior: FIFO one at a time; statuses per Global Constraints; skips transcription if `session.paths.transcript` already exists (this is how retry-after-notes-failure works); deletes WAV only after successful transcription and only if `keep_audio_fn()` is falsy; any exception → status `Failed`, `error` set, queue continues.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_queue_worker.py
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv\Scripts\python -m pytest tests/test_queue_worker.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'app.queue_worker'`

- [ ] **Step 3: Write the implementation**

```python
# app/queue_worker.py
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv\Scripts\python -m pytest tests/test_queue_worker.py -v`
Expected: 5 passed. Then run the whole suite: `.venv\Scripts\python -m pytest -v` — all tests pass.

- [ ] **Step 5: Commit**

```bash
git add app/queue_worker.py tests/test_queue_worker.py
git commit -m "feat: FIFO queue worker with retry-aware processing"
```

---

### Task 8: Recorder

**Files:**
- Create: `app/recorder.py`

**Interfaces:**
- Consumes: `sounddevice`, `soundfile`, `soundcard`, `ctypes` (keep-awake).
- Produces:
  - `Recorder()` — `.start(source: str, out_path: Path) -> None` (source `"mic"` or `"system"`; raises `RuntimeError` with a readable message if the device is unavailable), `.stop() -> Path`, `.is_recording: bool`
  - Holds a Windows keep-awake request (`SetThreadExecutionState`) for the duration of recording.

No unit tests — hardware capture; verified by the manual smoke test below and end-to-end in Task 11.

- [ ] **Step 1: Write the implementation**

```python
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
```

- [ ] **Step 2: Manual smoke test — mic**

```powershell
.venv\Scripts\python -c "import time; from pathlib import Path; from app.recorder import Recorder; r = Recorder(); r.start('mic', Path('mic_test.wav')); print('Recording 5s - speak now'); time.sleep(5); print(r.stop())"
```

Speak during the 5 seconds, then play `mic_test.wav` (double-click) — your voice should be audible.

- [ ] **Step 3: Manual smoke test — system audio**

Play any audio (a YouTube video), then:

```powershell
.venv\Scripts\python -c "import time; from pathlib import Path; from app.recorder import Recorder; r = Recorder(); r.start('system', Path('sys_test.wav')); time.sleep(5); print(r.stop())"
```

Play `sys_test.wav` — the captured system audio should be audible. Delete both test WAVs afterward.

- [ ] **Step 4: Commit**

```bash
git add app/recorder.py
git commit -m "feat: mic and system-audio recorder with keep-awake"
```

---

### Task 9: Main window and wiring

**Files:**
- Create: `app/ui/app_window.py`, `app/main.py`

**Interfaces:**
- Consumes: everything from Tasks 2–8, exact signatures as listed in their Produces blocks.
- Produces:
  - `AppWindow(cfg: dict, worker: QueueWorker, recorder: Recorder, backend: OllamaBackend)` — CustomTkinter root window; method `on_session_update(session: Session)` safe to call from any thread (marshals via `self.after`); method `open_settings()` stub wired in Task 10 (button exists, disabled until then).
  - `app/main.py` runnable via `python -m app.main`.
  - Layout: left column = topic dropdown + "New topic" entry, source segmented button (Microphone / System audio), Record/Stop button, status line; middle = scrollable Sessions panel; right = read-only transcript box, editable notes box, Save notes button.

- [ ] **Step 1: Write `app/ui/app_window.py`**

```python
# app/ui/app_window.py
import threading
from datetime import datetime
from pathlib import Path

import customtkinter as ctk

from app.queue_worker import Session
from app.storage import list_topics, list_recent_sessions, session_paths, atomic_write

NEW_TOPIC = "New topic..."


class AppWindow(ctk.CTk):
    def __init__(self, cfg, worker, recorder, backend):
        super().__init__()
        self.cfg = cfg
        self.worker = worker
        self.recorder = recorder
        self.backend = backend
        self.current_session: Session | None = None
        self.session_rows: dict[int, ctk.CTkFrame] = {}
        self.sessions: list[Session] = []

        self.title("Audio Notes")
        self.geometry("1200x720")
        ctk.set_appearance_mode("dark")
        self.grid_columnconfigure(2, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self._build_controls()
        self._build_sessions_panel()
        self._build_detail_pane()
        self._load_recent_from_disk()
        self._check_backend_async()

    # ----- left column -----
    def _build_controls(self):
        left = ctk.CTkFrame(self, width=260)
        left.grid(row=0, column=0, sticky="nsw", padx=8, pady=8)

        ctk.CTkLabel(left, text="Topic").pack(anchor="w", padx=10, pady=(10, 0))
        topics = list_topics(Path(self.cfg["root_dir"])) + [NEW_TOPIC]
        self.topic_menu = ctk.CTkOptionMenu(
            left, values=topics or [NEW_TOPIC], command=self._on_topic_choice
        )
        self.topic_menu.pack(fill="x", padx=10, pady=4)
        self.new_topic_entry = ctk.CTkEntry(left, placeholder_text="Type new topic name")
        if not topics or topics == [NEW_TOPIC]:
            self.topic_menu.set(NEW_TOPIC)
            self.new_topic_entry.pack(fill="x", padx=10, pady=4)

        ctk.CTkLabel(left, text="Audio source").pack(anchor="w", padx=10, pady=(12, 0))
        self.source_seg = ctk.CTkSegmentedButton(
            left, values=["Microphone", "System audio"]
        )
        self.source_seg.set(
            "Microphone" if self.cfg["default_source"] == "mic" else "System audio"
        )
        self.source_seg.pack(fill="x", padx=10, pady=4)

        self.record_btn = ctk.CTkButton(
            left, text="● Record", height=44, command=self._on_record_stop
        )
        self.record_btn.pack(fill="x", padx=10, pady=(16, 4))

        self.status_label = ctk.CTkLabel(left, text="Ready", wraplength=230)
        self.status_label.pack(anchor="w", padx=10, pady=8)

        self.settings_btn = ctk.CTkButton(
            left, text="Settings", fg_color="gray30", state="disabled"
        )
        self.settings_btn.pack(side="bottom", fill="x", padx=10, pady=10)

    def _on_topic_choice(self, choice):
        if choice == NEW_TOPIC:
            self.new_topic_entry.pack(fill="x", padx=10, pady=4)
        else:
            self.new_topic_entry.pack_forget()

    def _selected_topic(self) -> str | None:
        choice = self.topic_menu.get()
        if choice == NEW_TOPIC:
            name = self.new_topic_entry.get().strip()
            return name or None
        return choice

    # ----- record / stop -----
    def _on_record_stop(self):
        if self.recorder.is_recording:
            self._stop_recording()
        else:
            self._start_recording()

    def _start_recording(self):
        topic = self._selected_topic()
        if not topic:
            self._set_status("Pick a topic (or type a new one) first.")
            return
        source = "mic" if self.source_seg.get() == "Microphone" else "system"
        when = datetime.now()
        paths = session_paths(Path(self.cfg["root_dir"]), topic, when)
        try:
            self.recorder.start(source, paths.wav)
        except RuntimeError as e:
            self._set_status(str(e))
            return
        self.current_session = Session(
            topic=topic, when=when, source=source, paths=paths, status="Recording"
        )
        self._add_session_row(self.current_session)
        self.record_btn.configure(text="■ Stop", fg_color="#b03030")
        self._set_status(f"Recording {topic}...")
        self._refresh_topics(topic)

    def _stop_recording(self):
        try:
            self.recorder.stop()
        except RuntimeError as e:
            self._set_status(str(e))
        session = self.current_session
        self.current_session = None
        self.record_btn.configure(text="● Record", fg_color=["#3B8ED0", "#1F6AA5"])
        self._set_status("Ready")
        if session is not None:
            self.worker.enqueue(session)

    def _refresh_topics(self, ensure: str):
        topics = list_topics(Path(self.cfg["root_dir"]))
        if ensure not in topics:
            topics.append(ensure)
        self.topic_menu.configure(values=sorted(topics) + [NEW_TOPIC])
        self.topic_menu.set(ensure)
        self.new_topic_entry.pack_forget()

    # ----- sessions panel -----
    def _build_sessions_panel(self):
        self.sessions_frame = ctk.CTkScrollableFrame(self, width=320, label_text="Sessions")
        self.sessions_frame.grid(row=0, column=1, sticky="nsw", padx=(0, 8), pady=8)

    def _add_session_row(self, session: Session):
        row = ctk.CTkFrame(self.sessions_frame)
        row.pack(fill="x", pady=2)
        name = ctk.CTkLabel(row, text=session.label, anchor="w")
        name.pack(side="left", padx=6, fill="x", expand=True)
        status = ctk.CTkLabel(row, text=session.status, width=110, anchor="e")
        status.pack(side="right", padx=6)
        row.status_label = status
        row.retry_btn = None
        for widget in (row, name):
            widget.bind("<Button-1>", lambda e, s=session: self._open_session(s))
        self.sessions.append(session)
        self.session_rows[id(session)] = row

    def on_session_update(self, session: Session):
        """Called from the worker thread — marshal to the UI thread."""
        self.after(0, self._apply_session_update, session)

    def _apply_session_update(self, session: Session):
        row = self.session_rows.get(id(session))
        if row is None:
            self._add_session_row(session)
            row = self.session_rows[id(session)]
        row.status_label.configure(text=session.status)
        if session.status == "Failed":
            row.status_label.configure(text_color="#e05050")
            self._set_status(f"{session.label} failed: {session.error}")
            if row.retry_btn is None:
                row.retry_btn = ctk.CTkButton(
                    row, text="Retry", width=54,
                    command=lambda s=session: self._retry(s),
                )
                row.retry_btn.pack(side="right", padx=4)
        elif session.status == "Done":
            row.status_label.configure(text_color="#50c878")
            if row.retry_btn is not None:
                row.retry_btn.destroy()
                row.retry_btn = None

    def _retry(self, session: Session):
        row = self.session_rows[id(session)]
        row.status_label.configure(text_color=("gray10", "gray90"))
        self.worker.enqueue(session)

    def _load_recent_from_disk(self):
        for recent in list_recent_sessions(Path(self.cfg["root_dir"])):
            row = ctk.CTkFrame(self.sessions_frame)
            row.pack(fill="x", pady=2)
            name = ctk.CTkLabel(row, text=recent.label, anchor="w")
            name.pack(side="left", padx=6, fill="x", expand=True)
            status = ctk.CTkLabel(
                row, text="Done" if recent.notes else "No notes",
                width=110, anchor="e",
            )
            status.pack(side="right", padx=6)
            for widget in (row, name):
                widget.bind(
                    "<Button-1>",
                    lambda e, r=recent: self._open_files(r.transcript, r.notes),
                )

    # ----- detail pane -----
    def _build_detail_pane(self):
        right = ctk.CTkFrame(self)
        right.grid(row=0, column=2, sticky="nsew", padx=(0, 8), pady=8)
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=1)
        right.grid_rowconfigure(3, weight=2)

        ctk.CTkLabel(right, text="Transcript").grid(row=0, column=0, sticky="w", padx=8)
        self.transcript_box = ctk.CTkTextbox(right, state="disabled", wrap="word")
        self.transcript_box.grid(row=1, column=0, sticky="nsew", padx=8, pady=4)

        ctk.CTkLabel(right, text="Notes (editable)").grid(row=2, column=0, sticky="w", padx=8)
        self.notes_box = ctk.CTkTextbox(right, wrap="word")
        self.notes_box.grid(row=3, column=0, sticky="nsew", padx=8, pady=4)

        self.save_btn = ctk.CTkButton(right, text="Save notes", command=self._save_notes)
        self.save_btn.grid(row=4, column=0, sticky="e", padx=8, pady=(0, 8))
        self._open_notes_path: Path | None = None

    def _open_session(self, session: Session):
        self._open_files(
            session.paths.transcript if session.paths.transcript.exists() else None,
            session.paths.notes if session.paths.notes.exists() else None,
        )

    def _open_files(self, transcript: Path | None, notes: Path | None):
        self.transcript_box.configure(state="normal")
        self.transcript_box.delete("1.0", "end")
        if transcript and transcript.exists():
            self.transcript_box.insert("1.0", transcript.read_text(encoding="utf-8"))
        self.transcript_box.configure(state="disabled")

        self.notes_box.delete("1.0", "end")
        self._open_notes_path = notes
        if notes and notes.exists():
            self.notes_box.insert("1.0", notes.read_text(encoding="utf-8"))

    def _save_notes(self):
        if self._open_notes_path is None:
            self._set_status("No notes file open.")
            return
        atomic_write(self._open_notes_path, self.notes_box.get("1.0", "end-1c"))
        self._set_status(f"Saved {self._open_notes_path.name}")

    # ----- misc -----
    def _set_status(self, msg: str):
        self.status_label.configure(text=msg)

    def _check_backend_async(self):
        def check():
            try:
                self.backend.ensure_model(
                    lambda msg: self.after(0, self._set_status, msg)
                )
            except Exception as e:
                self.after(0, self._set_status, str(e))

        threading.Thread(target=check, daemon=True).start()
```

- [ ] **Step 2: Write `app/main.py`**

```python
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
```

Note: `generate_notes(transcript, complete_fn)` takes transcript positionally, so `partial(..., complete_fn=backend.complete)` matches the Task 4 signature. `on_update` closes over `window`, which is assigned before `worker.start()` runs any job.

- [ ] **Step 3: Manual verification**

```powershell
.venv\Scripts\python -m app.main
```

Checklist:
- Window opens: controls left, empty Sessions panel middle, transcript/notes right.
- With no topics yet, dropdown shows "New topic..." and the entry is visible; typing `Test` and clicking **● Record** starts recording (button turns red **■ Stop**), status shows "Recording Test...".
- Speak a couple of sentences, click **■ Stop**: a session row appears, status walks Queued → Transcribing → Generating notes → Done (first run may pause on model downloads — status line explains).
- Clicking the Done row shows the transcript (read-only) and generated Markdown notes (editable); edit a line, click **Save notes**, status confirms; the file on disk under `Documents/AudioNotes/Notes/Test/<date>/` contains the edit.
- The WAV file is gone from the Transcripts folder (keep_audio=false default).
- Quit Ollama, record another short session: row ends `Failed` with a Retry button, status explains Ollama isn't running; other UI stays responsive. Start Ollama, click **Retry**: it re-runs notes only and finishes Done.
- Restart the app: the previous sessions appear in the panel from disk and open on click.

- [ ] **Step 4: Commit**

```bash
git add app/ui/app_window.py app/main.py
git commit -m "feat: main window with recording flow, sessions panel, notes editor"
```

---

### Task 10: Settings dialog

**Files:**
- Create: `app/ui/settings_dialog.py`
- Modify: `app/ui/app_window.py` (enable the Settings button)

**Interfaces:**
- Consumes: `config.save_config`, `config.CONFIG_PATH`.
- Produces: `SettingsDialog(parent, cfg: dict, on_save: Callable[[], None])` — edits the live `cfg` dict in place and persists it; fields: root folder (entry + Browse), whisper model (`medium`/`large-v3` dropdown), Ollama model (entry), keep audio (checkbox), default source (`mic`/`system` dropdown).

- [ ] **Step 1: Write `app/ui/settings_dialog.py`**

```python
# app/ui/settings_dialog.py
from tkinter import filedialog

import customtkinter as ctk

from app.config import save_config


class SettingsDialog(ctk.CTkToplevel):
    def __init__(self, parent, cfg: dict, on_save):
        super().__init__(parent)
        self.cfg = cfg
        self.on_save = on_save
        self.title("Settings")
        self.geometry("460x340")
        self.grab_set()  # modal

        ctk.CTkLabel(self, text="Notes root folder").pack(anchor="w", padx=12, pady=(12, 0))
        row = ctk.CTkFrame(self, fg_color="transparent")
        row.pack(fill="x", padx=12)
        self.root_entry = ctk.CTkEntry(row)
        self.root_entry.insert(0, cfg["root_dir"])
        self.root_entry.pack(side="left", fill="x", expand=True)
        ctk.CTkButton(row, text="Browse", width=70, command=self._browse).pack(
            side="right", padx=(6, 0)
        )

        ctk.CTkLabel(self, text="Whisper model").pack(anchor="w", padx=12, pady=(10, 0))
        self.whisper_menu = ctk.CTkOptionMenu(self, values=["medium", "large-v3"])
        self.whisper_menu.set(cfg["whisper_model"])
        self.whisper_menu.pack(fill="x", padx=12)

        ctk.CTkLabel(self, text="Ollama model").pack(anchor="w", padx=12, pady=(10, 0))
        self.ollama_entry = ctk.CTkEntry(self)
        self.ollama_entry.insert(0, cfg["ollama_model"])
        self.ollama_entry.pack(fill="x", padx=12)

        self.keep_audio_var = ctk.BooleanVar(value=cfg["keep_audio"])
        ctk.CTkCheckBox(
            self, text="Keep audio after transcription", variable=self.keep_audio_var
        ).pack(anchor="w", padx=12, pady=(12, 0))

        ctk.CTkLabel(self, text="Default audio source").pack(anchor="w", padx=12, pady=(10, 0))
        self.source_menu = ctk.CTkOptionMenu(self, values=["mic", "system"])
        self.source_menu.set(cfg["default_source"])
        self.source_menu.pack(fill="x", padx=12)

        ctk.CTkButton(self, text="Save", command=self._save).pack(pady=14)

    def _browse(self):
        chosen = filedialog.askdirectory(initialdir=self.root_entry.get())
        if chosen:
            self.root_entry.delete(0, "end")
            self.root_entry.insert(0, chosen)

    def _save(self):
        self.cfg["root_dir"] = self.root_entry.get().strip()
        self.cfg["whisper_model"] = self.whisper_menu.get()
        self.cfg["ollama_model"] = self.ollama_entry.get().strip()
        self.cfg["keep_audio"] = self.keep_audio_var.get()
        self.cfg["default_source"] = self.source_menu.get()
        save_config(self.cfg)
        self.on_save()
        self.destroy()
```

- [ ] **Step 2: Enable the Settings button in `app/ui/app_window.py`**

Add the import at the top of the file:

```python
from app.ui.settings_dialog import SettingsDialog
```

Replace the disabled settings button in `_build_controls`:

```python
        self.settings_btn = ctk.CTkButton(
            left, text="Settings", fg_color="gray30", state="disabled"
        )
```

becomes:

```python
        self.settings_btn = ctk.CTkButton(
            left, text="Settings", fg_color="gray30", command=self.open_settings
        )
```

(keep the existing `.pack(side="bottom", fill="x", padx=10, pady=10)` line) and add the method to `AppWindow`:

```python
    def open_settings(self):
        SettingsDialog(self, self.cfg, on_save=self._on_settings_saved)

    def _on_settings_saved(self):
        # New root dir / model names take effect via cfg, which every closure reads live.
        self.backend.model = self.cfg["ollama_model"]
        self._refresh_topics_from_disk()
        self._set_status("Settings saved.")

    def _refresh_topics_from_disk(self):
        # Path and list_topics are already imported at the top of app_window.py
        topics = list_topics(Path(self.cfg["root_dir"]))
        self.topic_menu.configure(values=(sorted(topics) + [NEW_TOPIC]) if topics else [NEW_TOPIC])
        if topics:
            self.topic_menu.set(topics[0])
```

Note: `main.py` builds `transcribe_fn`/`keep_audio_fn` as lambdas over `cfg`, so whisper-model and keep-audio changes apply to the next queued job without restart. `backend.model` is reassigned above for the same reason.

- [ ] **Step 3: Manual verification**

```powershell
.venv\Scripts\python -m app.main
```

- Click Settings: dialog opens modal with current values.
- Toggle "Keep audio", save; `config.json` in repo root shows `"keep_audio": true`.
- Record a short session; this time the WAV stays on disk.
- Reopen Settings, set keep audio back off, save.

- [ ] **Step 4: Run full test suite**

Run: `.venv\Scripts\python -m pytest -v`
Expected: all tests pass (no regressions).

- [ ] **Step 5: Commit**

```bash
git add app/ui/settings_dialog.py app/ui/app_window.py
git commit -m "feat: settings dialog wired to live config"
```

---

### Task 11: End-to-end verification and README

**Files:**
- Create: `README.md`

**Interfaces:**
- Consumes: the finished app.
- Produces: verified v1 + run instructions.

- [ ] **Step 1: Full end-to-end pass (spec §9 manual checklist)**

With Ollama running, `.venv\Scripts\python -m app.main`:

1. **Mic session:** new topic `TestLecture`, source Microphone, record ~60s of real speech (read a paragraph aloud), stop. Verify: transcript accurate, notes are structured Markdown (headings, bullets, "Important terms", "Mentions"), WAV deleted.
2. **System-audio session:** play a talky YouTube video, source System audio, record ~60s. Verify transcript matches the video's speech.
3. **Back-to-back:** start recording session B immediately after stopping session A — recording must start instantly while A is still transcribing; both reach Done.
4. **Same topic, same day, twice:** verify two file pairs exist with different `HH-MM_` prefixes, nothing overwritten.
5. **Failure path:** quit Ollama, record a short session → `Failed` with readable error; restart Ollama, Retry → `Done` without re-transcribing (fast).
6. **Edit + save notes:** change a bullet, save, confirm on disk.
7. **Restart app:** all sessions above appear in the panel and open on click.

Fix anything that fails before proceeding (use superpowers:systematic-debugging).

- [ ] **Step 2: Write `README.md`**

```markdown
# Audio Note Taker

Personal Windows app: record lectures (mic or system audio), transcribe locally
with faster-whisper on the GPU, and generate editable study notes with a local
Ollama model. Everything stays on your machine.

## Requirements
- Windows 11, NVIDIA GPU (built for an RTX 4060 Laptop)
- Python 3.11+
- [Ollama](https://ollama.com) installed and running

## Setup
    python -m venv .venv
    .venv\Scripts\pip install -r requirements.txt

First run downloads the Whisper `medium` model (~1.5 GB) and the
`llama3.1:8b` Ollama model (~4.7 GB) automatically.

## Run
    .venv\Scripts\python -m app.main

## Use
1. Pick or create a topic, choose Microphone or System audio, hit Record.
2. Stop when done — transcription + note generation run in a background queue
   (a 2-hour lecture takes ~20–30 min; recording the next class immediately is fine).
3. Click a Done session to read the transcript and edit/save the notes.

Files land in `Documents/AudioNotes/` (change in Settings):
    Transcripts/<Topic>/<YYYY-MM-DD>/HH-MM_transcript.txt
    Notes/<Topic>/<YYYY-MM-DD>/HH-MM_notes.md

## Tests
    .venv\Scripts\python -m pytest
```

- [ ] **Step 3: Final full test run**

Run: `.venv\Scripts\python -m pytest -v`
Expected: all tests pass.

- [ ] **Step 4: Commit**

```bash
git add README.md
git commit -m "docs: README with setup and usage"
```
