# Local Audio Notes — Design Spec

**Date:** 2026-07-06
**Status:** Approved pending user review
**Supersedes/extends:** `docs/local-audio-notes-vision.md`, `docs/local-audio-notes-build-plan.md`

## 1. What this is

A personal Windows desktop app for recording lectures/meetings/study sessions, transcribing them locally, and generating editable study notes — all stored on the user's own machine. Single user, no packaging/distribution, no cloud dependency.

**Primary scenario it must handle well:** three 2-hour classes back to back. Recording is instant and never blocked; transcription and note generation run in a background queue that keeps pace (each 2-hour session processes in ~20–30 min, faster than classes accumulate).

## 2. Stack

| Concern | Choice | Why |
|---|---|---|
| Language | Python 3.11+ (venv) | One language end-to-end; transcription libs are Python-native |
| UI | CustomTkinter | Modern-enough look, minimal setup, fine for a personal tool |
| Audio capture | `sounddevice` → WAV | Simple, reliable; WAV feeds Whisper directly, no encode step |
| System-audio capture | WASAPI loopback via `PyAudioWPatch` | Records "what's playing" for online lectures, works with headphones. (Originally spec'd as `soundcard`, swapped 2026-07-07: soundcard heap-corrupts on this machine; PyAudioWPatch rides the same PortAudio stack as the working mic path.) |
| Transcription | `faster-whisper`, CUDA FP16 on RTX 4060 | ~5–8× realtime with `medium` model |
| Note generation | Ollama (local), default `llama3.1:8b` | Fully local/free; Gemini deferred (user has no API key yet) |
| Config | `config.json` in app folder | Single flat settings file |

Hardware verified: NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM). Ollama v0.22.1 already installed, no models pulled yet (`llama3.1:8b`, ~4.7 GB, auto-pulled on first run with a progress message).

## 3. Architecture

One main-window desktop app with four internal modules. Long-running work (recording, transcription, note generation) runs on background threads; the UI thread never blocks.

```
ui (CustomTkinter)
 ├── recorder    — start/stop capture → WAV file (mic OR system-audio loopback)
 ├── queue worker (1 background thread, FIFO)
 │     ├── transcriber — WAV → transcript text (faster-whisper, CUDA)
 │     └── notegen     — transcript → notes.md draft (chunked map-reduce, Ollama backend)
 └── storage     — folder layout, topic scanning, atomic file writes, config.json
```

### Module contracts

- **`recorder`** — `start(source, out_path)` / `stop() -> wav_path`. `source` is `"mic"` or `"system"`. No pause. Requests Windows "keep awake" while recording; releases it on stop.
- **`transcriber`** — `transcribe(wav_path) -> transcript_text`. faster-whisper, English locked (no auto-detect), model size from config (`medium` default, `large-v3` optional).
- **`notegen`** — `generate(transcript_text) -> notes_markdown`. Backend-swappable interface (v1: Ollama only; Gemini or others can be added later without touching callers). Internals: split transcript into ~10–15 min chunks on a token budget → summarize each chunk → combine chunk summaries into one cohesive notes draft.
- **`storage`** — resolves/creates session folders, lists existing topics for the dropdown, atomic writes (write temp file, rename on success — a crash never leaves a partial transcript/notes file), reads/writes `config.json`.

### Threading model

- UI thread: all widgets, instant Record/Stop.
- Recorder thread: streams audio to disk while recording.
- One queue-worker thread: processes sessions strictly one at a time (protects the 8 GB GPU from concurrent transcription + LLM jobs). Status updates are posted back to the UI thread.

## 4. File layout

Root folder is user-configurable in Settings (default `Documents/AudioNotes`). Timestamped filenames mean multiple sessions per topic per day never collide.

```
<root>/
├── Transcripts/<Topic>/<YYYY-MM-DD>/
│   ├── HH-MM_audio.wav          (deleted after transcription unless "keep audio" is on)
│   └── HH-MM_transcript.txt
└── Notes/<Topic>/<YYYY-MM-DD>/
    └── HH-MM_notes.md
```

Topic names come from a dropdown of existing topic folders (scanned from `<root>/Transcripts/`) plus a "New topic…" free-text field — prevents near-duplicate folders from typos.

## 5. User flow

1. Pick topic (dropdown or new), pick audio source (Microphone / System audio), click **Record**.
2. Click **Stop** → session enters the processing queue as `Queued`; UI is immediately ready to record the next class.
3. Queue worker: `Transcribing` → writes `HH-MM_transcript.txt` → deletes WAV (unless keep-audio) → `Generating notes` → writes draft `HH-MM_notes.md` → `Done`.
4. **Sessions panel** lists every session (topic, date, time, live status: Recording / Queued / Transcribing / Generating notes / Done / Failed). Clicking a Done session opens its read-only transcript and an editable notes textbox; **Save** overwrites `notes.md`.
5. Notes can be reviewed/edited any time later — the panel also lists recent sessions found on disk, not just this run's.

### Notes format

Structured study notes in Markdown: key topics as headings, bullet-point explanations, an "Important terms" section, and a "Mentions" section for assignments/exams/deadlines the speaker called out. The prompt lives in one place in `notegen` so the style is easy to tweak.

## 6. Settings

`config.json` fields, all editable in a Settings dialog:

- Root notes folder path (default `Documents/AudioNotes`)
- Whisper model size: `medium` (default) | `large-v3`
- Ollama model name (default `llama3.1:8b`)
- Keep audio after transcription: off by default (auto-delete)
- Default audio source: mic (default) | system

## 7. Error handling

| Failure | Behavior |
|---|---|
| No mic / permission denied | Dialog before recording starts; nothing written to disk |
| Transcription fails (CUDA/driver) | WAV **not** deleted; session marked `Failed` with error in Sessions panel; manual retry |
| Ollama not running / model missing | Session `Failed` at notes step with clear message; transcript already saved; retry re-runs notes only |
| A queued job fails | Marked `Failed`; queue continues with later jobs (never blocks) |
| Crash mid-write | Impossible to corrupt files: temp-write + rename |
| Windows sleep during recording | Prevented: app holds a keep-awake request while recording |

## 8. Performance expectations (RTX 4060, medium model)

- 2-hour lecture: ~15–25 min transcription + ~2–4 min chunked note generation ≈ **20–30 min total**.
- Back-to-back classes: processing (~25 min) is much faster than recording (120 min), so the FIFO queue never falls behind; all notes ready ~30 min after the last class ends.
- Recording is CPU-only and independent of the GPU queue — starting a new recording during processing is always safe.

## 9. Testing

- **Unit tests:** `storage` (path/folder creation, topic scanning, timestamped naming, atomic write), `notegen` chunking logic (split boundaries, token budgets) with a fake backend.
- **Manual end-to-end:** record a short real clip through the full pipeline (both audio sources); once with Ollama stopped to verify the Failed path; a same-topic-same-day double recording to verify no collisions.
- **No automated UI tests** — manual click-through after each milestone.

## 10. Out of scope for v1

- Gemini/cloud note generation (interface is ready for it; add when user gets an API key)
- Always-on listening, live transcription, AI chat, dashboards, sharing
- Search and tagging (folder browsing via "Open Folder" button is enough for v1)
- Pause/resume within a recording
- Non-English audio

## 11. Assumptions (confirmed with user)

- Audio sources: both in-person (laptop mic) and online lectures (system-audio loopback)
- English-only; transcription locked to English
- Notes style: structured study notes (headings, bullets, terms, assignment mentions)
- Multiple same-day sessions per topic: handled via `HH-MM_` timestamped filenames
- Laptop stays awake during recording (app enforces via keep-awake request)
- Python 3.11+ available; verified at build time, venv either way
