# Audio Note Taker

Personal Windows app: record lectures (mic or system audio), transcribe locally
with faster-whisper on the GPU, and generate editable study notes with a local
Ollama model. Everything stays on your machine.

## Requirements
- Windows 11, NVIDIA GPU (built for an RTX 4060 Laptop)
- Python 3.11+
- [Ollama](https://ollama.com) installed and running
- Microphone access enabled for Python in Windows Settings (Settings → Privacy & security → Microphone)

## Setup
    python -m venv .venv
    .venv\Scripts\pip install -r requirements.txt

First run downloads the Whisper `medium` model (~1.5 GB) and the
`llama3.1:8b` Ollama model (~4.7 GB) automatically.

The first transcription after each app start takes a few extra minutes while the Whisper model loads (enabling Windows Developer Mode speeds this up by letting the HuggingFace cache use symlinks). Later transcriptions in the same session start instantly.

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
