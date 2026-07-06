# Local audio notes app — vision and ideas

## Purpose
A personal Windows desktop app for recording spoken sessions, turning them into text, and keeping everything organized locally.

## Core use cases
- Meetings
- Lectures
- Study sessions
- Personal notes and reflections

## Main idea
The app should help the user capture speech, save a transcript, generate a summary or notes draft, and keep everything organized in a simple folder structure.

## Key design choices
- Local-first: everything stored on the user’s computer
- Manual recording: start and stop recording when needed
- Privacy-focused: no need for cloud storage by default
- Simple organization: keep transcripts and notes separate
- Manual note editing: the user can refine the generated notes themselves

## Folder structure
- Transcripts/
  - Topic or class name/
    - Date/
      - transcript.txt
- Notes/
  - Topic or class name/
    - Date/
      - notes.md

## Suggested workflow
1. Create or select a topic/class folder
2. Choose a date folder
3. Start recording
4. Stop recording
5. Transcribe the audio locally
6. Generate a short summary or notes draft
7. Let the user edit the notes manually
8. Save everything in the correct folder

## Optional features
- Auto-delete audio after transcription to save space
- Keep audio if the user wants a raw backup
- Search by topic, date, or title
- Simple tagging later

## What to leave out for now
- Always-on listening
- Live transcription all day
- Fancy AI chat features
- Complex dashboards or sharing
