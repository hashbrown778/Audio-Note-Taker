import re
import requests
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
        try:
            r.raise_for_status()
        except requests.HTTPError:
            raise RuntimeError(
                f"Ollama returned an error (HTTP {r.status_code}). "
                "The model may have run out of memory — try a smaller model or a shorter transcript."
            )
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
        try:
            r = requests.post(
                f"{self.host}/api/pull",
                json={"model": self.model, "stream": False},
                timeout=3600,
            )
        except requests.ConnectionError:
            raise RuntimeError(
                "Ollama isn't running — start the Ollama app and retry."
            )
        try:
            r.raise_for_status()
        except requests.HTTPError:
            raise RuntimeError(
                f"Ollama failed to download the model (HTTP {r.status_code})."
            )
        status_cb(f"Model {self.model} ready.")
