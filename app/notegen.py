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
