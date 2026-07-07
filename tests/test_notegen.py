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
