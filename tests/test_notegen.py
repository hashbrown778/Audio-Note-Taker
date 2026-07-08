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


def test_ensure_model_pull_connection_error_message(monkeypatch):
    def fake_get(url, timeout=None):
        return FakeResponse({"models": []})

    def fake_post(url, json=None, timeout=None):
        raise requests.ConnectionError()

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(requests, "post", fake_post)
    backend = OllamaBackend("llama3.1:8b")
    try:
        backend.ensure_model(status_cb=lambda m: None)
        assert False, "expected RuntimeError"
    except RuntimeError as e:
        assert "Ollama isn't running" in str(e)


class FakeErrorResponse:
    """Simulates a non-2xx HTTP response: raise_for_status() raises."""
    def __init__(self, status_code):
        self.status_code = status_code

    def raise_for_status(self):
        raise requests.HTTPError(f"{self.status_code} Server Error")

    def json(self):
        return {}


def test_ollama_complete_http_error_is_wrapped_friendly(monkeypatch):
    def fake_post(url, json=None, timeout=None):
        return FakeErrorResponse(500)

    monkeypatch.setattr(requests, "post", fake_post)
    backend = OllamaBackend("llama3.1:8b")
    try:
        backend.complete("x")
        assert False, "expected RuntimeError"
    except RuntimeError as e:
        msg = str(e)
        assert "Ollama" in msg
        assert "500" in msg
        assert "HTTPError" not in msg and "Traceback" not in msg


def test_ensure_model_pull_http_error_is_wrapped_friendly(monkeypatch):
    def fake_get(url, timeout=None):
        return FakeResponse({"models": []})

    def fake_post(url, json=None, timeout=None):
        return FakeErrorResponse(503)

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(requests, "post", fake_post)
    backend = OllamaBackend("llama3.1:8b")
    try:
        backend.ensure_model(status_cb=lambda m: None)
        assert False, "expected RuntimeError"
    except RuntimeError as e:
        msg = str(e)
        assert "Ollama" in msg
        assert "503" in msg
        assert "HTTPError" not in msg and "Traceback" not in msg
