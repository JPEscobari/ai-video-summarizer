"""Unit tests for the map-reduce control flow, with a fake model (no Ollama needed)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from summarizer import config, summarize as S  # noqa: E402


def _section(prompt: str, start: str, end: str) -> str:
    return prompt.split(start, 1)[1].split(end, 1)[0].strip()


def test_reduce_ends_when_the_model_never_shortens(monkeypatch):
    """A model that copies its input back must not loop forever."""
    calls = []

    def echo(prompt, model):
        calls.append(prompt)
        if prompt.startswith("You are summarizing part"):
            return _section(prompt, "Transcript part:", "Summary:")
        return _section(prompt, "Part summaries:", "Final summary:")

    monkeypatch.setattr(S, "generate", echo)
    text = " ".join(f"Sentence number {i} is here." for i in range(800))   # 4,000 words
    result = S.summarize(text, "fake", chunk_size=1000)

    assert result["reduce_rounds"] == config.MAX_REDUCE_ROUNDS
    assert result["num_chunks"] == 4
    assert len(calls) < 100


def test_short_input_has_no_group_rounds(monkeypatch):
    monkeypatch.setattr(S, "generate", lambda prompt, model: "A short summary.")
    text = " ".join(f"Sentence number {i} is here." for i in range(300))   # 1,500 words
    result = S.summarize(text, "fake", chunk_size=1000)

    assert result["reduce_rounds"] == 0
    assert result["summary"] == "A short summary."
