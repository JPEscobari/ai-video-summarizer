"""Unit tests for the cleaning and chunking stage (no GPU needed)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from summarizer.clean import chunk_words, clean_text  # noqa: E402


def test_removes_brace_tags():
    assert clean_text("We agreed {vocalsound} on the design {disfmarker}.") == "We agreed on the design."


def test_removes_fillers_but_keeps_real_words():
    text = "Um, so the umbrella uh covers, you know, the whole yard."
    assert clean_text(text) == "so the umbrella covers, the whole yard."


def test_collapses_whitespace():
    assert clean_text("a   b \n\n c") == "a b c"


def test_empty_text():
    assert clean_text("  {vocalsound}  ") == ""


def test_chunks_respect_size_and_keep_all_words():
    text = " ".join(f"Sentence number {i} has six words." for i in range(50))
    chunks = chunk_words(text, 40)
    assert all(len(c.split()) <= 40 for c in chunks)
    assert " ".join(chunks).split() == text.split()


def test_long_sentence_is_hard_split():
    text = " ".join(["word"] * 25)  # one "sentence" with no punctuation
    chunks = chunk_words(text, 10)
    assert [len(c.split()) for c in chunks] == [10, 10, 5]


def test_bad_chunk_size():
    with pytest.raises(ValueError):
        chunk_words("hello.", 0)
