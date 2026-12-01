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


# --- split_even -------------------------------------------------------------
from summarizer.clean import split_even  # noqa: E402


def _sentences(n_sentences, words_each=10):
    return " ".join(" ".join(["word"] * (words_each - 1) + [f"end{i}."]) for i in range(n_sentences))


def test_split_even_balances_instead_of_leaving_a_scrap():
    text = _sentences(110)                      # 1,100 words
    parts = split_even(text, max_words=1000)
    assert [len(p.split()) for p in parts] == [550, 550]


def test_split_even_min_parts_forces_two_chunks():
    text = _sentences(80)                       # 800 words: fits in one chunk
    assert len(split_even(text, 1000, min_parts=1)) == 1
    assert [len(p.split()) for p in split_even(text, 1000, min_parts=2)] == [400, 400]


def test_split_even_long_text_respects_max_words():
    text = _sentences(900)                      # 9,000 words
    parts = split_even(text, 1000, min_parts=2)
    assert len(parts) == 9
    assert all(len(p.split()) <= 1000 for p in parts)
    assert " ".join(parts) == text              # nothing lost or reordered


def test_split_even_cuts_only_at_sentence_ends():
    text = _sentences(30, words_each=7)
    for part in split_even(text, 100, min_parts=2):
        assert part.endswith(".")


def test_split_even_hard_splits_unpunctuated_text():
    text = " ".join(["word"] * 2500)            # no sentence ends at all
    parts = split_even(text, 1000, min_parts=2)
    assert len(parts) == 3 and all(len(p.split()) <= 1000 for p in parts)
    assert sum(len(p.split()) for p in parts) == 2500


def test_split_even_tiny_text():
    assert split_even("", 1000, 2) == []
    assert split_even("Only one.", 1000, 2) == ["Only", "one."]
