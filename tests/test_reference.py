"""Unit tests for building clip reference transcripts (no GPU needed)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from summarizer.reference import find_clip_span, normalize_word, strip_non_speech

REFERENCE = (
    "Today we're going to be talking about the idea of iteration. And iteration is another "
    "way we're going to add control flow to our programs. But before we do that, let's do a "
    "little bit of a recap of what we've done so far. Last lecture we introduced branching, "
    "a different mechanism for control flow. Branching was a way for us to tell Python, hey, "
    "based on some condition being true or false, evaluate one set of code or another. "
    "We also learned about input and output and a new data type, the string."
)


def test_strip_non_speech():
    text = "[SQUEAKING] [RUSTLING] ANA BELL: So let's start. AUDIENCE: Why? ANA BELL: Good question."
    assert strip_non_speech(text) == "So let's start. Why? Good question."


def test_normalize_word():
    assert normalize_word("Python,") == "python"
    assert normalize_word("we're") == "we're"
    assert normalize_word("--") == ""


def test_find_clip_span_with_asr_errors():
    # A clip from the middle, with typical ASR differences (casing, punctuation, a wrong word)
    clip = ("but before we do that lets do a little bit of a recap of what we've done so far "
            "last lecture we introduced branching a different mechanism for control flow "
            "branching was a way for us to tell python hey based on some condition being true or falls")
    span = find_clip_span(clip, REFERENCE, probe_words=10)
    assert span["text"].startswith("But before we do that")
    assert span["text"].endswith("being true or false,")
    assert span["start_score"] > 0.8 and span["end_score"] > 0.8


def test_find_clip_span_too_short():
    with pytest.raises(ValueError):
        find_clip_span("just a few words", REFERENCE, probe_words=10)
