"""Evaluation metrics."""

import re

from .reference import normalize_word


def normalize_for_wer(text: str) -> str:
    """Lowercase, drop punctuation, one space between words.

    The same function is applied to the reference and the Whisper output, so
    differences in casing or punctuation never count as errors. Underscores and
    hyphens separate words ("is_even" = "is even", "right-hand" = "right hand"):
    the official transcripts write code names with underscores, Whisper does not.
    """
    text = re.sub(r"[_\-]+", " ", text)
    return " ".join(w for w in map(normalize_word, text.split()) if w)


def normalize_whisper_style(text: str) -> str:
    """The English text normalizer from the Whisper paper (Radford et al., 2023).

    On top of lowercasing and removing punctuation, it removes filler sounds
    ("um", "uh"), writes numbers as digits and uses American spellings, so
    formatting differences between transcripts do not count as errors. We add
    one rule it lacks: "ok" and "okay" are the same word.
    """
    text = _whisper_normalizer()(text)
    return re.sub(r"\bok\b", "okay", text)


_NORMALIZER = None


def _whisper_normalizer():
    global _NORMALIZER
    if _NORMALIZER is None:
        from whisper_normalizer.english import EnglishTextNormalizer
        _NORMALIZER = EnglishTextNormalizer()
    return _NORMALIZER


NORMALIZERS = {"basic": normalize_for_wer, "whisper": normalize_whisper_style}


def wer(reference: str, hypothesis: str, normalizer: str = "basic") -> dict:
    """Word Error Rate, WER = (S + D + I) / N, with its parts.

    S, D, I = substitutions, deletions, insertions; N = words in the reference.
    normalizer: "basic" (lowercase, no punctuation; the main result) or
    "whisper" (also standardizes numbers, spellings and filler sounds).
    """
    import jiwer

    norm = NORMALIZERS[normalizer]
    ref, hyp = norm(reference), norm(hypothesis)
    if not ref:
        raise ValueError("The reference is empty")
    out = jiwer.process_words(ref, hyp)
    n = out.hits + out.substitutions + out.deletions
    return {
        "wer": round(out.wer, 4),
        "substitutions": out.substitutions,
        "deletions": out.deletions,
        "insertions": out.insertions,
        "reference_words": n,
        "hypothesis_words": len(hyp.split()),
    }
