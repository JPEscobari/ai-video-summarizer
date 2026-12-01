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


ROUGE_TYPES = ("rouge1", "rouge2", "rougeL")


def rouge(reference: str, summary: str) -> dict:
    """ROUGE-1, ROUGE-2 and ROUGE-L F1 (Lin, 2004), with Porter stemming.

    F1 rather than recall: the references range from ~110 words (QMSum) to
    ~380 words (VT-SSum), and recall alone would reward longer summaries.
    """
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(list(ROUGE_TYPES), use_stemmer=True)
    scores = scorer.score(reference, summary)
    return {name: round(scores[name].fmeasure, 4) for name in ROUGE_TYPES}


def bertscore(references: list[str], summaries: list[str], batch_size: int = 8) -> list[float]:
    """BERTScore F1 (Zhang et al., 2020) for each (reference, summary) pair.

    Uses the package default for English (roberta-large) with baseline
    rescaling, so scores spread over a readable range instead of all sitting
    near 0.85. The model reads at most 512 tokens per text, so longer texts
    are cut at that point (some VT-SSum references are longer).
    Runs on the GPU when available; do not run it while Ollama holds the GPU.
    """
    from bert_score import score

    _, _, f1 = score(summaries, references, lang="en", rescale_with_baseline=True,
                     batch_size=batch_size, verbose=False)
    return [round(float(x), 4) for x in f1]
