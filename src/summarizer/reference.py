"""Reference transcripts for the lecture-video test set.

MIT OpenCourseWare publishes each lecture's human-made transcript as a PDF
without timestamps. To get the reference for a short clip, we transcribe the
clip with Whisper and find where its first and last words fall in the official
transcript. Whisper is only used to locate the two boundaries: every word of the
reference between them comes from the official transcript.
"""

import re
from difflib import SequenceMatcher
from pathlib import Path

# "[SQUEAKING]", "[LAUGHTER]", ... : sound descriptions, not speech
_SOUND_TAG_RE = re.compile(r"\[[^\]]*\]")
# Speaker labels at the start of a turn: "ANA BELL:", "AUDIENCE:", "PROFESSOR:"
_SPEAKER_RE = re.compile(r"\b[A-Z][A-Z.'\-]*(?: [A-Z][A-Z.'\-]*)*:(?=\s)")


def read_ocw_pdf(pdf_path: str | Path) -> str:
    """Return the spoken text of an MIT OCW transcript PDF as one string."""
    from pypdf import PdfReader  # only needed when building references

    pages = [page.extract_text() or "" for page in PdfReader(str(pdf_path)).pages]
    lines = "\n".join(pages).splitlines()
    # The first line is a header such as "MITOCW | 6.100L Lecture 3 Multi.mp4"
    if lines and lines[0].startswith("MITOCW"):
        lines = lines[1:]
    return strip_non_speech(" ".join(lines))


def strip_non_speech(text: str) -> str:
    """Remove sound tags and speaker labels, then collapse whitespace."""
    text = _SOUND_TAG_RE.sub(" ", text)
    text = _SPEAKER_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_word(word: str) -> str:
    """Lowercase and drop punctuation (the same normalization WER will use)."""
    return re.sub(r"[^\w']", "", word.lower()).strip("'")


def _normalized(words: list[str]) -> tuple[list[str], list[int]]:
    """Normalized words plus, for each one, its index in the original list."""
    norm, index = [], []
    for i, w in enumerate(words):
        n = normalize_word(w)
        if n:
            norm.append(n)
            index.append(i)
    return norm, index


def _best_window(probe: list[str], ref: list[str]) -> tuple[int, float, SequenceMatcher]:
    """Position in ref where a window the size of probe matches it best."""
    k = len(probe)
    best = (0, -1.0, None)
    for i in range(max(1, len(ref) - k + 1)):
        sm = SequenceMatcher(None, probe, ref[i:i + k], autojunk=False)
        # quick_ratio is an upper bound on ratio and much cheaper
        if sm.quick_ratio() <= best[1]:
            continue
        r = sm.ratio()
        if r > best[1]:
            best = (i, r, sm)
    return best


def find_clip_span(clip_text: str, reference_text: str, probe_words: int = 20) -> dict:
    """Locate the clip inside the full reference transcript.

    Returns the matching reference text and how well each boundary matched
    (1.0 = the probe words matched exactly). A score below ~0.6 means the
    match is doubtful and should be checked by hand.
    """
    clip, _ = _normalized(clip_text.split())
    ref_words = reference_text.split()
    ref, ref_index = _normalized(ref_words)
    if len(clip) < probe_words:
        raise ValueError(f"Clip transcript too short to align ({len(clip)} words)")

    # Start: where do the clip's first words appear?
    head = clip[:probe_words]
    i, start_score, sm = _best_window(head, ref)
    first = sm.get_matching_blocks()[0]           # first block of matching words
    start = max(0, i + first.b - first.a)         # shift back over unmatched leading words

    # End: where do the clip's last words appear?
    tail = clip[-probe_words:]
    j, end_score, sm = _best_window(tail, ref)
    last = [b for b in sm.get_matching_blocks() if b.size][-1]
    end = min(len(ref), j + last.b + last.size + (len(tail) - last.a - last.size))

    if end <= start:
        raise ValueError("Could not align the clip: the end was found before the start")

    text = " ".join(ref_words[ref_index[start]:ref_index[end - 1] + 1])
    return {
        "text": text,
        "start_word": start,
        "end_word": end,
        "start_score": round(start_score, 3),
        "end_score": round(end_score, 3),
        "reference_words": end - start,
        "clip_words": len(clip),
    }
