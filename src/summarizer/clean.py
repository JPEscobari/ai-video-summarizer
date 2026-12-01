"""Stage 3: clean the transcript and split it into chunks."""

import math
import re

# Spoken fillers that carry no meaning. Kept short on purpose: words like
# "like" or "so" are often meaningful, so we do not remove them.
FILLERS = ["um", "uh", "erm", "uhm", "hmm", "mm-hmm", "you know", "i mean"]

_FILLER_RE = re.compile(
    r"(?<![\w-])(" + "|".join(re.escape(f) for f in FILLERS) + r")(?![\w-])[,.]?",
    flags=re.IGNORECASE,
)
# QMSum and other meeting corpora mark sounds like {vocalsound} or {disfmarker}
_BRACE_TAG_RE = re.compile(r"\{[^}]*\}")


def clean_text(text: str) -> str:
    """Remove non-speech tags and fillers, then fix spacing."""
    text = _BRACE_TAG_RE.sub(" ", text)
    text = _FILLER_RE.sub(" ", text)
    text = re.sub(r"\s+([,.?!])", r"\1", text)   # no space before punctuation
    text = re.sub(r"([,.?!])\1+", r"\1", text)   # ",," -> ","
    text = re.sub(r"\s+", " ", text)             # collapse whitespace
    return text.strip()


def chunk_words(text: str, n: int) -> list[str]:
    """Split text into chunks of about n words, cutting at sentence ends.

    A sentence is never split in half unless it alone is longer than n words.
    """
    if n <= 0:
        raise ValueError("Chunk size must be positive")
    sentences = re.split(r"(?<=[.?!])\s+", text.strip())
    chunks, current, count = [], [], 0
    for sentence in sentences:
        words = sentence.split()
        if not words:
            continue
        # Very long "sentence" (common in raw transcripts): hard-split it
        while len(words) > n:
            if current:
                chunks.append(" ".join(current))
                current, count = [], 0
            chunks.append(" ".join(words[:n]))
            words = words[n:]
        if count + len(words) > n and current:
            chunks.append(" ".join(current))
            current, count = [], 0
        current.extend(words)
        count += len(words)
    if current:
        chunks.append(" ".join(current))
    return chunks


def split_even(text: str, max_words: int, min_parts: int = 1) -> list[str]:
    """Split text into equal-sized chunks of at most about max_words words.

    Uses the smallest number of parts k with every part <= max_words (and
    k >= min_parts), then cuts at the sentence ends closest to 1/k, 2/k, ...
    of the text. Unlike chunk_words, the last chunk is never a small leftover:
    a 1,100-word text with max_words=1000 becomes two ~550-word chunks, not
    1,000 + 100.
    """
    if max_words <= 0 or min_parts <= 0:
        raise ValueError("max_words and min_parts must be positive")
    total = len(text.split())
    if total == 0:
        return []
    k = min(total, max(min_parts, math.ceil(total / max_words)))
    target = total / k

    # Sentences are the cutting units; a sentence longer than one part
    # (common in unpunctuated transcripts) is hard-split into smaller pieces
    piece = max(1, int(target // 2))
    units = []
    for sentence in re.split(r"(?<=[.?!])\s+", text.strip()):
        words = sentence.split()
        units.extend(words[i:i + piece] for i in range(0, len(words), piece))

    # Word count at the end of each unit, then the cut closest to each j*target
    ends, count = [], 0
    for unit in units:
        count += len(unit)
        ends.append(count)
    cuts, prev = [], 0
    for j in range(1, k):
        # Leave at least one unit for each remaining part
        candidates = range(prev + 1, len(units) - (k - 1 - j))
        if not candidates:
            break
        cut = min(candidates, key=lambda c: abs(ends[c - 1] - j * target))
        cuts.append(cut)
        prev = cut
    bounds = [0, *cuts, len(units)]
    return [" ".join(w for unit in units[a:b] for w in unit) for a, b in zip(bounds, bounds[1:])]
