"""Stage 3: clean the transcript and split it into chunks."""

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
