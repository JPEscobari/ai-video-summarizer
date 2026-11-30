"""Stage 4: map-reduce summarization with a local LLM served by Ollama.

Map:    summarize each chunk on its own.
Reduce: combine the chunk summaries into one final summary. If the combined
        summaries are still too long, reduce them again in groups.
"""

import requests

from . import config
from .clean import chunk_words

MAP_PROMPT = """You are summarizing part {i} of {total} of a transcript.
Write a concise summary of the main points in this part, as 3 to 6 bullet points.
Use only information stated in the transcript. Do not add outside facts.

Transcript part:
{text}

Summary:"""

REDUCE_PROMPT = """Below are summaries of consecutive parts of one transcript.
Combine them into a single summary of the whole transcript in one or two short paragraphs.
Keep the most important ideas, remove repetition, and use only information in these summaries.

Part summaries:
{text}

Final summary:"""


def generate(prompt: str, model: str, num_ctx: int = config.NUM_CTX) -> str:
    """Send one prompt to Ollama and return the model's reply."""
    response = requests.post(
        f"{config.OLLAMA_URL}/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": config.TEMPERATURE, "seed": config.SEED, "num_ctx": num_ctx,
                        "num_gpu": config.NUM_GPU_LAYERS},
        },
        timeout=600,
    )
    response.raise_for_status()
    return response.json()["response"].strip()


def summarize(text: str, model: str, chunk_size: int = config.CHUNK_WORDS) -> dict:
    """Summarize a transcript and return the final summary plus the steps."""
    chunks = chunk_words(text, chunk_size)
    if not chunks:
        return {"summary": "", "chunk_summaries": [], "num_chunks": 0}

    # Map step
    partials = [
        generate(MAP_PROMPT.format(i=i, total=len(chunks), text=chunk), model)
        for i, chunk in enumerate(chunks, start=1)
    ]

    # A single chunk needs no reduce step, but we still run it so every
    # summary has the same final format (paragraphs, not bullets)
    level = partials
    while True:
        joined = "\n\n".join(level)
        if len(joined.split()) <= chunk_size or len(level) == 1:
            final = generate(REDUCE_PROMPT.format(text=joined), model)
            break
        # Too long to reduce in one prompt: reduce in groups first
        groups = chunk_words(joined, chunk_size)
        level = [generate(REDUCE_PROMPT.format(text=g), model) for g in groups]

    return {"summary": final, "chunk_summaries": partials, "num_chunks": len(chunks)}
