"""Stage 4: map-reduce summarization with a local LLM served by Ollama.

Map:    summarize each chunk on its own.
Reduce: combine the chunk summaries into one final summary. If the combined
        summaries are still too long, reduce them again in groups.
"""

import requests

from . import config
from .clean import chunk_words, split_even

# Format rule, sent as the system message with every prompt, for both models.
# Without it, Llama 3 began every reply with a line such as "Here is a summary
# of the transcript:" (30 of 30 dev outputs); Mistral never did. Chosen on 10
# held-out dev passages (scripts/check_prompts.py), never on the test clips:
#   - the same rule inside the task prompt removed the line but made Llama drop
#     the second half of the content (it read the rule as "be brief");
#   - two other system-message wordings left the line in 6/9 and 8/9 outputs;
#   - this wording: 0/30 Llama outputs with the line, and part coverage within
#     0.02 of no system message for both models (passage-to-passage sd ~0.13).
SYSTEM_PROMPT = ("Your reply is inserted directly into a document, so it must contain only the summary "
                 "itself. Never start with a sentence that introduces the summary, and never end with a comment.")

MAP_PROMPT = """You are summarizing part {i} of {total} of a transcript.
Write a concise summary of the main points in this part, as 3 to 6 bullet points.
Use only information stated in the transcript. Do not add outside facts.

Transcript part:
{text}

Summary:"""

REDUCE_PROMPT = """Below are summaries of consecutive parts of one transcript.
Combine them into a single summary of the whole transcript in one or two short paragraphs.
Include the main ideas from every part, not only the first one.
Keep the most important ideas, remove repetition, and use only information in these summaries.

Part summaries:
{text}

Final summary:"""


def generate(prompt: str, model: str, num_ctx: int = config.NUM_CTX) -> str:
    """Send one prompt to Ollama and return the model's reply."""
    body = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": config.TEMPERATURE, "seed": config.SEED, "num_ctx": num_ctx,
                    "num_gpu": config.NUM_GPU_LAYERS},
    }
    if SYSTEM_PROMPT:
        body["system"] = SYSTEM_PROMPT
    response = requests.post(f"{config.OLLAMA_URL}/api/generate", json=body, timeout=600)
    response.raise_for_status()
    data = response.json()
    # "length" means the reply hit the context limit and was cut off mid-text
    if data.get("done_reason") == "length":
        raise RuntimeError(f"{model} ran out of context ({num_ctx} tokens); the reply was cut off. "
                           "Use a smaller chunk size.")
    return data["response"].strip()


WARMUP_PROMPT = "Reply with one word: ready"


def warm_up(model: str) -> None:
    """Reload the model from scratch, so every summary starts from the same state.

    Ollama (llama.cpp) keeps a cache of recent prompts and reuses the parts that
    match a new prompt. Reused values can differ from freshly computed ones in
    the last decimal places, and at temperature 0 that can change one word and
    then the rest of the summary: in testing, the same transcript gave different
    summaries depending on what the model had processed before. Unloading the
    model clears that cache (a warm-up prompt alone did not). The reload is done
    here, before timing starts, so loading time is not counted as summary speed.
    """
    response = requests.post(f"{config.OLLAMA_URL}/api/generate",
                             json={"model": model, "keep_alive": 0}, timeout=120)
    response.raise_for_status()
    generate(WARMUP_PROMPT, model)  # loads the model again


def unload_models() -> None:
    """Unload every summarizer model from Ollama, to free the GPU for Whisper.

    Ollama keeps a model loaded for 5 minutes after its last use. Whisper medium
    and an 8B model do not fit in 6 GB together, so this runs before each
    transcription. Does nothing if Ollama is not running.
    """
    for model in config.LLMS.values():
        try:
            requests.post(f"{config.OLLAMA_URL}/api/generate", json={"model": model, "keep_alive": 0}, timeout=60)
        except requests.RequestException:
            pass


def summarize(text: str, model: str, chunk_size: int = config.CHUNK_WORDS,
              min_chunks: int = config.MIN_CHUNKS) -> dict:
    """Summarize a transcript and return the final summary plus the steps.

    The transcript is split into equal chunks of at most chunk_size words, and
    into at least min_chunks chunks (min_chunks=1 lets a short text go through
    as a single chunk, used by the single-prompt ablation).
    """
    chunks = split_even(text, chunk_size, min_chunks)
    if not chunks:
        return {"summary": "", "chunk_summaries": [], "num_chunks": 0}

    # Map step
    partials = [
        generate(MAP_PROMPT.format(i=i, total=len(chunks), text=chunk), model)
        for i, chunk in enumerate(chunks, start=1)
    ]

    # A single chunk needs no reduce step, but we still run it so every
    # summary has the same final format (paragraphs, not bullets)
    level, rounds = partials, 0
    while True:
        joined = "\n\n".join(level)
        if len(joined.split()) <= chunk_size or len(level) == 1 or rounds == config.MAX_REDUCE_ROUNDS:
            final = generate(REDUCE_PROMPT.format(text=joined), model)
            break
        # Too long to reduce in one prompt: reduce in groups first. The round
        # limit guarantees an end when a model barely shortens its input.
        groups = chunk_words(joined, chunk_size)
        level = [generate(REDUCE_PROMPT.format(text=g), model) for g in groups]
        rounds += 1

    return {"summary": final, "chunk_summaries": partials, "num_chunks": len(chunks),
            "reduce_rounds": rounds}
