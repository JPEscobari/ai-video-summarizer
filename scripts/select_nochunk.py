"""Pick the transcripts short enough for the no-chunking ablation, by token count.

Example (from the project folder, with the venv active and Ollama running):
    python scripts/select_nochunk.py

In the no-chunking ablation the whole transcript goes into one map prompt. It
must fit in the same context window as the main runs (config.NUM_CTX tokens),
with room left for the reply, or Ollama would silently cut the start of the
prompt. Word counts are only an estimate of tokens, and the two models'
tokenizers differ, so this asks each model for the exact prompt length.

Considers the lecture clips and the VT-SSum lectures of at most MAX_WORDS
words, and writes the ids that fit for both models to splits/nochunk_<set>.txt.
"""

import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from summarizer import config  # noqa: E402
from summarizer.clean import clean_text  # noqa: E402
from summarizer.datasets import load_lectures, load_vtssum  # noqa: E402
from summarizer.summarize import MAP_PROMPT, SYSTEM_PROMPT  # noqa: E402

MAX_WORDS = 3000        # candidates only; the token check decides
REPLY_ROOM = 700        # tokens kept free for the reply (map replies are ~150-450 tokens)
SPLITS = config.PROJECT_ROOT / "splits"


def prompt_tokens(text: str, model: str) -> int:
    """Exact prompt length (system + template + map prompt) for one model."""
    body = {
        "model": model, "system": SYSTEM_PROMPT, "stream": False,
        "prompt": MAP_PROMPT.format(i=1, total=1, text=text),
        # A large window so nothing is cut while measuring; keep_alive 0 unloads
        # the model after each call, so no cached prefix is left out of the count
        "options": {"num_ctx": 8192, "num_predict": 1, "num_gpu": config.NUM_GPU_LAYERS},
        "keep_alive": 0,
    }
    r = requests.post(f"{config.OLLAMA_URL}/api/generate", json=body, timeout=600)
    r.raise_for_status()
    return r.json()["prompt_eval_count"]


def main() -> None:
    limit = config.NUM_CTX - REPLY_ROOM
    for name, items in (("lectures", load_lectures()), ("vtssum", load_vtssum())):
        fits = []
        for x in items:
            text = clean_text(x["transcript"])
            words = len(text.split())
            if words > MAX_WORDS:
                continue
            tokens = {llm: prompt_tokens(text, model) for llm, model in config.LLMS.items()}
            ok = max(tokens.values()) <= limit
            print(f"{name} {x['id'][:12]:12s} {words:5d} words  "
                  + "  ".join(f"{k} {v}" for k, v in tokens.items()) + ("" if ok else "  -> too long"), flush=True)
            if ok:
                fits.append(x["id"])
        out = SPLITS / f"nochunk_{name}.txt"
        out.write_text("\n".join(fits) + "\n", encoding="utf-8")
        print(f"{name}: {len(fits)} transcripts fit in {limit} prompt tokens -> {out}\n", flush=True)


if __name__ == "__main__":
    main()
