"""Check prompt wording on a development set kept apart from the test clips.

The development texts are official MIT OCW transcript passages from later in
the lectures (words 4,000-5,000), so they never overlap the test clips, which
end around word 1,700. Prompt wording is tuned here, never on the test set.

Example (from the project folder, with the venv active):
    python scripts/check_prompts.py
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from summarizer import config  # noqa: E402
from summarizer.pipeline import summarize_text  # noqa: E402
from summarizer.reference import read_ocw_pdf  # noqa: E402

DEV_LECTURES = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
DEV_WORDS = (4000, 5000)

_PREFACE_RE = re.compile(r"^(here|sure|certainly|below|okay|ok)\b", re.IGNORECASE)


def map_ok(text: str) -> bool:
    """A chunk summary must start directly with a bullet point."""
    return text.lstrip().startswith(("-", "*", "•"))


def reduce_ok(text: str) -> bool:
    """A final summary must start with content, not a preface line."""
    first = text.strip().splitlines()[0].strip() if text.strip() else ""
    return bool(first) and not _PREFACE_RE.match(first) and not first.endswith(":")


def main() -> None:
    texts = {}
    for i in DEV_LECTURES:
        words = read_ocw_pdf(config.DATA_DIR / "raw" / f"Lecture{i}.pdf").split()
        texts[f"dev{i}"] = " ".join(words[DEV_WORDS[0]:DEV_WORDS[1]])

    total_bad = 0
    for llm in config.LLMS:
        for name, text in texts.items():
            r = summarize_text(text, llm)
            bad_map = [i for i, p in enumerate(r["chunk_summaries"], 1) if not map_ok(p)]
            bad_reduce = not reduce_ok(r["summary"])
            total_bad += len(bad_map) + bad_reduce
            print(f"{llm:11s} {name}: chunks OK {len(r['chunk_summaries']) - len(bad_map)}/"
                  f"{len(r['chunk_summaries'])} | final OK {not bad_reduce} | "
                  f"final {len(r['summary'].split())} words")
            for p in [r["chunk_summaries"][i - 1] for i in bad_map] + ([r["summary"]] if bad_reduce else []):
                print("    starts:", repr(p.strip().splitlines()[0][:100]))
    print(f"\nPreface problems: {total_bad}")


if __name__ == "__main__":
    main()
