"""Rate every summary of a test set with the LLM judge (Gemini), resumably.

Examples (from the project folder, with the venv active):
    python scripts/run_judge.py --set lectures     # the 10 lecture clips (20 summaries)
    python scripts/run_judge.py --set vtssum
    python scripts/run_judge.py --set qmsum
    python scripts/run_judge.py --set qmsum --limit 2   # quick test
    python scripts/run_judge.py --set vtssum_nochunk    # an ablation folder in outputs/benchmarks

Ratings go to outputs/judge/<set>/<llm>/<id>.json and can be stopped and
restarted at any time. The judge sees the transcript each summarizer actually
received (after cleaning) and one summary, never the model name. Summaries are
rated in a shuffled order (fixed seed), so neither model is always rated first.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from summarizer import config  # noqa: E402
from summarizer.clean import clean_text  # noqa: E402
from summarizer.datasets import load_lectures, load_qmsum, load_vtssum  # noqa: E402
from summarizer.judge import CRITERIA, JUDGE_MODEL, rate  # noqa: E402


def lecture_items() -> list[dict]:
    """Summaries of the lecture clips, from outputs/<clip>.<llm>.json."""
    items = []
    for llm in config.LLMS:
        for path in sorted(config.OUTPUT_DIR.glob(f"lecture*.{llm}.json")):
            d = json.loads(path.read_text(encoding="utf-8"))
            items.append({"id": path.name.split(".")[0], "llm": llm,
                          "transcript": d["transcript"], "summary": d["summary"]})
    return items


LOADERS = {"qmsum": load_qmsum, "vtssum": load_vtssum, "lectures": load_lectures}


def benchmark_items(folder: str) -> list[dict]:
    """Summaries in outputs/benchmarks/<folder>, with the transcript from the dataset itself.

    The folder is a dataset name, optionally with an ablation tag (vtssum_nochunk).
    """
    transcripts = {x["id"]: x["transcript"] for x in LOADERS[folder.split("_")[0]]()}
    items = []
    for path in sorted((config.OUTPUT_DIR / "benchmarks" / folder).glob("*/*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        items.append({"id": d["id"], "llm": d["llm"], "transcript": transcripts[d["id"]], "summary": d["summary"]})
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Rate summaries with the LLM judge.")
    parser.add_argument("--set", required=True,
                        help="lectures (the main clip summaries), or a folder in outputs/benchmarks "
                             "such as qmsum, vtssum or vtssum_nochunk")
    parser.add_argument("--limit", type=int, help="Only the first N summaries (for testing)")
    args = parser.parse_args()

    if args.set != "lectures" and not (config.OUTPUT_DIR / "benchmarks" / args.set).is_dir():
        sys.exit(f"No folder outputs/benchmarks/{args.set}")
    items = lecture_items() if args.set == "lectures" else benchmark_items(args.set)
    random.Random(config.SEED).shuffle(items)
    items = items[: args.limit]
    out_root = config.OUTPUT_DIR / "judge" / args.set
    todo = [x for x in items if not (out_root / x["llm"] / f"{x['id']}.json").exists()]
    print(f"{args.set}: {len(items)} summaries, {len(items) - len(todo)} already rated, "
          f"{len(todo)} to rate with {JUDGE_MODEL}", flush=True)

    tokens = {"prompt": 0, "output": 0, "thinking": 0}
    started = time.perf_counter()
    for n, x in enumerate(todo, start=1):
        # The judge sees the same cleaned text the summarizer was given
        result = rate(clean_text(x["transcript"]), x["summary"])
        result.update({"set": args.set, "id": x["id"], "llm": x["llm"], "summary": x["summary"]})
        path = out_root / x["llm"] / f"{x['id']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
        tmp.replace(path)

        for run in result["runs"]:
            tokens["prompt"] += run["prompt_tokens"]
            tokens["output"] += run["output_tokens"]
            tokens["thinking"] += run["thinking_tokens"]
        eta = (time.perf_counter() - started) / n * (len(todo) - n) / 60
        scores = " ".join(f"{c[:4]} {result['mean'][c]:.1f}" for c in CRITERIA)
        print(f"[{n}/{len(todo)}] {x['id'][:12]} {x['llm']}: {scores} | overall {result['overall']:.2f} "
              f"| ETA {eta:.0f} min", flush=True)

    print(f"DONE. Tokens this run: prompt {tokens['prompt']:,}, output {tokens['output']:,}, "
          f"thinking {tokens['thinking']:,}", flush=True)


if __name__ == "__main__":
    main()
