"""Summarize a benchmark test set with every LLM, saving each result as it is done.

Examples (from the project folder, with the venv active):
    python scripts/run_benchmark.py --dataset qmsum
    python scripts/run_benchmark.py --dataset vtssum
    python scripts/run_benchmark.py --dataset qmsum --limit 2          # quick test
    python scripts/run_benchmark.py --dataset qmsum --chunk-size 500 --tag chunk500   # ablation
    python scripts/run_benchmark.py --dataset vtssum --chunk-size 3000 --min-chunks 1 \
        --ids-file splits/nochunk_vtssum.txt --tag nochunk     # no-chunking ablation

Results go to outputs/benchmarks/<dataset>[_<tag>]/<llm>/<id>.json. The run can
be stopped and restarted at any time: items that already have a result are
skipped. Items are processed one at a time with every model, so an interrupted
run still has paired results (same items, both models).
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from summarizer import config  # noqa: E402
from summarizer.datasets import load_lectures, load_qmsum, load_vtssum  # noqa: E402
from summarizer.pipeline import summarize_text  # noqa: E402

LOADERS = {"qmsum": load_qmsum, "vtssum": load_vtssum, "lectures": load_lectures}


def save_json(path: Path, data: dict) -> None:
    """Write to a temporary file first, so a crash never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize a benchmark test set.")
    parser.add_argument("--dataset", required=True, choices=list(LOADERS))
    parser.add_argument("--llm", nargs="+", default=list(config.LLMS), choices=list(config.LLMS))
    parser.add_argument("--chunk-size", type=int, default=config.CHUNK_WORDS)
    parser.add_argument("--min-chunks", type=int, default=config.MIN_CHUNKS)
    parser.add_argument("--tag", help="Suffix for the output folder (for ablations)")
    parser.add_argument("--limit", type=int, help="Only the first N items (for testing)")
    parser.add_argument("--ids-file", type=Path, help="Only the item ids listed in this file, one per line")
    args = parser.parse_args()

    items = LOADERS[args.dataset]()
    if args.ids_file:
        wanted = set(args.ids_file.read_text(encoding="utf-8").split())
        items = [x for x in items if x["id"] in wanted]
        if len(items) != len(wanted):
            sys.exit(f"{args.ids_file}: {len(wanted) - len(items)} ids not found in {args.dataset}")
    items = items[: args.limit]
    out_root = config.OUTPUT_DIR / "benchmarks" / (args.dataset + (f"_{args.tag}" if args.tag else ""))
    jobs = [(item, llm) for item in items for llm in args.llm]
    todo = [(item, llm) for item, llm in jobs if not (out_root / llm / f"{item['id']}.json").exists()]
    print(f"{args.dataset}: {len(items)} items x {len(args.llm)} models = {len(jobs)} summaries, "
          f"{len(jobs) - len(todo)} already done, {len(todo)} to run -> {out_root}", flush=True)

    started = time.perf_counter()
    for n, (item, llm) in enumerate(todo, start=1):
        result = summarize_text(item["transcript"], llm, args.chunk_size, args.min_chunks)
        result.update({
            "dataset": args.dataset,
            "id": item["id"],
            "reference": item["reference"],
            "seconds_per_1000_words": round(1000 * result["seconds_summarize"] / result["input_words"], 2),
        })
        save_json(out_root / llm / f"{item['id']}.json", result)

        elapsed = time.perf_counter() - started
        eta_min = elapsed / n * (len(todo) - n) / 60
        print(f"[{n}/{len(todo)}] {item['id']} {llm}: {result['input_words']} words, "
              f"{result['num_chunks']} chunks, {result['seconds_summarize']} s | ETA {eta_min:.0f} min", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
