"""Score benchmark summaries with ROUGE and BERTScore, and compare the LLMs.

Example (from the project folder, with the venv active), after run_benchmark.py:
    python scripts/eval_summaries.py --dataset qmsum
    python scripts/eval_summaries.py --dataset vtssum --no-bertscore

Reads outputs/benchmarks/<dataset>/<llm>/*.json and writes
outputs/scores_<dataset>.csv (one row per summary). Prints the mean and
standard deviation of each metric per model, and a paired Wilcoxon signed-rank
test on the items that every model has summarized.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from summarizer import config  # noqa: E402
from summarizer.metrics import ROUGE_TYPES, bertscore, rouge  # noqa: E402

SPEED_COLUMNS = ["seconds_summarize", "seconds_per_1000_words", "summary_words"]


def unload_ollama_models() -> None:
    """Free the GPU for BERTScore by unloading every model Ollama holds."""
    import requests
    for model in config.LLMS.values():
        try:
            requests.post(f"{config.OLLAMA_URL}/api/generate", json={"model": model, "keep_alive": 0}, timeout=60)
        except requests.RequestException:
            pass  # Ollama not running: nothing to unload


def main() -> None:
    parser = argparse.ArgumentParser(description="Score benchmark summaries.")
    parser.add_argument("--dataset", required=True, help="Folder under outputs/benchmarks, e.g. qmsum")
    parser.add_argument("--no-bertscore", action="store_true", help="Skip BERTScore (faster, no GPU needed)")
    args = parser.parse_args()

    import pandas as pd
    from scipy.stats import wilcoxon

    folder = config.OUTPUT_DIR / "benchmarks" / args.dataset
    rows = []
    for path in sorted(folder.glob("*/*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        rows.append({
            "id": d["id"], "llm": d["llm"], "summary": d["summary"], "reference": d["reference"],
            "input_words": d["input_words"], "num_chunks": d["num_chunks"],
            "summary_words": len(d["summary"].split()), "reference_words": len(d["reference"].split()),
            "seconds_summarize": d["seconds_summarize"], "seconds_per_1000_words": d["seconds_per_1000_words"],
            **rouge(d["reference"], d["summary"]),
        })
    if not rows:
        sys.exit(f"No results in {folder}")
    df = pd.DataFrame(rows)

    metrics = list(ROUGE_TYPES)
    if not args.no_bertscore:
        unload_ollama_models()
        df["bertscore"] = bertscore(df["reference"].tolist(), df["summary"].tolist())
        metrics.append("bertscore")

    out = config.OUTPUT_DIR / f"scores_{args.dataset}.csv"
    df.drop(columns=["summary", "reference"]).to_csv(out, index=False)

    columns = metrics + SPEED_COLUMNS
    print(f"{args.dataset}: {len(df)} summaries\n")
    print(df.groupby("llm")[columns].agg(["mean", "std"]).round(3).T.to_string())

    # Paired test on items every model has done
    llms = sorted(df["llm"].unique())
    if len(llms) == 2:
        wide = df.pivot(index="id", columns="llm", values=columns).dropna()
        print(f"\nPaired Wilcoxon signed-rank test, {llms[0]} vs {llms[1]} ({len(wide)} paired items):")
        for m in columns:
            a, b = wide[m][llms[0]], wide[m][llms[1]]
            if (a - b).abs().sum() == 0:
                print(f"  {m:24s} identical scores")
                continue
            p = wilcoxon(a, b).pvalue
            better = llms[0] if a.median() > b.median() else llms[1]
            print(f"  {m:24s} median diff {(a - b).median():+.4f}  p = {p:.4f}"
                  f"{'  (higher: ' + better + ')' if p < 0.05 else ''}")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
