"""Compare an ablation with the main run, per model, on the items both have.

Examples (from the project folder, with the venv active):
    python scripts/compare_conditions.py --base qmsum --other qmsum_chunk500 qmsum_chunk1500
    python scripts/compare_conditions.py --base vtssum --other vtssum_nochunk
    python scripts/compare_conditions.py --base lectures --other lectures_nochunk

Each name is a results set: its ROUGE/BERTScore come from outputs/scores_<name>.csv
(eval_summaries.py) and its judge scores from outputs/judge/<name>/ (run_judge.py),
whichever exist. For each model, prints the mean of each metric in both
conditions and a paired Wilcoxon signed-rank test on the shared items, and
saves the table to outputs/compare_<base>.csv.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from summarizer import config  # noqa: E402
from summarizer.judge import CRITERIA  # noqa: E402

SCORE_COLUMNS = ["rouge1", "rouge2", "rougeL", "bertscore", "seconds_per_1000_words", "summary_words"]


def load_scores(name: str):
    """One row per (id, llm) with every metric available for this results set."""
    import pandas as pd

    frames = []
    csv = config.OUTPUT_DIR / f"scores_{name}.csv"
    if csv.exists():
        df = pd.read_csv(csv)
        frames.append(df[["id", "llm"] + [c for c in SCORE_COLUMNS if c in df]].set_index(["id", "llm"]))
    judge_dir = config.OUTPUT_DIR / "judge" / name
    rows = []
    for path in judge_dir.glob("*/*.json"):
        d = json.loads(path.read_text(encoding="utf-8"))
        rows.append({"id": d["id"], "llm": d["llm"],
                     **{f"judge_{c}": d["mean"][c] for c in CRITERIA}, "judge_overall": d["overall"]})
    if rows:
        frames.append(pd.DataFrame(rows).set_index(["id", "llm"]))
    if not frames:
        sys.exit(f"No scores for {name}: run eval_summaries.py or run_judge.py first")
    return pd.concat(frames, axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare ablation results with the main run.")
    parser.add_argument("--base", required=True, help="Main results set, e.g. qmsum")
    parser.add_argument("--other", required=True, nargs="+", help="Ablation results sets")
    args = parser.parse_args()

    import pandas as pd
    from scipy.stats import wilcoxon

    base = load_scores(args.base)
    table = []
    for other_name in args.other:
        other = load_scores(other_name)
        metrics = [m for m in base.columns if m in other.columns]
        for llm in sorted(base.index.get_level_values("llm").unique()):
            a = base.xs(llm, level="llm")
            b = other.xs(llm, level="llm")
            ids = a.index.intersection(b.index)
            print(f"\n{args.base} vs {other_name}, {llm} ({len(ids)} paired items)")
            for m in metrics:
                x, y = a.loc[ids, m].astype(float), b.loc[ids, m].astype(float)
                ok = x.notna() & y.notna()
                x, y = x[ok], y[ok]
                p = wilcoxon(x, y).pvalue if (x - y).abs().sum() > 0 else 1.0
                print(f"  {m:24s} {x.mean():8.3f} -> {y.mean():8.3f}  p = {p:.4f}{'  *' if p < 0.05 else ''}")
                table.append({"base": args.base, "other": other_name, "llm": llm, "metric": m, "n": len(x),
                              "base_mean": x.mean(), "other_mean": y.mean(), "p": p})
    out = config.OUTPUT_DIR / f"compare_{args.base}.csv"
    pd.DataFrame(table).to_csv(out, index=False)
    print(f"\n* p < 0.05 (paired Wilcoxon signed-rank). Saved {out}")


if __name__ == "__main__":
    main()
