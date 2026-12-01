"""Word Error Rate of Whisper on every lecture clip that has a reference.

Example (from the project folder, with the venv active):
    python scripts/eval_wer.py

Reads data/references/<clip>.txt and the Whisper transcript the pipeline saved
as outputs/<clip>.transcript.<model>.json, then writes outputs/wer.csv with two WER values per clip:
    wer             lowercase, no punctuation (the main result)
    wer_normalized  also with the Whisper paper's English text normalizer
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from summarizer import config  # noqa: E402
from summarizer.metrics import wer  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Whisper WER on the lecture clips.")
    parser.add_argument("--transcripts", default=str(config.OUTPUT_DIR),
                        help="Folder with <clip>.transcript.<model>.json files")
    parser.add_argument("--whisper-model", default=config.WHISPER_MODEL)
    parser.add_argument("--out", default=str(config.OUTPUT_DIR / "wer.csv"))
    args = parser.parse_args()

    import pandas as pd

    rows = []
    for ref_path in sorted((config.DATA_DIR / "references").glob("*.txt")):
        clip = ref_path.stem
        hyp_path = Path(args.transcripts) / f"{clip}.transcript.{args.whisper_model}.json"
        if not hyp_path.exists():
            print(f"skip {clip}: no transcript at {hyp_path}")
            continue
        hypothesis = json.loads(hyp_path.read_text(encoding="utf-8"))["transcript"]
        reference = ref_path.read_text(encoding="utf-8")
        basic = wer(reference, hypothesis, "basic")
        normalized = wer(reference, hypothesis, "whisper")
        rows.append({"clip": clip, **basic, "wer_normalized": normalized["wer"]})

    if not rows:
        sys.exit("No clips with both a reference and a transcript.")

    df = pd.DataFrame(rows)
    # Sort lecture2 before lecture10
    df = df.sort_values("clip", key=lambda s: s.str.extract(r"(\d+)$")[0].astype(float)).reset_index(drop=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    print(df.to_string(index=False))
    # Pooled WER weights every word equally; the mean weights every clip equally
    totals = df[["substitutions", "deletions", "insertions"]].sum()
    pooled = totals.sum() / df["reference_words"].sum()
    print(f"\nClips: {len(df)} | mean WER {df['wer'].mean():.2%} (sd {df['wer'].std():.2%}) | "
          f"pooled WER {pooled:.2%} | S/D/I = {totals['substitutions']}/{totals['deletions']}/{totals['insertions']}")
    print(f"With the Whisper text normalizer: mean WER {df['wer_normalized'].mean():.2%} "
          f"(sd {df['wer_normalized'].std():.2%})")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
