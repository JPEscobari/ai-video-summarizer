"""How well the LLM judge agrees with the human ratings (judge validation).

Example (from the project folder, with the venv active), after the rater has
filled in data/validation/human_ratings.csv (make_rating_sheet.py):
    python scripts/judge_agreement.py

For each criterion and for the overall score (mean of the four), prints the
Spearman rank correlation between the human and the judge over the 12 rated
summaries, the mean scores, the mean absolute difference and the mean bias
(judge minus human). The judge score is the mean of its two ratings. Also
pools the 48 (summary, criterion) pairs. Writes one row per summary, with the
rater's notes and the judge's unsupported claims side by side, to
outputs/judge_agreement.csv.
"""

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from summarizer import config  # noqa: E402
from summarizer.judge import CRITERIA  # noqa: E402

VALIDATION = config.DATA_DIR / "validation"


def read_ratings(path: Path) -> dict:
    """{S-number: row}. Accepts a file saved by Excel (BOM, ';' separators, CRLF)."""
    with path.open(newline="", encoding="utf-8-sig") as f:
        dialect = csv.Sniffer().sniff(f.read(4096), delimiters=",;")
        f.seek(0)
        rows = list(csv.DictReader(f, dialect=dialect))
    ratings = {}
    for row in rows:
        sid = row["summary"].strip()
        try:
            scores = {c: int(row[c]) for c in CRITERIA}
        except (TypeError, ValueError):
            sys.exit(f"{sid}: every criterion needs a whole number from 1 to 5")
        if not all(1 <= v <= 5 for v in scores.values()):
            sys.exit(f"{sid}: scores must be from 1 to 5")
        ratings[sid] = {**scores, "notes": (row.get("notes") or "").strip()}
    return ratings


def judge_result(entry: dict) -> dict:
    return json.loads((config.OUTPUT_DIR / "judge" / entry["set"] / entry["llm"] / f"{entry['id']}.json")
                      .read_text(encoding="utf-8"))


def main() -> None:
    from scipy.stats import spearmanr

    key = json.loads((VALIDATION / "key.json").read_text(encoding="utf-8"))
    human = read_ratings(VALIDATION / "human_ratings.csv")
    missing = sorted(set(key) - set(human))
    if missing:
        sys.exit(f"Not rated yet: {', '.join(missing)}")

    rows = []
    for sid in sorted(key):
        entry, judged = key[sid], judge_result(key[sid])
        h = human[sid]
        rows.append({
            "summary": sid, "set": entry["set"], "id": entry["id"], "llm": entry["llm"],
            **{f"human_{c}": h[c] for c in CRITERIA},
            "human_overall": sum(h[c] for c in CRITERIA) / len(CRITERIA),
            **{f"judge_{c}": judged["mean"][c] for c in CRITERIA},
            "judge_overall": judged["overall"],
            "human_notes": h["notes"],
            "judge_unsupported_claims": " | ".join(c for run in judged["runs"] for c in run["unsupported_claims"]),
        })

    print(f"Judge vs human, {len(rows)} summaries (judge = mean of its 2 ratings)\n")
    print(f"{'criterion':18s} {'Spearman':>9s} {'p':>7s} {'human':>6s} {'judge':>6s} {'MAD':>5s} {'bias':>6s}")
    for c in [*CRITERIA, "overall"]:
        h = [r[f"human_{c}"] for r in rows]
        j = [r[f"judge_{c}"] for r in rows]
        rho, p = spearmanr(h, j)
        mad = sum(abs(a - b) for a, b in zip(h, j)) / len(h)
        bias = sum(b - a for a, b in zip(h, j)) / len(h)
        print(f"{c:18s} {rho:9.3f} {p:7.3f} {sum(h) / len(h):6.2f} {sum(j) / len(j):6.2f} {mad:5.2f} {bias:+6.2f}")

    h = [r[f"human_{c}"] for r in rows for c in CRITERIA]
    j = [r[f"judge_{c}"] for r in rows for c in CRITERIA]
    rho, p = spearmanr(h, j)
    print(f"{'pooled (48 pairs)':18s} {rho:9.3f} {p:7.3f}")
    print("\nMAD = mean absolute difference; bias = judge minus human (positive: the judge is more lenient).")

    out = config.OUTPUT_DIR / "judge_agreement.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
