"""Build the blind rating sheet for validating the LLM judge against a human.

Example (from the project folder, with the venv active):
    python scripts/make_rating_sheet.py

Selects 12 summaries: 3 test sets x 2 transcripts x 2 models, so the rater
reads 6 transcripts and rates both models' summary of each. Transcripts are
chosen at random (fixed seed) among short ones, so the rating takes about
1-1.5 hours. The selection does not look at any judge score.

Writes to data/validation/ (git-ignored: it contains dataset text):
    rating_sheet.html   transcripts, summaries S01-S12 and the rubric, to read
    human_ratings.csv   one row per summary, to fill in (never overwritten)
    key.json            which set, item and model each S-number is (do not open)

Safe to rerun: summaries not generated yet (e.g. QMSum, still running) are
left out and added on a later run, with the same S-numbers.
"""

import csv
import html
import json
import math
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from summarizer import config  # noqa: E402
from summarizer.clean import clean_text, split_even  # noqa: E402
from summarizer.datasets import DATASETS_DIR, load_qmsum, load_vtssum  # noqa: E402

SEED = 2026
OUT_DIR = config.DATA_DIR / "validation"
# Word limits that keep the reading time reasonable
LIMITS = {"lectures": (0, 2000), "vtssum": (1500, 3000), "qmsum": (0, 4000)}
# Items whose summaries the rater already saw while the project was being built
# (lecture 3 was the running example; lecture 5's Mistral error was discussed).
# Rating them would not be blind, so they are excluded before the random draw.
SEEN_BY_RATER = {"lecture3", "lecture5"}

# Paragraph breaks for the lecture clips, chosen by reading them (Whisper's
# segments have no pauses to go by): each entry is the start of a sentence that
# opens a new paragraph, at a change of topic.
LECTURE_BREAKS = {
    "lecture10": ["So let's see maybe similar code", "Now what if we had these two lines",
                  "In terms of tuples, what that means", "Is everyone okay with this slide?",
                  "But now that we have a list object", "Append is basically the function name.",
                  "So L, in this case, I'm using it generically", "So this operation basically mutates",
                  "So let's look at an example.", "Now this function, append, is being used",
                  "So one really common mistake"],
    "lecture2": ["And the way we tell Python", "And these objects are things in Python.",
                 "So now what are some things we can do", "What if I do a plus operator",
                 "Now notice it didn't insert a space", "Is that OK so far?", "What about the star?",
                 "So here, again, it's an assignment operator.", "Let's do a quick exercise",
                 "What about the next one?", "So what is F plus G?", "What is int H?",
                 "So if I have F is equal to A"],
}
PARAGRAPH_WORDS = 150   # VT-SSum clips longer than this are split at sentence ends
MIN_PARAGRAPH_WORDS = 30   # shorter VT-SSum clips are joined to the next one

RUBRIC = """
<h2>How to rate</h2>
<p>For each transcript: read the transcript first, then rate each of its two summaries on its own.
Use only what the transcript says; ignore what you know about the topic from elsewhere.
Do not look at the judge's scores or the key until you have finished all 12.</p>
<table>
<tr><th>Criterion</th><th>5</th><th>4</th><th>3</th><th>2</th><th>1</th></tr>
<tr><td><b>coverage</b><br>main ideas of the whole transcript included</td><td>all main ideas</td>
<td>one main idea missing or barely mentioned</td><td>several missing</td><td>only a small part covered</td><td>almost none</td></tr>
<tr><td><b>factual_accuracy</b><br>every statement supported by the transcript</td><td>no unsupported or wrong statements</td>
<td>one minor inaccuracy</td><td>one clear error or several minor ones</td><td>several clear errors</td><td>mostly wrong or invented</td></tr>
<tr><td><b>coherence</b><br>organization and logical flow</td><td>well organized, every sentence connects</td>
<td>minor awkwardness</td><td>some disorganized or unclear passages</td><td>hard to follow</td><td>incoherent</td></tr>
<tr><td><b>conciseness</b><br>no repetition, filler or unimportant detail</td><td>none</td><td>a little</td>
<td>noticeable</td><td>a lot</td><td>mostly filler</td></tr>
</table>
<p>Do not reward or penalize length by itself. Enter your scores (whole numbers 1-5) in
<code>data/validation/human_ratings.csv</code>, one row per summary, and use the notes column for
anything you want to remember (for example, which statement was wrong).</p>
"""


def candidates() -> dict:
    """Transcripts within the word limits, per test set."""
    def words(text):
        return len(clean_text(text).split())

    lectures = []
    for i in range(1, 11):
        d = json.loads((config.OUTPUT_DIR / f"lecture{i}.llama3-8b.json").read_text(encoding="utf-8"))
        lectures.append({"id": f"lecture{i}", "transcript": d["transcript"]})
    pools = {"lectures": lectures, "vtssum": load_vtssum(), "qmsum": load_qmsum()}
    return {s: sorted((x for x in pool if LIMITS[s][0] <= words(x["transcript"]) <= LIMITS[s][1]
                       and x["id"] not in SEEN_BY_RATER),
                      key=lambda x: x["id"])
            for s, pool in pools.items()}


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.?!])\s+", text) if s]


def paragraphs(test_set: str, item: dict) -> list[tuple[str | None, str]]:
    """The transcript as (speaker, text) paragraphs, for reading.

    QMSum: one paragraph per speaker turn (consecutive lines by the same
    speaker are joined). VT-SSum: the dataset's own clips, which follow the
    slides, with long clips split and very short ones joined to the next.
    Lecture clips: the hand-chosen breaks in LECTURE_BREAKS. The text is
    cleaned exactly as for the summarizers; check_same_words() verifies it.
    """
    if test_set == "qmsum":
        turns = []
        for line in item["transcript"].splitlines():
            speaker, sep, said = line.partition(": ")
            if not sep:
                speaker, said = None, line
            # Punctuation left at the start by a removed filler ("Um . Okay" ->
            # ". Okay") is dropped; a turn of only punctuation becomes empty
            said = re.sub(r"^[.,?!\s]+", "", clean_text(said))
            # A turn that was only a sound ({vocalsound}) is empty after cleaning,
            # but its speaker label was still in the text the models saw: keep it
            if turns and turns[-1][0] == speaker and said and turns[-1][1]:
                turns[-1] = (speaker, f"{turns[-1][1]} {said}")
            else:
                turns.append((speaker, said))
        return turns

    if test_set == "vtssum":
        d = json.loads((DATASETS_DIR / "vt-ssum" / "test" / f"{item['id']}.json").read_text(encoding="utf-8"))
        clips = [clean_text(" ".join(s["sent"] for s in clip["summarization_data"]))
                 for clip in d["summarization"].values()]
        merged, carry = [], ""
        for clip in clips:
            carry = f"{carry} {clip}".strip()
            if len(carry.split()) >= MIN_PARAGRAPH_WORDS:
                merged.append(carry)
                carry = ""
        if carry:
            merged.append(carry)
        out = []
        for text in merged:
            n = max(1, round(len(text.split()) / PARAGRAPH_WORDS))
            out += [(None, part) for part in split_even(text, math.ceil(len(text.split()) / n))]
        return out

    text = clean_text(item["transcript"])
    out, current = [], []
    starts = LECTURE_BREAKS[item["id"]]
    for sentence in _sentences(text):
        if current and any(sentence.startswith(s) for s in starts):
            out.append((None, " ".join(current)))
            current = []
        current.append(sentence)
    out.append((None, " ".join(current)))
    if len(out) != len(starts) + 1:
        sys.exit(f"{item['id']}: found {len(out) - 1} of {len(starts)} paragraph breaks")
    return out


def check_same_words(item_id: str, paras: list, cleaned: str) -> None:
    """The paragraphs must hold exactly the text the summarizers and judge saw.

    Compares every character in order, ignoring only spaces, so a lost, added or
    moved word fails. Punctuation right after a speaker label is ignored (see paragraphs()).
    """
    def chars(t):
        return re.sub(r"\s+", "", t)

    shown = chars("".join((f"{sp}:" if sp else "") + text for sp, text in paras))
    if shown != re.sub(r":[.,?!]+", ":", chars(cleaned)):
        sys.exit(f"{item_id}: paragraph text differs from the cleaned transcript")


def paragraphs_html(paras: list) -> str:
    parts = []
    for speaker, text in paras:
        label = f"<b>{html.escape(speaker)}:</b> " if speaker else ""
        if text:
            parts.append(f"<p>{label}{html.escape(text)}</p>")
        else:   # the turn was only a sound or filler words, removed by cleaning
            parts.append(f'<p class="empty">{label}(only a sound or filler words)</p>')
    return "".join(parts)


def summary_path(test_set: str, item_id: str, llm: str) -> Path:
    if test_set == "lectures":
        return config.OUTPUT_DIR / f"{item_id}.{llm}.json"
    return config.OUTPUT_DIR / "benchmarks" / test_set / llm / f"{item_id}.json"


def main() -> None:
    rng = random.Random(SEED)
    pools = candidates()
    chosen = {s: rng.sample(pool, 2) for s, pool in pools.items()}

    # Fixed S-numbers: shuffle the 12 (set, item, model) slots once
    slots = [(s, x["id"], llm) for s in ("lectures", "vtssum", "qmsum") for x in chosen[s] for llm in config.LLMS]
    rng.shuffle(slots)
    key = {f"S{n:02d}": {"set": s, "id": i, "llm": llm} for n, (s, i, llm) in enumerate(slots, start=1)}

    # Group the summaries by transcript, in a shuffled transcript order
    transcripts = {(s, x["id"]): clean_text(x["transcript"]) for s in chosen for x in chosen[s]}
    paras = {(s, x["id"]): paragraphs(s, x) for s in chosen for x in chosen[s]}
    for (s, item_id), p in paras.items():
        check_same_words(item_id, p, transcripts[(s, item_id)])
    order = list(transcripts)
    rng.shuffle(order)
    sections, available, missing = [], [], []
    for t_num, (s, item_id) in enumerate(order, start=1):
        sids = [sid for sid, k in key.items() if (k["set"], k["id"]) == (s, item_id)]
        sids.sort()
        blocks = []
        for sid in sids:
            path = summary_path(s, item_id, key[sid]["llm"])
            if not path.exists():
                missing.append(sid)
                continue
            available.append(sid)
            summary = json.loads(path.read_text(encoding="utf-8"))["summary"]
            blocks.append(f'<div class="summary"><h3>{sid}</h3><p>{html.escape(summary).replace(chr(10), "<br>")}</p></div>')
        if not blocks:
            continue
        text = transcripts[(s, item_id)]
        sections.append(
            f'<section><h2>Transcript T{t_num} ({len(text.split()):,} words)</h2>'
            f'<details><summary>Show transcript</summary><div class="transcript">{paragraphs_html(paras[(s, item_id)])}</div></details>'
            + "".join(blocks) + "</section>")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "key.json").write_text(json.dumps(key, indent=2), encoding="utf-8")
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Judge validation: rating sheet</title>
<style>
body {{ font-family: system-ui, sans-serif; max-width: 52rem; margin: 2rem auto; padding: 0 1rem; line-height: 1.55; color: #222; }}
table {{ border-collapse: collapse; font-size: .9rem; }} td, th {{ border: 1px solid #bbb; padding: .35rem .5rem; vertical-align: top; }}
section {{ border-top: 3px solid #444; margin-top: 2.5rem; padding-top: .5rem; }}
.transcript {{ background: #f6f6f6; padding: .2rem 1rem; max-height: 36rem; overflow-y: auto; font-size: .92rem; }}
.transcript p {{ margin: .7rem 0; }} .transcript p.empty {{ color: #999; font-size: .8rem; margin: .2rem 0; }}
.summary {{ border-left: 4px solid #3a6ea5; padding: .2rem 1rem; margin: 1.2rem 0; background: #f8fbff; }}
details summary {{ cursor: pointer; font-weight: 600; margin: .5rem 0; }}
</style></head><body>
<h1>Judge validation: rating sheet</h1>
<p>{len(available)} of 12 summaries ready{f" (still waiting for {', '.join(missing)})" if missing else ""}.</p>
{RUBRIC}{''.join(sections)}</body></html>"""
    (OUT_DIR / "rating_sheet.html").write_text(page, encoding="utf-8")

    # The ratings file is only created or extended, never overwritten
    csv_path = OUT_DIR / "human_ratings.csv"
    columns = ["summary", "coverage", "factual_accuracy", "coherence", "conciseness", "notes"]
    existing = set()
    if csv_path.exists():
        # utf-8-sig and the sniffer accept a file saved by Excel (BOM, ";" separators)
        with csv_path.open(newline="", encoding="utf-8-sig") as f:
            dialect = csv.Sniffer().sniff(f.read(2048), delimiters=",;")
            f.seek(0)
            existing = {row["summary"] for row in csv.DictReader(f, dialect=dialect)}
    new_rows = [sid for sid in sorted(available) if sid not in existing]
    if new_rows or not csv_path.exists():   # otherwise leave the file alone (it may be open in Excel)
        with csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not existing:
                writer.writerow(columns)
            for sid in new_rows:
                writer.writerow([sid, "", "", "", "", ""])

    print(f"Sheet: {OUT_DIR / 'rating_sheet.html'}")
    print(f"{len(available)}/12 summaries ready; added {len(new_rows)} rows to {csv_path.name}")
    if missing:
        print(f"Waiting for: {', '.join(missing)} (rerun this script after the benchmark reaches them)")
    print("Transcripts per set:", {s: [x["id"][:10] for x in xs] for s, xs in chosen.items()})


if __name__ == "__main__":
    main()
