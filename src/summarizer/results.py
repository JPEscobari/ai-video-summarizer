"""Load every saved result into tidy tables, for the Streamlit results page.

Nothing here runs a model: it only reads what the scripts wrote to outputs/
and data/validation/. Each loader returns a pandas DataFrame with one row per
summary (or per clip), and missing files give an empty table, so the page
still opens when part of the evaluation has not been run.
"""

import json
from pathlib import Path

import pandas as pd

from . import config
from .judge import CRITERIA

OUT = config.OUTPUT_DIR
LLM_NAMES = {"llama3-8b": "Llama 3 8B", "mistral-7b": "Mistral 7B"}
SET_NAMES = {"lectures": "MIT lecture clips", "vtssum": "VT-SSum lectures", "qmsum": "QMSum meetings"}
JUDGE_COLUMNS = [*CRITERIA, "overall"]
ROUGE_COLUMNS = ["rouge1", "rouge2", "rougeL", "bertscore"]


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def judge_scores(folder: str) -> pd.DataFrame:
    """Judge scores in outputs/judge/<folder>: id, llm, the four criteria and overall."""
    rows = []
    for path in sorted((OUT / "judge" / folder).glob("*/*.json")):
        d = _read_json(path)
        rows.append({"id": d["id"], "llm": d["llm"], **d["mean"], "overall": d["overall"],
                     "unsupported_claims": [c for run in d["runs"] for c in run["unsupported_claims"]],
                     "same_both_runs": d["runs"][0]["scores"] == d["runs"][-1]["scores"]})
    return pd.DataFrame(rows, columns=["id", "llm", *JUDGE_COLUMNS, "unsupported_claims", "same_both_runs"])


def reference_scores(name: str) -> pd.DataFrame:
    """ROUGE, BERTScore, speed and length from outputs/scores_<name>.csv."""
    path = OUT / f"scores_{name}.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["id", "llm"])


def lecture_runs() -> pd.DataFrame:
    """The main pipeline on the 10 lecture clips: timing of every stage, per clip and model."""
    rows = []
    for llm in config.LLMS:
        for path in OUT.glob(f"lecture*.{llm}.json"):
            d = _read_json(path)
            rows.append({
                "id": path.name.split(".")[0], "llm": llm,
                "audio_minutes": d["audio_minutes"], "input_words": d["input_words"],
                "seconds_extract": d["seconds_extract"], "seconds_transcribe": d["seconds_transcribe"],
                "seconds_summarize": d["seconds_summarize"], "seconds_total": d["seconds_total"],
                "seconds_per_video_minute": d["seconds_per_video_minute"],
                "seconds_per_1000_words": 1000 * d["seconds_summarize"] / d["input_words"],
                "summary_words": len(d["summary"].split()),
            })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["clip"] = df["id"].str.removeprefix("lecture").astype(int)
        df = df.sort_values(["clip", "llm"])
    return df


def wer() -> pd.DataFrame:
    path = OUT / "wer.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def speed_and_length() -> pd.DataFrame:
    """Seconds per 1,000 words and summary length, per test set, from the main runs."""
    frames = []
    clips = lecture_runs()
    if not clips.empty:
        frames.append(clips.assign(set="lectures")[["set", "id", "llm", "seconds_per_1000_words", "summary_words"]])
    for name in ("vtssum", "qmsum"):
        df = reference_scores(name)
        if not df.empty:
            frames.append(df.assign(set=name)[["set", "id", "llm", "seconds_per_1000_words", "summary_words"]])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def condition_table(base: str, other: str, label_base: str, label_other: str) -> pd.DataFrame:
    """One row per (id, llm, condition) with every metric both conditions have.

    A condition is a results name: a scores_<name>.csv and/or outputs/judge/<name>.
    For the lecture clips the main run has no scores CSV, so its speed and
    length come from lecture_runs() and its quality from the judge only.
    """
    def load(name):
        if name == "lectures":
            parts = [lecture_runs()[["id", "llm", "seconds_per_1000_words", "summary_words"]]]
        else:
            parts = [reference_scores(name)]
            if name == "lectures_nochunk":
                runs = [_read_json(p) for p in (OUT / "benchmarks" / name).glob("*/*.json")]
                parts = [pd.DataFrame([{"id": d["id"], "llm": d["llm"],
                                        "seconds_per_1000_words": d["seconds_per_1000_words"],
                                        "summary_words": len(d["summary"].split())} for d in runs])]
        judge = judge_scores(name)
        if not judge.empty:
            parts.append(judge[["id", "llm", *JUDGE_COLUMNS]])
        parts = [p.set_index(["id", "llm"]) for p in parts if not p.empty and "id" in p]
        return pd.concat(parts, axis=1) if parts else pd.DataFrame()

    a, b = load(base), load(other)
    if a.empty or b.empty:
        return pd.DataFrame()
    shared = a.index.intersection(b.index)
    cols = [c for c in a.columns if c in b.columns]
    return pd.concat([a.loc[shared, cols].assign(condition=label_base),
                      b.loc[shared, cols].assign(condition=label_other)]).reset_index()


def paired_test(df: pd.DataFrame, value: str, by: str, a, b) -> tuple[float, float, int]:
    """Paired Wilcoxon signed-rank test of `value` between by==a and by==b, matched on id.

    Returns (median of a - b, p-value, number of pairs). p is 1.0 when every
    pair is identical (the test is undefined there).
    """
    from scipy.stats import wilcoxon

    wide = df.pivot_table(index="id", columns=by, values=value).dropna()
    if a not in wide or b not in wide or wide.empty:
        return float("nan"), float("nan"), 0
    diff = wide[a] - wide[b]
    p = 1.0 if (diff == 0).all() else wilcoxon(wide[a], wide[b]).pvalue
    return float(diff.median()), float(p), len(wide)


def chunk_ablation() -> pd.DataFrame:
    """QMSum at chunk sizes 500, 1,000 (main run) and 1,500 words."""
    frames = []
    for size, name in ((500, "qmsum_chunk500"), (1000, "qmsum"), (1500, "qmsum_chunk1500")):
        df = reference_scores(name)
        if not df.empty:
            frames.append(df.assign(chunk_size=size))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def reduce_rounds() -> pd.DataFrame:
    """Extra (grouped) reduce rounds per QMSum summary, at each chunk size.

    Results written before reduce_rounds was recorded are left out.
    """
    rows = []
    for size, name in ((500, "qmsum_chunk500"), (1000, "qmsum"), (1500, "qmsum_chunk1500")):
        for path in (OUT / "benchmarks" / name).glob("*/*.json"):
            d = _read_json(path)
            if "reduce_rounds" in d:
                rows.append({"chunk_size": size, "llm": d["llm"], "id": d["id"], "reduce_rounds": d["reduce_rounds"]})
    return pd.DataFrame(rows)


def judge_agreement() -> pd.DataFrame:
    path = OUT / "judge_agreement.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def summaries(test_set: str) -> pd.DataFrame:
    """Every main-run summary of a test set, with its judge result, for browsing."""
    rows = []
    if test_set == "lectures":
        for llm in config.LLMS:
            for path in OUT.glob(f"lecture*.{llm}.json"):
                d = _read_json(path)
                rows.append({"id": path.name.split(".")[0], "llm": llm, "summary": d["summary"],
                             "transcript": d["transcript"], "reference": ""})
    else:
        for path in (OUT / "benchmarks" / test_set).glob("*/*.json"):
            d = _read_json(path)
            rows.append({"id": d["id"], "llm": d["llm"], "summary": d["summary"], "reference": d["reference"]})
    df = pd.DataFrame(rows)
    judge = judge_scores(test_set)
    if not df.empty and not judge.empty:
        df = df.merge(judge, on=["id", "llm"], how="left")
    return df
