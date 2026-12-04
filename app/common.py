"""Shared parts of the Streamlit app: author details, model colors, glossary,
cached data loaders and chart helpers. Imported by every page in views/.
"""

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from summarizer import results as R  # noqa: E402
from summarizer.judge import CRITERIA  # noqa: E402

MODELS = ["Llama 3 8B", "Mistral 7B"]
CRITERION_NAMES = {"coverage": "Coverage", "factual_accuracy": "Factual accuracy", "coherence": "Coherence",
                   "conciseness": "Conciseness", "overall": "Overall"}
METRIC_NAMES = {"rouge1": "ROUGE-1", "rouge2": "ROUGE-2", "rougeL": "ROUGE-L", "bertscore": "BERTScore",
                "seconds_per_1000_words": "Seconds per 1,000 words", "summary_words": "Summary length (words)",
                **CRITERION_NAMES}
JUDGE_METRICS = list(CRITERION_NAMES)


def dark_theme() -> bool:
    return getattr(getattr(st.context, "theme", None), "type", "light") == "dark"


def model_colors() -> dict:
    """Categorical slots 1 and 2 of the reference palette, validated for color-vision
    deficiency in both themes. The orange is under 3:1 on white, so every chart has
    a data table and a legend (color never carries identity alone). Read on every
    run, so a theme change is picked up."""
    dark = dark_theme()
    return {"Llama 3 8B": "#338ced" if dark else "#257de0", "Mistral 7B": "#e76624" if dark else "#f47230"}


def neutral() -> str:
    return "#9c9c9c" if dark_theme() else "#666666"


def model_scale() -> alt.Scale:
    colors = model_colors()
    return alt.Scale(domain=list(colors), range=list(colors.values()))


# ---------- data (cached: the files only change when a script is rerun) ----------

@st.cache_data
def load(name: str, *args) -> pd.DataFrame:
    df = getattr(R, name)(*args)
    if "llm" in df:
        df["model"] = df["llm"].map(R.LLM_NAMES)
    return df


@st.cache_data
def transcripts(test_set: str) -> dict:
    from summarizer.clean import clean_text
    from summarizer.datasets import load_qmsum, load_vtssum
    loader = {"qmsum": load_qmsum, "vtssum": load_vtssum}[test_set]
    return {x["id"]: clean_text(x["transcript"]) for x in loader()}


def p_text(p: float) -> str:
    if pd.isna(p):
        return "–"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def model_comparison(df: pd.DataFrame, metrics: list) -> pd.DataFrame:
    """Mean per model and the paired Wilcoxon test between the models, per metric."""
    rows = []
    for m in metrics:
        if m not in df:
            continue
        means = df.groupby("model")[m].mean()
        diff, p, n = R.paired_test(df, m, "model", "Llama 3 8B", "Mistral 7B")
        rows.append({"Metric": METRIC_NAMES.get(m, m), "Llama 3 8B": means.get("Llama 3 8B"),
                     "Mistral 7B": means.get("Mistral 7B"), "Pairs": n, "p (paired Wilcoxon)": p_text(p),
                     "Significant": "yes" if p < 0.05 else "no"})
    return pd.DataFrame(rows)


# ---------- chart helpers ----------

def tidy(df: pd.DataFrame, metrics: list, by: list) -> pd.DataFrame:
    """Means per group, in long form for Altair."""
    means = df.groupby(by)[[m for m in metrics if m in df]].mean().reset_index()
    long = means.melt(id_vars=by, var_name="metric", value_name="value")
    long["Metric"] = long["metric"].map(lambda m: METRIC_NAMES.get(m, m))
    return long


def bars(long: pd.DataFrame, x: str, title: str, fmt: str = ".3f", height: int = 300) -> alt.Chart:
    """Grouped bars by model, starting at zero, with a tooltip on every bar."""
    order = list(dict.fromkeys(long[x]))
    return alt.Chart(long, title=title, height=height).mark_bar(
        cornerRadiusTopLeft=4, cornerRadiusTopRight=4, width={"band": 0.9}, stroke=None,
    ).encode(
        x=alt.X(f"{x}:N", sort=order, title=None, axis=alt.Axis(labelAngle=0, labelLimit=160)),
        xOffset=alt.XOffset("model:N", sort=MODELS),
        y=alt.Y("value:Q", title=None, axis=alt.Axis(grid=True, gridOpacity=0.3)),
        color=alt.Color("model:N", scale=model_scale(), title="Model", legend=alt.Legend(orient="top")),
        tooltip=[alt.Tooltip(f"{x}:N"), alt.Tooltip("model:N", title="Model"), alt.Tooltip("value:Q", format=fmt)],
    ).configure_view(stroke=None)


def score_dots(long: pd.DataFrame, x: str, title: str, height: int = 300) -> alt.Chart:
    """Judge scores (1-5) as dots, since a 1-5 scale has no meaningful zero for bars."""
    order = list(dict.fromkeys(long[x]))
    return alt.Chart(long, title=title, height=height).mark_point(filled=True, size=140, opacity=1).encode(
        x=alt.X(f"{x}:N", sort=order, title=None, axis=alt.Axis(labelAngle=0, labelLimit=160)),
        xOffset=alt.XOffset("model:N", sort=MODELS),
        y=alt.Y("value:Q", title="Mean judge score (1-5)", scale=alt.Scale(domain=[1, 5]),
                axis=alt.Axis(grid=True, gridOpacity=0.3, values=[1, 2, 3, 4, 5])),
        color=alt.Color("model:N", scale=model_scale(), title="Model", legend=alt.Legend(orient="top")),
        shape=alt.Shape("model:N", sort=MODELS, title="Model"),
        tooltip=[alt.Tooltip(f"{x}:N"), alt.Tooltip("model:N", title="Model"), alt.Tooltip("value:Q", format=".2f")],
    ).configure_view(stroke=None)


def show(chart: alt.Chart, table: pd.DataFrame, caption: str | None = None) -> None:
    st.altair_chart(chart, width="stretch")
    if caption:
        st.caption(caption)
    with st.expander("Data table"):
        st.dataframe(table, hide_index=True, width="stretch")



# ---------- About: author, introduction, glossary ----------

ASSETS = Path(__file__).resolve().parent / "assets"
AUTHOR = {
    "name": "JP Escobari",
    "affiliation": "Nova Southeastern University · College of Computing, AI and Cybersecurity ",
    "links": {"LinkedIn": "https://www.linkedin.com/in/juanpabloescobari", "GitHub": "https://github.com/JPEscobari"},
    "intro": (
        "**A note from the Author:** \n\n"
        "_AI can summarize videos, but most tools send your recordings to a paid cloud service._ \n\n _**I wanted to know "
        "whether free AI models running on a gaming laptop can do the job well**, so I built a pipeline that "
        "turns a video into a written summary entirely on my own computer, and compared two popular free models "
        "on 10 lecture clips, 50 recorded lectures and talks, and 35 meetings. "
        "These are the results of my research._\n\n"
        "**- JP**"
    ),
}


def author_header() -> None:
    """Photo, name, affiliation, links and an intro."""
    import base64

    photo = ASSETS / "profile.png"
    left, right = st.columns([1, 4], vertical_alignment="center")
    if photo.exists():
        data = base64.b64encode(photo.read_bytes()).decode()
        left.markdown(
            f'<img src="data:image/png;base64,{data}" alt="Photo of JP Escobari" '
            'style="width:100%;max-width:235px;aspect-ratio:1;border-radius:50%;object-fit:cover;display:block;">',
            unsafe_allow_html=True)
    links = " · ".join(f"[{name}]({url})" for name, url in AUTHOR["links"].items())
    right.markdown(f"### {AUTHOR['name']}\n{AUTHOR['affiliation']}  \n{links}")
    right.markdown(AUTHOR["intro"])


PIPELINE_DOT = """
digraph {
  rankdir=LR; bgcolor="transparent"; nodesep=0.25; ranksep=0.35;
  node [shape=box, style="rounded", fontname="sans-serif", fontsize=11, color="#888888", fontcolor="#888888"];
  edge [color="#888888", arrowsize=0.7];
  video [label="Video"]; audio [label="Audio\\n(FFmpeg)"]; text [label="Transcript\\n(Whisper)"];
  chunks [label="Chunks of\\n~1,000 words"]; parts [label="One summary\\nper chunk"]; final [label="Final\\nsummary"];
  video -> audio -> text -> chunks;
  chunks -> parts [label="map", fontsize=10, fontcolor="#888888"];
  parts -> final [label="reduce", fontsize=10, fontcolor="#888888"];
}
"""

GLOSSARY = """
- **LLM (large language model):** an AI model that reads and writes text, like the ones behind chatbots.
- **Open-weight model:** a model whose trained parameters ("weights") are published, so anyone can download it and
  run it on their own hardware, without an internet service or subscription.
- **4-bit quantization:** storing the model's numbers with fewer bits so it fits in a laptop GPU's memory, at a
  small cost in accuracy.
- **Map-reduce:** summarizing a long text in two steps: summarize each piece separately (map), then combine the
  piece summaries into one (reduce).
- **Reference summary:** a summary written by a person (or, for VT-SSum, sentences selected from the lecture) that
  the models' summaries are compared against.
- **ROUGE:** how many words and word sequences a summary shares with the reference summary (0 to 1, higher is
  closer). ROUGE-1 counts single words, ROUGE-2 pairs of words, ROUGE-L the longest shared sequence.
- **BERTScore:** like ROUGE, but compares meaning instead of exact words, using another AI model. Rescaled so that
  0 means unrelated text.
- **LLM judge:** a different AI model (Google's Gemini) that reads the transcript and a summary and grades the
  summary from 1 to 5 on coverage, factual accuracy, coherence and conciseness, following a fixed rubric.
- **WER (word error rate):** the share of words the speech-to-text step got wrong, compared with an official
  transcript. Lower is better.
- **Paired Wilcoxon test, p < 0.05:** a statistical test that compares the two models on the same transcripts. A
  p-value below 0.05 means the difference is unlikely to be due to chance ("significant").
- **Spearman correlation (ρ):** how well two sets of scores agree in ranking, from -1 to 1. 1 means the judge
  ranks the summaries exactly like the human does.
- **Ablation:** changing one part of the system (here, the chunk size or the chunking itself) to see how much it
  matters.
"""
