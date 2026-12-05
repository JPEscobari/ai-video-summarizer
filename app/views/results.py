"""Results page: the evaluation results in tabs. Reads saved results only."""

import altair as alt
import pandas as pd
import streamlit as st

from common import (GLOSSARY, JUDGE_METRICS, METRIC_NAMES, CRITERION_NAMES, MODELS, R, bars, load,  # noqa: F401
                    model_comparison, model_scale, neutral, p_text, score_dots, show, tidy, transcripts)

st.title("Results")
with st.expander("Important technical terms used on this page"):
    st.markdown(GLOSSARY)

tabs = st.tabs(["Overview", "Key findings", "Evaluation method", "Summary quality", "Speed", "Transcription",
                "Ablations", "Judge validation", "Browse summaries"])

judge = {s: load("judge_scores", s) for s in R.SET_NAMES}
refs = {s: load("reference_scores", s) for s in ("vtssum", "qmsum")}
speed = load("speed_and_length")

# ----- Overview -----
with tabs[0]:
    st.markdown(
        """
The models were tested on three sets of transcripts:

- **10 six-minute clips** of MIT OpenCourseWare lectures (processed from the video)
- **50 recorded lectures and talks** from the VT-SSum dataset
- **35 meetings** (product design, research and parliamentary committee meetings) from the QMSum dataset
"""
    )
    st.subheader("Grade from the AI judge, by test set")
    st.caption("Average of the four criteria on a 1-5 scale (higher is better), graded twice by Gemini 3.6 Flash "
               "and averaged.")
    cols = st.columns(3)
    for col, (s, name) in zip(cols, R.SET_NAMES.items()):
        df = judge[s].assign(model=judge[s]["llm"].map(R.LLM_NAMES))
        if df.empty:
            col.info(f"No judge results for {name}")
            continue
        means = df.groupby("model")["overall"].mean()
        diff, p, n = R.paired_test(df, "overall", "model", "Llama 3 8B", "Mistral 7B")
        col.markdown(f"**{name}** ({n} pairs)")
        a, b = col.columns(2)
        a.metric("Llama 3 8B", f"{means['Llama 3 8B']:.2f}")
        b.metric("Mistral 7B", f"{means['Mistral 7B']:.2f}")
        col.caption(f"p = {p_text(p)}: " + ("a real difference (statistically significant)" if p < 0.05
                                             else "no clear difference (could be chance)"))

# ----- Key findings -----
with tabs[1]:
    q = model_comparison(judge["qmsum"].assign(model=judge["qmsum"]["llm"].map(R.LLM_NAMES)), JUDGE_METRICS)
    spd = speed.assign(model=speed["llm"].map(R.LLM_NAMES)).groupby("model")["seconds_per_1000_words"].mean()
    length = speed.assign(model=speed["llm"].map(R.LLM_NAMES)).groupby("model")["summary_words"].mean()
    st.markdown(
        f"""
- **Coverage vs accuracy.** On every test set, the judge found that Mistral 7B covers more of the transcript,
  while Llama 3 8B makes fewer factual mistakes. The gap is largest on the long QMSum meetings (factual accuracy
  {q.loc[q.Metric == 'Factual accuracy', 'Llama 3 8B'].item():.2f} vs
  {q.loc[q.Metric == 'Factual accuracy', 'Mistral 7B'].item():.2f} out of 5), where Llama 3 8B also wins
  overall.
- **Speed.** Llama 3 8B is faster on every set: {spd['Llama 3 8B']:.1f} vs {spd['Mistral 7B']:.1f} seconds per
  1,000 words of transcript, averaged over all summaries.
- **Length.** Mistral 7B's summaries are about twice as long ({length['Mistral 7B']:.0f} vs
  {length['Llama 3 8B']:.0f} words on average). Longer summaries tend to cover more and make more errors, and
  they score differently on ROUGE, so read every quality comparison with length in mind.
- **Map-reduce** is what makes long meetings possible at all: they are too long for the models to read at once.
  But on transcripts short enough to fit, giving the model the whole text at once was faster and more factually
  accurate (see Ablations).
- **Can the AI judge be trusted?** Its grades agreed with my own on coverage (Spearman 0.68), but with only 12
  hand-rated summaries the agreement on the other criteria could not be confirmed (see Judge validation).
"""
    )

# ----- Evaluation method -----
with tabs[2]:
    st.markdown(
        """
- :material/compare: **Compared with reference summaries:** ROUGE and BERTScore measure how close each summary is to
  one written for the dataset. *(Summary quality tab)*
- :material/gavel: **Graded by an AI judge:** Another AI model (Gemini) scores each summary with a rubric: coverage,
  factual accuracy, coherence and conciseness. *(Summary quality tab)*
- :material/speed: **Timed:** Seconds per 1,000 words of transcript, on the same laptop for both models.
  *(Speed tab)*
- :material/fact_check: **Judge checked by hand:** I rated 12 summaries myself and compared my grades with the
  AI judge's. *(Judge validation tab)*
"""
    )

# ----- Summary quality -----
with tabs[3]:
    st.markdown("Higher means better quality for every score on this tab.")
    s = st.radio("Test set", list(R.SET_NAMES), format_func=R.SET_NAMES.get, horizontal=True, key="quality_set")
    df = judge[s].assign(model=judge[s]["llm"].map(R.LLM_NAMES))
    st.subheader("LLM judge (Gemini)")
    if df.empty:
        st.info("No judge results yet: run scripts/run_judge.py.")
    else:
        long = tidy(df, JUDGE_METRICS, ["model"])
        show(score_dots(long, "Metric", f"Judge scores, {R.SET_NAMES[s]}"),
             model_comparison(df, JUDGE_METRICS),
             f"{len(df) // 2} transcripts. The judge gave identical scores in both of its ratings for "
             f"{df['same_both_runs'].sum()} of {len(df)} summaries.")

    st.subheader("Reference-based metrics")
    if s == "lectures":
        st.info("The lecture clips have no reference summary, so they are rated by the judge only.")
    else:
        rdf = refs[s].assign(model=refs[s]["llm"].map(R.LLM_NAMES))
        show(bars(tidy(rdf, R.ROUGE_COLUMNS, ["model"]), "Metric", f"ROUGE F1 and BERTScore, {R.SET_NAMES[s]}"),
             model_comparison(rdf, R.ROUGE_COLUMNS + ["summary_words"]),
             "BERTScore is rescaled with its baseline, so 0 means unrelated text. "
             + ("VT-SSum references are long extracts of the lecture, longer than BERTScore's 512-token limit, so "
                "its BERTScore is not informative and longer summaries get higher ROUGE recall."
                if s == "vtssum" else "QMSum references are short human-written summaries."))

# ----- Speed -----
with tabs[4]:
    sp = speed.assign(model=speed["llm"].map(R.LLM_NAMES), Set=speed["set"].map(R.SET_NAMES))
    st.subheader("Summarization speed")
    show(bars(tidy(sp, ["seconds_per_1000_words"], ["Set", "model"]), "Set",
              "Seconds per 1,000 words of transcript (lower is faster)", fmt=".1f"),
         pd.concat([model_comparison(sp[sp.set == k], ["seconds_per_1000_words"]).assign(Set=v)
                    for k, v in R.SET_NAMES.items()])[["Set", "Metric", "Llama 3 8B", "Mistral 7B", "Pairs",
                                                       "p (paired Wilcoxon)", "Significant"]],
         "Timed after a warm-up that reloads the model, so loading time is not counted. "
         "Long QMSum meetings run faster per word because the per-call overhead is spread over more text.")

    st.subheader("Summary length")
    show(bars(tidy(sp, ["summary_words"], ["Set", "model"]), "Set", "Words per summary", fmt=".0f"),
         sp.groupby(["Set", "model"])["summary_words"].agg(["mean", "std"]).round(1).reset_index())

    st.subheader("Whole pipeline on the lecture clips")
    clips = load("lecture_runs")
    if not clips.empty:
        stages = clips.groupby("model")[["audio_minutes", "seconds_extract", "seconds_transcribe",
                                          "seconds_summarize", "seconds_total", "seconds_per_video_minute"]].mean()
        a, b = st.columns(2)
        for col, m in zip((a, b), MODELS):
            col.metric(f"{m}: seconds per video minute", f"{stages.loc[m, 'seconds_per_video_minute']:.1f}")
        st.dataframe(stages.round(2).rename(columns={
            "audio_minutes": "Video minutes", "seconds_extract": "Audio extraction (s)",
            "seconds_transcribe": "Whisper medium (s)", "seconds_summarize": "Summarization (s)",
            "seconds_total": "Total (s)", "seconds_per_video_minute": "Seconds per video minute"}),
            width="stretch")
        st.caption("Means over the 10 clips (about 6 minutes each). Extraction and transcription are the same "
                   "for both models; only summarization differs.")

# ----- Transcription -----
with tabs[5]:
    w = load("wer")
    st.markdown("**Speech-to-text step accuracy.** Whisper's transcripts of the 10 lecture clips, "
                "compared word by word with MIT's official transcripts (lower is better)"
                )
    st.subheader("Whisper medium word error rate on the lecture clips")
    if w.empty:
        st.info("No WER results yet: run scripts/eval_wer.py.")
    else:
        a, b = st.columns(2)
        pooled = (w.substitutions + w.deletions + w.insertions).sum() / w.reference_words.sum()
        a.metric("Mean WER, Whisper normalization", f"{100 * w.wer_normalized.mean():.2f}%")
        b.metric("Mean WER, basic normalization", f"{100 * w.wer.mean():.2f}%")
        long = w.assign(Clip=w["clip"].astype(str), value=100 * w["wer_normalized"])
        chart = alt.Chart(long, height=280, title="WER per clip, Whisper normalization (%)").mark_bar(
            cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color=neutral(), width={"band": 0.7},
        ).encode(
            x=alt.X("Clip:N", sort=list(long["Clip"]), axis=alt.Axis(labelAngle=0)),
            y=alt.Y("value:Q", title=None, axis=alt.Axis(grid=True, gridOpacity=0.3)),
            tooltip=[alt.Tooltip("Clip:N"), alt.Tooltip("value:Q", title="WER (%)", format=".2f")],
        ).configure_view(stroke=None)
        show(chart, w, f"Against MIT OpenCourseWare's official transcripts. Pooled basic WER over all words: "
                       f"{100 * pooled:.2f}%. Whisper normalization also unifies spellings such as ok/okay, "
                       "so it counts fewer differences that are not real errors.")

# ----- Ablations -----
with tabs[6]:
    st.markdown("**Does the map-reduce design matter?** Two experiments that change one part of it: the size "
                "of the chunks, and not chunking at all.")
    st.subheader("Chunk size (QMSum meetings)")
    ch = load("chunk_ablation")
    if ch.empty:
        st.info("No chunk-size results yet.")
    else:
        metric = st.selectbox("Metric", R.ROUGE_COLUMNS + ["seconds_per_1000_words", "summary_words"],
                              format_func=METRIC_NAMES.get, key="chunk_metric")
        means = ch.groupby(["chunk_size", "model"])[metric].mean().reset_index()
        line = alt.Chart(means, height=300, title=f"{METRIC_NAMES[metric]} by chunk size").mark_line(
            strokeWidth=2, point=alt.OverlayMarkDef(filled=True, size=100),
        ).encode(
            x=alt.X("chunk_size:O", title="Chunk size (words)", axis=alt.Axis(labelAngle=0)),
            y=alt.Y(f"{metric}:Q", title=None, scale=alt.Scale(zero=metric != "bertscore"),
                    axis=alt.Axis(grid=True, gridOpacity=0.3)),
            color=alt.Color("model:N", scale=model_scale(), title="Model", legend=alt.Legend(orient="top")),
            tooltip=[alt.Tooltip("chunk_size:O", title="Chunk size"), alt.Tooltip("model:N", title="Model"),
                     alt.Tooltip(f"{metric}:Q", format=".3f")],
        ).configure_view(stroke=None)
        rows = []
        for m in MODELS:
            sub = ch[ch.model == m]
            for size in (500, 1500):
                diff, p, n = R.paired_test(sub[sub.chunk_size.isin([1000, size])], metric, "chunk_size", size, 1000)
                rows.append({"Model": m, "Chunk size": size,
                             f"Mean at {size}": sub[sub.chunk_size == size][metric].mean(),
                             "Mean at 1,000 (main run)": sub[sub.chunk_size == 1000][metric].mean(),
                             "Pairs": n, "p vs 1,000 (paired Wilcoxon)": p_text(p)})
        show(line, pd.DataFrame(rows), "1,000 words is the main configuration. Quality changes little with chunk "
                                       "size; speed changes a lot.")

        rr = load("reduce_rounds")
        if not rr.empty:
            counts = rr.groupby(["chunk_size", "model", "reduce_rounds"]).size().reset_index(name="summaries")
            counts["Extra reduce rounds"] = counts["reduce_rounds"].astype(str)
            sizes = sorted(rr.chunk_size.unique())
            sizes = [s for s in sizes if rr[rr.chunk_size == s].groupby("llm").size().min() >= 30]
            st.markdown("**Extra combining rounds.** When the part summaries are too long for one reduce "
                        "prompt, they are combined in groups first, up to 5 rounds.")
            for size in sizes:
                sub = counts[counts.chunk_size == size]
                chart = alt.Chart(sub, height=220, title=f"Chunk size {size}: summaries by number of extra rounds").mark_bar(
                    cornerRadiusTopLeft=4, cornerRadiusTopRight=4, width={"band": 0.9},
                ).encode(
                    x=alt.X("Extra reduce rounds:N", sort=[str(i) for i in range(6)], axis=alt.Axis(labelAngle=0)),
                    xOffset=alt.XOffset("model:N", sort=MODELS),
                    y=alt.Y("summaries:Q", title="Summaries", axis=alt.Axis(grid=True, gridOpacity=0.3, tickMinStep=1)),
                    color=alt.Color("model:N", scale=model_scale(), title="Model", legend=alt.Legend(orient="top")),
                    tooltip=["model:N", "Extra reduce rounds:N", "summaries:Q"],
                ).configure_view(stroke=None)
                show(chart, sub[["model", "Extra reduce rounds", "summaries"]])
            st.caption("Mistral 7B often rewrites part summaries at almost their full length, so it needs more "
                       "rounds, especially with small chunks. At 1,000 words (main run, counted from Ollama's "
                       "request log) no summary needed more than 4 rounds.")

    st.divider()
    st.subheader("No chunking: whole transcript in one map prompt")
    st.caption("Only transcripts that fit in the 4,096-token context window with both models (checked by exact "
               "token count): the 10 lecture clips and 18 VT-SSum lectures. QMSum meetings are too long.")
    which = st.radio("Transcripts", ["vtssum", "lectures"], format_func=R.SET_NAMES.get, horizontal=True,
                     key="nochunk_set")
    nc = load("condition_table", which, f"{which}_nochunk", "Map-reduce", "No chunking")
    if nc.empty:
        st.info("No no-chunking results yet.")
    else:
        options = [m for m in JUDGE_METRICS + R.ROUGE_COLUMNS + ["seconds_per_1000_words", "summary_words"] if m in nc]
        metric = st.selectbox("Metric", options, format_func=METRIC_NAMES.get, key="nochunk_metric")
        means = nc.groupby(["condition", "model"])[metric].mean().reset_index().rename(columns={metric: "value"})
        chart = (score_dots if metric in JUDGE_METRICS else bars)(
            means, "condition", f"{METRIC_NAMES[metric]}: map-reduce vs no chunking")
        rows = []
        for m in MODELS:
            sub = nc[nc.model == m]
            diff, p, n = R.paired_test(sub, metric, "condition", "No chunking", "Map-reduce")
            rows.append({"Model": m, "Map-reduce": sub[sub.condition == "Map-reduce"][metric].mean(),
                         "No chunking": sub[sub.condition == "No chunking"][metric].mean(), "Pairs": n,
                         "p (paired Wilcoxon)": p_text(p), "Significant": "yes" if p < 0.05 else "no"})
        show(chart, pd.DataFrame(rows),
             "Without chunking the summaries are shorter, which helps explain the higher factual accuracy "
             "(fewer statements that can be wrong) and the lower ROUGE on VT-SSum's long references.")

# ----- Judge validation -----
with tabs[7]:
    ag = load("judge_agreement")
    st.markdown("**Can the AI judge be trusted?** I graded 12 summaries myself with the same rubric, without "
                "knowing which model wrote them, and compared my grades with the judge's.")
    st.subheader("Does the judge agree with a human rater?")
    if ag.empty:
        st.info("No human ratings yet: fill in data/validation/human_ratings.csv and run "
                "scripts/judge_agreement.py.")
    else:
        from scipy.stats import spearmanr
        rows = []
        for c in JUDGE_METRICS:
            h, j = ag[f"human_{c}"], ag[f"judge_{c}"]
            rho, p = spearmanr(h, j)
            rows.append({"Criterion": CRITERION_NAMES[c], "Spearman ρ": round(rho, 3), "p": p_text(p),
                         "Human mean": round(h.mean(), 2), "Judge mean": round(j.mean(), 2),
                         "Mean abs. difference": round((h - j).abs().mean(), 2),
                         "Judge minus human": round((j - h).mean(), 2),
                         "Human 5s": int((h == 5).sum()), "Judge 5s": int((j == 5).sum())})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(f"{len(ag)} blind-rated summaries (2 transcripts per test set, both models). Coherence and "
                   "conciseness were 5 for almost every summary, so their correlations are mostly ties and "
                   "cannot be interpreted. The judge is slightly more lenient on every criterion.")

        c = st.selectbox("Criterion", JUDGE_METRICS, format_func=CRITERION_NAMES.get, key="agree_c")
        pts = ag.assign(model=ag["llm"].map(R.LLM_NAMES), Set=ag["set"].map(R.SET_NAMES))
        base = alt.Chart(pts, height=320, title=f"{CRITERION_NAMES[c]}: human vs judge")
        diagonal = alt.Chart(pd.DataFrame({"x": [1, 5], "y": [1, 5]})).mark_line(
            color=neutral(), strokeDash=[4, 4], strokeWidth=1).encode(x="x:Q", y="y:Q")
        dots = base.mark_point(filled=True, size=120, opacity=0.85).encode(
            x=alt.X("jittered:Q", title="Human score", scale=alt.Scale(domain=[0.7, 5.3]),
                    axis=alt.Axis(values=[1, 2, 3, 4, 5], grid=True, gridOpacity=0.3)),
            y=alt.Y(f"judge_{c}:Q", title="Judge score (mean of 2)", scale=alt.Scale(domain=[0.7, 5.3]),
                    axis=alt.Axis(values=[1, 2, 3, 4, 5], grid=True, gridOpacity=0.3)),
            color=alt.Color("model:N", scale=model_scale(), title="Model", legend=alt.Legend(orient="top")),
            shape=alt.Shape("model:N", sort=MODELS, title="Model"),
            tooltip=["summary:N", "Set:N", "model:N", alt.Tooltip(f"human_{c}:Q", title="Human"),
                     alt.Tooltip(f"judge_{c}:Q", title="Judge"), alt.Tooltip("human_notes:N", title="Human notes")],
        ).transform_calculate(jittered=f"datum['human_{c}'] + (random() - 0.5) * 0.3")
        show((diagonal + dots).configure_view(stroke=None),
             pts[["summary", "Set", "model", f"human_{c}", f"judge_{c}", "human_notes", "judge_unsupported_claims"]],
             "Points on the dashed line are full agreement; points above it are where the judge was more lenient. "
             "Overlapping points are spread sideways slightly.")

# ----- Browse -----
with tabs[8]:
    st.markdown("**Read the summaries yourself.** Pick a transcript to see both models' summaries side by side, "
                "with the judge's grades and any mistakes it found.")
    s = st.radio("Test set", list(R.SET_NAMES), format_func=R.SET_NAMES.get, horizontal=True, key="browse_set")
    sm = load("summaries", s)
    if sm.empty:
        st.info("No summaries for this set yet.")
    else:
        ids = sorted(sm["id"].unique(), key=lambda i: (len(i), i) if s == "lectures" else i)
        item = st.selectbox("Transcript", ids, key="browse_item")
        rows = sm[sm["id"] == item]
        text = rows["transcript"].iloc[0] if s == "lectures" else transcripts(s).get(item, "")
        with st.expander(f"Transcript ({len(text.split()):,} words)"):
            st.write(text)
        if s != "lectures":
            with st.expander("Reference summary"):
                st.write(rows["reference"].iloc[0])
        cols = st.columns(2)
        for col, llm in zip(cols, ("llama3-8b", "mistral-7b")):
            r = rows[rows["llm"] == llm]
            col.markdown(f"#### {R.LLM_NAMES[llm]}")
            if r.empty:
                col.info("No summary.")
                continue
            r = r.iloc[0]
            col.write(r["summary"])
            col.caption(f"{len(r['summary'].split())} words")
            if "overall" in r and pd.notna(r.get("overall")):
                col.dataframe(pd.DataFrame({"Criterion": [CRITERION_NAMES[c] for c in JUDGE_METRICS],
                                            "Judge score": [r[c] for c in JUDGE_METRICS]}),
                              hide_index=True, width="stretch")
                claims = r["unsupported_claims"]
                if isinstance(claims, list) and claims:
                    col.markdown("**Unsupported claims found by the judge** (from both ratings)")
                    for claim in dict.fromkeys(claims):
                        col.markdown(f"- {claim}")
                else:
                    col.caption("The judge found no unsupported claims.")

