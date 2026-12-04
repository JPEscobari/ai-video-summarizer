"""Summarize a Video page: upload a video, choose a model, get a summary and transcript.

A thin layer over the same pipeline code the command-line tool and the
experiments use (src/summarizer/pipeline.py). Needs FFmpeg, an NVIDIA GPU and
Ollama on this machine; where they are missing (for example, a hosted copy of
the app) the page says so instead of failing.
"""

import json
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import requests
import streamlit as st

from common import MODELS, R, load

from summarizer import config
from summarizer.pipeline import SUPPORTED_EXTENSIONS, summarize_text, transcribe_video
from summarizer.summarize import unload_models
from summarizer.transcribe import free_gpu_memory

LLM_BY_NAME = {name: llm for llm, name in R.LLM_NAMES.items()}
SAMPLE_DIR = config.DATA_DIR / "videos"


# ---------- checks ----------

def missing_requirements() -> list[str]:
    """What this machine lacks to run the pipeline (empty when everything is there)."""
    missing = []
    if not shutil.which("ffmpeg"):
        missing.append("FFmpeg (audio extraction)")
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() == 0:
            missing.append("an NVIDIA GPU with CUDA (Whisper)")
    except ImportError:
        missing.append("faster-whisper (Whisper)")
    try:
        tags = requests.get(f"{config.OLLAMA_URL}/api/tags", timeout=3).json()
        have = {m["name"] for m in tags.get("models", [])}
        for name, model in zip(R.LLM_NAMES.values(), config.LLMS.values()):
            if model not in have:
                missing.append(f"the {name} model in Ollama (ollama pull {model})")
    except requests.RequestException:
        missing.append("Ollama running on this computer")
    return missing


def video_minutes(path: Path) -> float | None:
    """Length of the video in minutes, from ffprobe (None if it cannot be read)."""
    result = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                             str(path)], capture_output=True, text=True)
    try:
        return float(result.stdout.strip()) / 60
    except ValueError:
        return None


@st.cache_data
def seconds_per_video_minute() -> dict:
    """Measured on the 10 lecture clips, per model, for the time estimate."""
    runs = load("lecture_runs")
    return runs.groupby("model")["seconds_per_video_minute"].mean().to_dict() if not runs.empty else {}


@st.cache_resource
def gpu_lock() -> threading.Lock:
    """One pipeline at a time: the 6 GB GPU fits only one job (shared by all browser tabs)."""
    return threading.Lock()


# ---------- output formats ----------

def clock(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def timestamped(segments: list[dict]) -> str:
    return "\n".join(f"[{clock(s['start'])}] {s['text']}" for s in segments)


def srt(segments: list[dict]) -> str:
    def t(x):
        ms = int(round(x * 1000))
        h, ms = divmod(ms, 3_600_000)
        m, ms = divmod(ms, 60_000)
        s, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
    return "\n\n".join(f"{i}\n{t(s['start'])} --> {t(s['end'])}\n{s['text']}" for i, s in enumerate(segments, 1))


# ---------- running the pipeline ----------

def run_pipeline(video: Path, name: str, model_name: str) -> dict:
    """All four stages with live progress. Returns the result, or raises with a readable message."""
    llm = LLM_BY_NAME[model_name]
    with tempfile.TemporaryDirectory() as work, st.status("Processing the video...", expanded=True) as status:
        st.write(":material/memory: Freeing GPU memory...")
        unload_models()

        st.write(":material/graphic_eq: Extracting the audio and transcribing it with Whisper medium...")
        t0 = time.perf_counter()
        trans = transcribe_video(video, work)
        free_gpu_memory()
        st.write(f"Transcribed {trans['audio_minutes']:.1f} minutes of speech in "
                 f"{trans['seconds_extract'] + trans['seconds_transcribe']:.0f} s.")
        if not trans["segments"]:
            status.update(label="No speech found", state="error")
            raise ValueError("No speech was found in this video, so there is nothing to summarize. "
                             "Check that it has an audio track with someone talking.")

        st.write(f":material/summarize: Summarizing with {model_name} (map-reduce)...")
        summ = summarize_text(trans["transcript"], llm)
        total = time.perf_counter() - t0
        status.update(label=f"Done in {total:.0f} s", state="complete", expanded=False)

    return {**trans, **summ, "video": name, "model_name": model_name, "seconds_total": round(total, 1)}


# ---------- page ----------

st.title("Summarize a Video")
st.markdown("Upload a lecture or meeting recording and get a written summary, made entirely on this computer: "
            "Whisper turns the speech into text, and the chosen model summarizes it with map-reduce.")

missing = missing_requirements()
if missing:
    st.warning("**This page needs the full pipeline on the computer running the app**, which is missing: "
               + "; ".join(missing) + ". It runs on a local GPU, so it is not available in the online version. "
               "The **Results** page shows what it produced on 95 test transcripts, and the source code is on "
               "GitHub.", icon=":material/info:")
    st.stop()

source = st.radio("Video", ["Upload a file", "Use a test clip"], horizontal=True,
                  disabled=not SAMPLE_DIR.exists(), key="source",
                  help="The test clips are the 10 MIT OpenCourseWare lecture clips used in the evaluation.")
video_path, video_name = None, None
if source == "Upload a file":
    upload = st.file_uploader("Video file", type=sorted(e.lstrip(".") for e in SUPPORTED_EXTENSIONS),
                              help="mp4, mkv, mov, webm or avi")
    if upload is not None:
        # Saved once per upload (FFmpeg needs a file on disk), and deleted after processing
        tmp = Path(tempfile.gettempdir()) / f"avs_upload_{upload.file_id}{Path(upload.name).suffix.lower()}"
        if not tmp.exists():
            tmp.write_bytes(upload.getbuffer())
        video_path, video_name = tmp, upload.name
else:
    clips = sorted(SAMPLE_DIR.glob("*.mp4"), key=lambda p: (len(p.stem), p.stem))
    pick = st.selectbox("Test clip", clips, format_func=lambda p: p.name)
    video_path, video_name = pick, pick.name

model_name = st.radio("Model", MODELS, horizontal=True, key="model",
                      help="Llama 3 8B was faster and more factually accurate in the evaluation; Mistral 7B "
                           "wrote longer summaries that covered more.")

if video_path is not None:
    minutes = video_minutes(video_path)
    if minutes is None:
        st.error("This file could not be read as a video. It may be damaged or not really a video file.",
                 icon=":material/error:")
        st.stop()
    rate = seconds_per_video_minute().get(model_name)
    estimate = f", about {minutes * rate / 60:.0f} minutes to process" if rate and minutes * rate >= 90 else (
        f", about {minutes * rate:.0f} seconds to process" if rate else "")
    st.caption(f"{video_name}: {minutes:.1f} minutes of video{estimate} "
               f"(measured speed: {rate:.1f} s per video minute with {model_name})." if rate else
               f"{video_name}: {minutes:.1f} minutes of video.")
    if minutes > 90:
        st.info("This is a long video. It works, but takes a while and the page must stay open until it finishes.")

busy = gpu_lock().locked()
if busy:
    st.info("Another video is being processed right now. Try again when it finishes.", icon=":material/hourglass:")
if st.button("Summarize", type="primary", disabled=video_path is None or busy, icon=":material/play_arrow:"):
    if not gpu_lock().acquire(blocking=False):
        st.info("Another video is being processed right now. Try again when it finishes.")
    else:
        try:
            st.session_state["result"] = run_pipeline(video_path, video_name, model_name)
        except ValueError as err:          # no speech, unsupported type
            st.warning(str(err), icon=":material/warning:")
        except RuntimeError as err:        # FFmpeg could not read it, or the model ran out of context
            st.error(f"Processing failed: {err}", icon=":material/error:")
        except requests.RequestException:
            st.error("Lost contact with Ollama during summarization. Check that it is running and try again.",
                     icon=":material/error:")
        finally:
            gpu_lock().release()
            if source == "Upload a file":
                video_path.unlink(missing_ok=True)

result = st.session_state.get("result")
if result:
    st.divider()
    st.subheader("Summary")
    st.caption(f"{result['video']} · {result['model_name']} · {result['audio_minutes']:.1f} min of speech · "
               f"{result['input_words']:,} words in {result['num_chunks']} chunks")
    st.markdown(result["summary"])

    a, b, c, d = st.columns(4)
    a.metric("Audio extraction", f"{result['seconds_extract']:.1f} s")
    b.metric("Transcription", f"{result['seconds_transcribe']:.1f} s")
    c.metric("Summarization", f"{result['seconds_summarize']:.1f} s")
    d.metric("Total", f"{result['seconds_total']:.0f} s")

    stem = Path(result["video"]).stem
    cols = st.columns(4)
    cols[0].download_button("Summary (.txt)", result["summary"], f"{stem}.summary.txt", icon=":material/download:")
    cols[1].download_button("Transcript (.txt)", timestamped(result["segments"]), f"{stem}.transcript.txt",
                            icon=":material/download:")
    cols[2].download_button("Subtitles (.srt)", srt(result["segments"]), f"{stem}.srt", icon=":material/download:")
    cols[3].download_button("Everything (.json)", json.dumps(result, indent=2), f"{stem}.json",
                            mime="application/json", icon=":material/download:")

    with st.expander(f"Transcript with timestamps ({len(result['segments'])} segments)"):
        st.text(timestamped(result["segments"]))
    with st.expander(f"Summary of each chunk (the map step, {result['num_chunks']} chunks)"):
        for i, part in enumerate(result["chunk_summaries"], 1):
            st.markdown(f"**Chunk {i}**\n\n{part}")
