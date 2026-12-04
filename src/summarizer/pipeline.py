"""The full pipeline: video -> audio -> transcript -> clean text -> summary.

Each stage is timed so we can report processing speed per minute of video.
"""

import json
import time
from pathlib import Path

from . import config
from .audio import extract_audio
from .clean import clean_text
from .summarize import summarize, unload_models, warm_up
from .transcribe import free_gpu_memory, segments_to_text, transcribe

SUPPORTED_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".avi"}


def transcribe_video(video_path: str | Path, work_dir: str | Path,
                     model_size: str = config.WHISPER_MODEL) -> dict:
    """Stages 1-2. Saves the transcript next to the WAV so it is reused later."""
    video_path, work_dir = Path(video_path), Path(work_dir)
    if video_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{video_path.suffix}'. Use one of {sorted(SUPPORTED_EXTENSIONS)}.")

    t0 = time.perf_counter()
    wav = extract_audio(video_path, work_dir / f"{video_path.stem}.wav")
    t1 = time.perf_counter()
    segments = transcribe(wav, model_size=model_size)
    t2 = time.perf_counter()

    duration_min = (segments[-1]["end"] / 60) if segments else 0.0
    result = {
        "video": video_path.name,
        "whisper_model": model_size,
        "segments": segments,
        "transcript": segments_to_text(segments),
        "audio_minutes": round(duration_min, 2),
        "seconds_extract": round(t1 - t0, 2),
        "seconds_transcribe": round(t2 - t1, 2),
    }
    out = work_dir / f"{video_path.stem}.transcript.{model_size}.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def summarize_text(text: str, llm: str, chunk_size: int = config.CHUNK_WORDS,
                   min_chunks: int = config.MIN_CHUNKS) -> dict:
    """Stages 3-4 on any transcript (used for videos, QMSum and VT-SSum alike)."""
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("The transcript is empty: no speech was detected.")
    model = config.LLMS.get(llm, llm)
    warm_up(model)  # not timed: loads the model and resets its prompt cache
    t0 = time.perf_counter()
    result = summarize(cleaned, model, chunk_size=chunk_size, min_chunks=min_chunks)
    result.update({
        "llm": llm,
        "chunk_size": chunk_size,
        "min_chunks": min_chunks,
        "input_words": len(cleaned.split()),
        "seconds_summarize": round(time.perf_counter() - t0, 2),
    })
    return result


def run_video(video_path: str | Path, llm: str, out_dir: str | Path = config.OUTPUT_DIR,
              chunk_size: int = config.CHUNK_WORDS, min_chunks: int = config.MIN_CHUNKS) -> dict:
    """Run every stage on one video and save the result as JSON."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    unload_models()     # an LLM left loaded by an earlier run would leave no room for Whisper
    trans = transcribe_video(video_path, out_dir)
    free_gpu_memory()  # Whisper and the LLM take turns on the 6 GB GPU
    summ = summarize_text(trans["transcript"], llm, chunk_size, min_chunks)

    result = {**trans, **summ}
    total = result["seconds_extract"] + result["seconds_transcribe"] + result["seconds_summarize"]
    result["seconds_total"] = round(total, 2)
    if result["audio_minutes"]:
        result["seconds_per_video_minute"] = round(total / result["audio_minutes"], 2)

    out = out_dir / f"{Path(video_path).stem}.{llm}.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
