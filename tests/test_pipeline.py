"""Stage and edge-case tests for the video pipeline.

The test videos are generated with FFmpeg (a color pattern with a tone, or
with silence), so no dataset is needed. Tests that need the GPU, Ollama or the
lecture clips are skipped when those are not available:
    pytest tests/test_pipeline.py -v      # shows which ran and which were skipped
"""

import shutil
import subprocess
import sys
import wave
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from summarizer import config  # noqa: E402
from summarizer.audio import extract_audio  # noqa: E402
from summarizer.pipeline import run_video, summarize_text, transcribe_video  # noqa: E402

HAS_FFMPEG = shutil.which("ffmpeg") is not None


def _has_gpu() -> bool:
    try:
        import ctranslate2
        return ctranslate2.get_cuda_device_count() > 0
    except ImportError:
        return False


def _has_ollama() -> bool:
    import requests
    try:
        return requests.get(f"{config.OLLAMA_URL}/api/tags", timeout=3).ok
    except requests.RequestException:
        return False


needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="FFmpeg not installed")
needs_gpu = pytest.mark.skipif(not (HAS_FFMPEG and _has_gpu()), reason="needs FFmpeg and a CUDA GPU")
LECTURE = config.DATA_DIR / "videos" / "lecture1.mp4"


def make_video(path: Path, seconds: int = 3, audio: str = "sine=frequency=440") -> Path:
    """A small test video: a color pattern with a tone (or silence with audio='anullsrc')."""
    source = "anullsrc=r=44100:cl=stereo" if audio == "anullsrc" else audio
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"testsrc=size=160x120:rate=10:duration={seconds}",
                    "-f", "lavfi", "-t", str(seconds), "-i", source, "-shortest", "-c:v", "libx264", "-c:a", "aac",
                    str(path)], check=True)
    return path


# ---------- stage 1: audio extraction ----------

@needs_ffmpeg
def test_extract_audio_gives_16khz_mono_wav(tmp_path):
    wav = extract_audio(make_video(tmp_path / "tone.mp4"), tmp_path / "tone.wav")
    with wave.open(str(wav)) as w:
        assert w.getframerate() == 16000
        assert w.getnchannels() == 1
        assert 2.5 < w.getnframes() / w.getframerate() < 3.5


@needs_ffmpeg
def test_extract_audio_works_for_mkv(tmp_path):
    wav = extract_audio(make_video(tmp_path / "tone.mkv"), tmp_path / "tone.wav")
    assert wav.stat().st_size > 0


# ---------- edge cases: wrong file type, broken file, missing file ----------

def test_wrong_file_type_is_rejected(tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_text("not a video")
    with pytest.raises(ValueError, match="Unsupported file type"):
        transcribe_video(notes, tmp_path)


@needs_ffmpeg
def test_file_that_is_not_a_video_fails_with_a_clear_error(tmp_path):
    fake = tmp_path / "fake.mp4"
    fake.write_text("this is text with a video extension")
    with pytest.raises(RuntimeError, match="FFmpeg failed"):
        extract_audio(fake, tmp_path / "fake.wav")


def test_missing_file_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract_audio(tmp_path / "nowhere.mp4", tmp_path / "out.wav")


def test_empty_transcript_is_not_summarized():
    with pytest.raises(ValueError, match="no speech"):
        summarize_text("   ", "llama3-8b")


# ---------- stage 2 and edge case: silent video (GPU) ----------

@needs_gpu
def test_silent_video_has_no_speech(tmp_path):
    trans = transcribe_video(make_video(tmp_path / "silent.mp4", seconds=10, audio="anullsrc"), tmp_path)
    assert trans["segments"] == []
    assert trans["transcript"] == ""


@needs_gpu
def test_silent_video_end_to_end_reports_no_speech(tmp_path):
    with pytest.raises(ValueError, match="no speech"):
        run_video(make_video(tmp_path / "silent.mp4", seconds=10, audio="anullsrc"), "llama3-8b", tmp_path)


# ---------- stage 2 and the whole pipeline on a 1-minute lecture clip (GPU, Ollama, data) ----------

@pytest.fixture
def one_minute_clip(tmp_path):
    if not LECTURE.exists():
        pytest.skip(f"needs {LECTURE}")
    clip = tmp_path / "one_minute.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(LECTURE), "-t", "60", "-c", "copy", str(clip)], check=True)
    return clip


@needs_gpu
def test_transcribe_one_minute_clip(one_minute_clip, tmp_path):
    trans = transcribe_video(one_minute_clip, tmp_path)
    assert 100 < len(trans["transcript"].split()) < 300           # normal speech is ~120-180 words a minute
    assert all(s["start"] <= s["end"] for s in trans["segments"])
    assert trans["segments"][-1]["end"] <= 61


@needs_gpu
@pytest.mark.skipif(not _has_ollama(), reason="needs Ollama running")
def test_whole_pipeline_on_one_minute_clip(one_minute_clip, tmp_path):
    result = run_video(one_minute_clip, "llama3-8b", tmp_path)
    assert result["num_chunks"] == config.MIN_CHUNKS
    assert 20 < len(result["summary"].split()) < 300
    assert result["seconds_per_video_minute"] > 0
    assert (tmp_path / "one_minute.llama3-8b.json").exists()
