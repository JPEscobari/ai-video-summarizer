"""Cut a short clip from a full lecture and build its reference transcript.

Example (from the project folder, with the venv active):
    python scripts/make_clip.py --video data/raw/Lecture3.mp4 \
        --transcript data/raw/Lecture3.pdf --start 5:00 --minutes 6

Outputs:
    data/videos/<name>.mp4              the clip, for the pipeline
    data/references/<name>.txt          the official transcript of the clip (WER reference)
    data/references/<name>.align.json   cut times and boundary match scores
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from summarizer import config  # noqa: E402
from summarizer.pipeline import transcribe_video  # noqa: E402
from summarizer.reference import find_clip_span, read_ocw_pdf  # noqa: E402
from summarizer.transcribe import free_gpu_memory  # noqa: E402


def parse_time(value: str) -> float:
    """'5:00' or '1:05:30' or '300' -> seconds."""
    seconds = 0.0
    for part in value.split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


def nearest_pause(video: Path, target: float, window: float = 10.0) -> float:
    """Move a cut point to the middle of the nearest pause in speech.

    Looks within +/- window seconds of target. Returns target unchanged if no
    pause is found, so a cut never fails because of this step.
    """
    begin = max(0.0, target - window)
    cmd = ["ffmpeg", "-ss", str(begin), "-t", str(2 * window), "-i", str(video),
           "-vn", "-af", "silencedetect=noise=-35dB:d=0.3", "-f", "null", "-"]
    log = subprocess.run(cmd, capture_output=True, text=True).stderr
    starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", log)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", log)]
    mids = [begin + (s + e) / 2 for s, e in zip(starts, ends)]
    return min(mids, key=lambda m: abs(m - target)) if mids else target


def cut_clip(video: Path, start: float, duration: float, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    # Re-encoding (instead of stream copy) makes the cut exact to the frame
    cmd = ["ffmpeg", "-y", "-ss", f"{start:.2f}", "-i", str(video), "-t", f"{duration:.2f}",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "aac", str(out)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg failed:\n{result.stderr[-500:]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Cut a lecture clip and its reference transcript.")
    parser.add_argument("--video", required=True, help="Full lecture video")
    parser.add_argument("--transcript", required=True, help="Official OCW transcript (PDF)")
    parser.add_argument("--start", required=True, help="Clip start, e.g. 5:00")
    parser.add_argument("--minutes", type=float, default=6.0, help="Clip length (default 6)")
    parser.add_argument("--name", help="Clip name (default: <video>_clip)")
    args = parser.parse_args()

    video = Path(args.video)
    name = args.name or f"{video.stem}_clip"
    clip_path = config.DATA_DIR / "videos" / f"{name}.mp4"
    ref_dir = config.DATA_DIR / "references"
    ref_dir.mkdir(parents=True, exist_ok=True)

    # 1. Cut at pauses near the requested times
    target_start = parse_time(args.start)
    start = nearest_pause(video, target_start)
    end = nearest_pause(video, target_start + args.minutes * 60)
    print(f"Cutting {start:.1f}s to {end:.1f}s ({(end - start) / 60:.2f} min) -> {clip_path}")
    cut_clip(video, start, end - start, clip_path)

    # 2. Transcribe the clip (only to find the boundaries in the official text)
    trans = transcribe_video(clip_path, ref_dir / ".work")
    free_gpu_memory()

    # 3. Cut the official transcript to the same span
    span = find_clip_span(trans["transcript"], read_ocw_pdf(args.transcript))
    (ref_dir / f"{name}.txt").write_text(span.pop("text") + "\n", encoding="utf-8")
    info = {"source_video": video.name, "source_transcript": Path(args.transcript).name,
            "clip_start_s": round(start, 2), "clip_end_s": round(end, 2), **span}
    (ref_dir / f"{name}.align.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    print(json.dumps(info, indent=2))
    if min(span["start_score"], span["end_score"]) < 0.6:
        print("WARNING: a boundary matched poorly; check the reference text by hand.")


if __name__ == "__main__":
    main()
