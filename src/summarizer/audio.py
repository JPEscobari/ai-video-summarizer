"""Stage 1: pull the audio track out of a video file with FFmpeg."""

import subprocess
from pathlib import Path


def extract_audio(video_path: str | Path, wav_path: str | Path) -> Path:
    """Convert a video (mp4, mkv, ...) into a 16 kHz mono WAV file.

    Whisper was trained on 16 kHz audio, so we resample here once instead of
    letting every later step do it.
    """
    video_path, wav_path = Path(video_path), Path(wav_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    wav_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg", "-y",          # overwrite the output if it exists
        "-i", str(video_path),
        "-vn",                   # drop the video stream
        "-ac", "1",              # mono
        "-ar", "16000",          # 16 kHz
        "-f", "wav",
        str(wav_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        # Most common cause: the file is not a real video or has no audio track
        raise RuntimeError(f"FFmpeg failed on {video_path.name}:\n{result.stderr[-500:]}")
    return wav_path
