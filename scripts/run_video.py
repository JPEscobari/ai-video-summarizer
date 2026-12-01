"""Summarize one video from the command line.

Example (from the project folder, with the venv active):
    python scripts/run_video.py --video data/videos/lecture1.mp4 --llm llama3-8b
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from summarizer import config  # noqa: E402
from summarizer.pipeline import run_video  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize a lecture video.")
    parser.add_argument("--video", required=True, help="Path to an mp4/mkv file")
    parser.add_argument("--llm", default="llama3-8b", choices=list(config.LLMS), help="Summarizer model")
    parser.add_argument("--chunk-size", type=int, default=config.CHUNK_WORDS, help="Maximum words per chunk")
    parser.add_argument("--min-chunks", type=int, default=config.MIN_CHUNKS,
                        help="Split into at least this many chunks (1 = allow a single prompt)")
    parser.add_argument("--out", default=str(config.OUTPUT_DIR), help="Output folder")
    args = parser.parse_args()

    try:
        result = run_video(args.video, args.llm, args.out, args.chunk_size, args.min_chunks)
    except (FileNotFoundError, ValueError, RuntimeError) as err:
        print(f"Error: {err}", file=sys.stderr)
        sys.exit(1)

    print("\n=== SUMMARY ===\n")
    print(result["summary"])
    print(f"\nAudio: {result['audio_minutes']} min | chunks: {result['num_chunks']} | "
          f"total time: {result['seconds_total']} s")


if __name__ == "__main__":
    main()
