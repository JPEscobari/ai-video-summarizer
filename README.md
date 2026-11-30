# AI Video Summarizer

Turns a lecture video into a short summary with a fully local pipeline, and compares open-weight LLMs on the summarization step.

```
video ──FFmpeg──▶ 16 kHz WAV ──Whisper──▶ transcript ──clean + chunk──▶ map-reduce summary (Ollama LLM)
```

## Project layout

| Path | What it holds |
|---|---|
| `src/summarizer/config.py` | Shared settings (models, context window, chunk size) |
| `src/summarizer/audio.py` | Stage 1: audio extraction with FFmpeg |
| `src/summarizer/transcribe.py` | Stage 2: speech-to-text with faster-whisper |
| `src/summarizer/clean.py` | Stage 3: cleaning and chunking |
| `src/summarizer/summarize.py` | Stage 4: map-reduce summarization through Ollama |
| `src/summarizer/pipeline.py` | All stages together, with timing |
| `scripts/run_video.py` | Command-line tool for one video |
| `tests/` | Unit tests |
| `data/`, `outputs/` | Inputs and results (not committed) |

## Setup (Windows laptop, WSL Ubuntu, RTX 4050)

1. **GPU check.** Keep the NVIDIA driver up to date in Windows (WSL uses the Windows driver; do not install a Linux driver). In Ubuntu, run `nvidia-smi`: it should list the RTX 4050.
2. **System packages:**
   ```bash
   sudo apt update && sudo apt install -y ffmpeg git python3-venv python3-pip
   ```
3. **Ollama and the two models** (Download size: ~9 GB):
   ```bash
   curl -fsSL https://ollama.com/install.sh | sh
   ollama pull llama3:8b
   ollama pull mistral:7b
   ```
   If `ollama list` says it can't connect, start the server in another terminal with `ollama serve`.
4. **Python environment** (from the project folder):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
5. **Let faster-whisper find the CUDA libraries.** Run this in each new terminal after activating the venv (or add it to `~/.bashrc`):
   ```bash
   export LD_LIBRARY_PATH=$(python3 -c 'import os, nvidia.cublas.lib, nvidia.cudnn.lib; print(os.path.dirname(nvidia.cublas.lib.__file__) + ":" + os.path.dirname(nvidia.cudnn.lib.__file__))')
   ```

## Usage

```bash
pytest                                   # unit tests (no GPU needed)
python scripts/run_video.py --video data/videos/lecture1.mp4 --llm llama3-8b
python scripts/run_video.py --video data/videos/lecture1.mp4 --llm mistral-7b
```

Results are saved in `outputs/` as JSON: transcript with timestamps, chunk summaries, final summary and timings.
