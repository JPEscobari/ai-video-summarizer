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
| `src/summarizer/judge.py` | LLM-as-a-judge: Gemini rubric, bias controls, retries |
| `src/summarizer/datasets.py` | Loads QMSum and the VT-SSum sample as (id, transcript, reference) |
| `src/summarizer/metrics.py` | Evaluation metrics (WER, with basic and Whisper-style normalization) |
| `src/summarizer/reference.py` | Reference transcripts for clips (reads OCW PDFs, aligns the clip) |
| `src/summarizer/results.py` | Loads all saved results into tables for the results page |
| `scripts/run_video.py` | Command-line tool for one video |
| `scripts/eval_wer.py` | Whisper WER on every clip with a reference, saved to `outputs/wer.csv` |
| `scripts/run_benchmark.py` | Summarizes QMSum or the VT-SSum sample with both LLMs (resumable) |
| `scripts/eval_summaries.py` | ROUGE, BERTScore and paired Wilcoxon tests for benchmark summaries |
| `scripts/run_judge.py` | Rates every summary with the Gemini judge (4-criterion rubric, resumable) |
| `scripts/check_prompts.py` | Checks the prompts on held-out dev passages (no preface lines) |
| `scripts/make_clip.py` | Cuts a test clip from a full lecture, with its reference transcript |
| `scripts/select_nochunk.py` | Picks the transcripts that fit in one prompt (no-chunking ablation) |
| `scripts/compare_conditions.py` | Compares an ablation with the main run (paired Wilcoxon per model) |
| `scripts/make_rating_sheet.py` | Builds the blind sheet for rating 12 summaries by hand |
| `scripts/judge_agreement.py` | Judge-vs-human Spearman correlation per criterion |
| `app/streamlit_app.py` | Web app entry point: About, Summarize a Video and Results pages (in `app/views/`) |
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
5. **Ollama memory settings** (so the models fit the 6 GB GPU as far as possible):
   ```bash
   sudo mkdir -p /etc/systemd/system/ollama.service.d
   printf '[Service]\nEnvironment="OLLAMA_FLASH_ATTENTION=1"\nEnvironment="OLLAMA_KV_CACHE_TYPE=q8_0"\n' | sudo tee /etc/systemd/system/ollama.service.d/override.conf
   sudo systemctl daemon-reload && sudo systemctl restart ollama
   ```

faster-whisper finds the pip-installed CUDA libraries by itself (see `transcribe.py`), so no `LD_LIBRARY_PATH` setup is needed.

6. **Benchmark data** (QMSum and the VT-SSum test split, ~235 MB; kept out of git):
   ```bash
   mkdir -p data/datasets && cd data/datasets
   git clone --depth 1 https://github.com/Yale-LILY/QMSum.git qmsum
   git clone --depth 1 --filter=blob:none --sparse https://github.com/Dod-o/VT-SSum.git vt-ssum
   cd vt-ssum && git sparse-checkout set test && cd ../../..
   ```
   `src/summarizer/datasets.py` loads both into the same format. The VT-SSum sample (50 of the 962 test lectures, fixed seed) and the QMSum queries used are listed in `splits/`.

## Usage

```bash
pytest                                   # unit tests (no GPU needed)
python scripts/run_video.py --video data/videos/lecture1.mp4 --llm llama3-8b
python scripts/run_video.py --video data/videos/lecture1.mp4 --llm mistral-7b
```

### Making a test clip from a full MIT OCW lecture

OCW lectures are 40-80 minutes and their official transcripts are PDFs without timestamps. `make_clip.py` cuts a clip (snapping both ends to pauses in speech), transcribes it, and finds the same span in the official transcript to use as the WER reference:

```bash
python scripts/make_clip.py --video data/raw/Lecture3.mp4 --transcript data/raw/Lecture3.pdf \
    --start 5:00 --minutes 6 --name lecture3
```

This writes `data/videos/lecture3.mp4`, `data/references/lecture3.txt` and `data/references/lecture3.align.json` (cut times and boundary match scores; a score below 0.6 means the reference should be checked by hand).

Results are saved in `outputs/` as JSON: transcript with timestamps, chunk summaries, final summary and timings.

### Evaluation

```bash
python scripts/eval_wer.py         # WER of each clip (needs the pipeline's transcripts in outputs/)
python scripts/check_prompts.py    # prompt check on held-out passages (words 4,000-5,000 of each lecture)

python scripts/run_benchmark.py --dataset vtssum    # ~50 min; safe to stop and restart
python scripts/run_benchmark.py --dataset qmsum     # ~1.5 h
python scripts/eval_summaries.py --dataset vtssum   # ROUGE + BERTScore -> outputs/scores_vtssum.csv
python scripts/eval_summaries.py --dataset qmsum

python scripts/run_judge.py --set lectures         # Gemini judge; also --set vtssum / qmsum

# Ablations
python scripts/run_benchmark.py --dataset qmsum --chunk-size 500 --tag chunk500     # also 1500
python scripts/select_nochunk.py                    # transcripts that fit in one prompt -> splits/
python scripts/run_benchmark.py --dataset vtssum --chunk-size 3000 --min-chunks 1 \
    --ids-file splits/nochunk_vtssum.txt --tag nochunk                              # also --dataset lectures
python scripts/compare_conditions.py --base qmsum --other qmsum_chunk500 qmsum_chunk1500

# Judge validation: build the blind sheet, rate in data/validation/human_ratings.csv, then
python scripts/make_rating_sheet.py
python scripts/judge_agreement.py
```

### Web app

```bash
streamlit run app/streamlit_app.py     # then open http://localhost:8501 in a browser
```

Three pages, in a menu at the top:

- **About**: the author, what the project is, and how the pipeline works.
- **Summarize a Video**: upload a video (mp4, mkv, mov, webm, avi; up to 4 GB, set in `.streamlit/config.toml`) or pick a test clip, choose the model, and get the summary, a timestamped transcript and subtitles, with downloads. It needs FFmpeg, the GPU and Ollama; without them it explains what is missing. One video is processed at a time.
- **Results**: the evaluation results, read from `outputs/` and `data/validation/` (it never runs a model, so it works with the GPU busy). Tabs: overview, key findings, evaluation method, summary quality, speed, transcription, ablations, judge validation, and a browser for the summaries.

The judge needs a Gemini API key in a `.env` file in the project folder (`GEMINI_API_KEY=...`; the file is git-ignored). It uses `gemini-3.6-flash` on the paid tier: on the free tier, Flash was overloaded and Flash-Lite missed factual errors in testing. The main experiment uses about 3M input and 0.5M output tokens.

Keep GPU-heavy apps closed during runs: both LLMs are forced fully onto the 6 GB GPU (`NUM_GPU_LAYERS`), so another app taking GPU memory makes Ollama fail instead of slowing down. BERTScore truncates texts at 512 tokens; many VT-SSum references are longer.

`eval_wer.py` reports two values per clip: `wer` (lowercase, no punctuation: the main result) and `wer_normalized` (also applies the English text normalizer from the Whisper paper, so numbers, spellings and filler sounds do not count as errors).

