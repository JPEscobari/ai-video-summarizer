"""Default settings for the pipeline.

Every experiment uses these values unless a script overrides them, so both
LLMs always get the same chunk size, context window and decoding settings.
"""

from pathlib import Path

# Project folders
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Speech recognition (fixed step in the main experiment)
WHISPER_MODEL = "medium"        # faster-whisper model size
WHISPER_DEVICE = "cuda"         # "cuda" on the RTX 4060, "cpu" as a fallback
WHISPER_COMPUTE_TYPE = "float16"  # use "int8" on CPU

# Summarizer models, as Ollama names them (default tags are 4-bit quantized)
LLMS = {
    "llama3-8b": "llama3:8b",
    "mistral-7b": "mistral:7b",
}

# Settings shared by every LLM so the comparison is fair
OLLAMA_URL = "http://localhost:11434"
NUM_CTX = 8192          # context window in tokens (Llama 3 8B's maximum)
TEMPERATURE = 0.0       # deterministic output
SEED = 42

# Chunking (main experiment; the ablation also tries 500 and 1500)
CHUNK_WORDS = 1000
