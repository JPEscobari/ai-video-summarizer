"""Stage 2: speech-to-text with faster-whisper."""

from functools import lru_cache
from pathlib import Path

from . import config


def _preload_cuda_libraries() -> None:
    """Load the pip-installed cuBLAS and cuDNN so faster-whisper can find them.

    Without this, every terminal would need LD_LIBRARY_PATH set by hand. Loading
    a library with RTLD_GLOBAL makes it visible to later lookups by name.
    Does nothing if the nvidia-* packages are not installed (e.g. CPU only).
    """
    import ctypes
    try:
        import nvidia.cublas.lib
        import nvidia.cudnn.lib
    except ImportError:
        return
    libs = [p for pkg in (nvidia.cublas.lib, nvidia.cudnn.lib)
            for folder in pkg.__path__ for p in sorted(Path(folder).glob("*.so*"))]
    # Some libraries depend on others in the list: retry until nothing new loads
    while libs:
        failed = []
        for lib in libs:
            try:
                ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                failed.append(lib)
        if len(failed) == len(libs):
            return  # the rest cannot load; faster-whisper will report the real error
        libs = failed


@lru_cache(maxsize=2)
def _load_model(size: str, device: str, compute_type: str):
    # Imported here so the rest of the project works without a GPU stack
    if device == "cuda":
        _preload_cuda_libraries()
    from faster_whisper import WhisperModel
    return WhisperModel(size, device=device, compute_type=compute_type)


def transcribe(
    wav_path: str | Path,
    model_size: str = config.WHISPER_MODEL,
    device: str = config.WHISPER_DEVICE,
    compute_type: str = config.WHISPER_COMPUTE_TYPE,
) -> list[dict]:
    """Return a list of timestamped segments: [{"start", "end", "text"}, ...].

    An empty list means the audio had no speech (for example, a silent file).
    """
    model = _load_model(model_size, device, compute_type)
    # vad_filter skips long silences, which also prevents Whisper from
    # "hallucinating" text on silent audio
    segments, _info = model.transcribe(str(wav_path), language="en", vad_filter=True)
    return [
        {"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()}
        for s in segments
        if s.text.strip()
    ]


def segments_to_text(segments: list[dict]) -> str:
    """Join the segments into one plain-text transcript."""
    return " ".join(s["text"] for s in segments)


def free_gpu_memory() -> None:
    """Unload Whisper so the LLM has the whole 6 GB of GPU memory."""
    import gc
    _load_model.cache_clear()  # drop our reference to the model
    gc.collect()               # CTranslate2 releases GPU memory when the model is freed
