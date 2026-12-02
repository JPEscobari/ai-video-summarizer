"""Benchmark test sets, loaded into one common format.

Every loader returns a list of {"id", "transcript", "reference"} dicts, so the
same summarization and evaluation code runs on every test set.

Data lives in data/datasets/ (not committed; see the README for downloading):
    qmsum/    https://github.com/Yale-LILY/QMSum      (MIT license)
    vt-ssum/  https://github.com/Dod-o/VT-SSum        (CC BY-NC-ND 4.0; test split only)
"""

import json
import random
from pathlib import Path

from . import config

DATASETS_DIR = config.DATA_DIR / "datasets"
VTSSUM_SAMPLE_SIZE = 50
VTSSUM_SAMPLE_SEED = 42


def load_qmsum(split: str = "test", root: Path = DATASETS_DIR / "qmsum") -> list[dict]:
    """QMSum meetings (Zhong et al., 2021) with their human-written summaries.

    The reference is the answer to the meeting's general (whole-meeting) query.
    Most are worded "Summarize the whole meeting."; three test meetings word it
    differently ("What was the overall discussion of the meeting?"). Two
    meetings have a second, narrower general query about decisions only, so a
    "Summarize..." query is preferred when there is one.

    The transcript keeps speaker names ("Grad C: ..."), since a meeting summary
    often says who proposed or decided what. Sound tags such as {vocalsound}
    are removed later by clean.clean_text.
    """
    items = []
    for path in sorted((root / "data" / "ALL" / split).glob("*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        general = d["general_query_list"]
        summarize = [q for q in general if q["query"].lower().startswith("summarize")]
        chosen = summarize if summarize else general
        if len(chosen) != 1:
            raise ValueError(f"{path.name}: cannot pick one whole-meeting query from {len(general)}")
        transcript = "\n".join(f"{t['speaker']}: {t['content']}" for t in d["meeting_transcripts"])
        items.append({"id": path.stem, "query": chosen[0]["query"], "transcript": transcript,
                      "reference": chosen[0]["answer"]})
    return items


def load_vtssum(n: int | None = VTSSUM_SAMPLE_SIZE, seed: int = VTSSUM_SAMPLE_SEED,
                root: Path = DATASETS_DIR / "vt-ssum") -> list[dict]:
    """A random sample of VT-SSum test lectures (Lv et al., 2021).

    The reference is extractive: the transcript sentences labeled as matching
    the lecture slides (label 1), in order. It is not human-written, so ROUGE
    and BERTScore on this set are secondary evidence (see the proposal).
    The sample is drawn from the sorted file list with a fixed seed, so it is
    the same on every machine. n=None returns the whole test split.
    """
    paths = sorted((root / "test").glob("*.json"))
    if n is not None:
        paths = sorted(random.Random(seed).sample(paths, n))
    items = []
    for path in paths:
        d = json.loads(path.read_text(encoding="utf-8"))
        sentences = [s for clip in d["summarization"].values() for s in clip["summarization_data"]]
        items.append({
            "id": d["id"],
            "title": d["title"],
            "transcript": " ".join(s["sent"] for s in sentences),
            "reference": " ".join(s["sent"] for s in sentences if s["label"] == 1),
        })
    return items


def load_lectures(root: Path = config.OUTPUT_DIR) -> list[dict]:
    """The 10 MIT OCW lecture clips, as transcribed by Whisper (no reference summary).

    Reads outputs/lecture<N>.transcript.medium.json, written by run_video.py,
    so the text is exactly what the main summaries were made from. There is no
    reference summary, so these are rated by the LLM judge only.
    """
    paths = sorted(root.glob("lecture*.transcript.medium.json"),
                   key=lambda p: int(p.name.split(".")[0].removeprefix("lecture")))
    return [{"id": p.name.split(".")[0],
             "transcript": json.loads(p.read_text(encoding="utf-8"))["transcript"],
             "reference": ""}
            for p in paths]
