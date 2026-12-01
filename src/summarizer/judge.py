"""LLM-as-a-judge: Gemini rates one summary against its transcript (G-Eval style).

Bias controls (Zheng et al., 2023): the judge is from a different model family
than both summarizers, sees one summary at a time with no model name, uses a
fixed prompt at temperature 0, is told not to reward length, and every summary
is rated twice (the two ratings are averaged).
"""

import os
import time

from . import config

JUDGE_MODEL = "gemini-3.6-flash"   # paid tier. On the free tier, Flash was overloaded
                                   # (503 errors for 30+ minutes) and Flash-Lite missed
                                   # factual errors in testing. Requests for
                                   # "gemini-3.5-flash" were also served by 3.6, so
                                   # every call records the version that answered.
JUDGE_REPEATS = 2
CRITERIA = ("coverage", "factual_accuracy", "coherence", "conciseness")

JUDGE_SYSTEM = "You are a careful, strict evaluator of written summaries of lectures and meetings."

JUDGE_PROMPT = """You will be given a transcript and a summary of it. Evaluate the summary in three steps.

Step 1 - main_ideas: list the main ideas of the whole transcript (usually 3 to 8), from beginning to end.
Step 2 - unsupported_claims: check every statement of the summary against the transcript, and list each one that is not supported, is wrong, or garbles what was said (wrong names, numbers, examples or relationships). Write an empty list if there are none.
Step 3 - for each criterion, write a one- or two-sentence reason, then a score from 1 to 5 using these definitions:

coverage (main ideas from Step 1 included in the summary)
  5 = all main ideas; 4 = one main idea missing or barely mentioned; 3 = several missing;
  2 = only a small part of the transcript is covered; 1 = almost none.
factual_accuracy (based on Step 2)
  5 = no unsupported or wrong statements; 4 = one minor inaccuracy; 3 = one clear error or several minor ones;
  2 = several clear errors; 1 = mostly wrong or invented.
coherence
  5 = well organized, every sentence connects logically; 4 = minor awkwardness; 3 = some disorganized or
  unclear passages; 2 = hard to follow; 1 = incoherent.
conciseness
  5 = no repetition, filler or unimportant detail; 4 = a little; 3 = noticeable repetition or filler;
  2 = a lot; 1 = mostly filler.

Rate each criterion on its own. Do not reward or penalize a summary for its length alone. The transcript is a transcription of speech and may contain disfluencies; judge the summary, not the transcript.

<transcript>
{transcript}
</transcript>

<summary>
{summary}
</summary>"""


def _response_schema():
    from google.genai import types

    criterion = types.Schema(
        type=types.Type.OBJECT,
        properties={"reason": types.Schema(type=types.Type.STRING),
                    "score": types.Schema(type=types.Type.INTEGER, minimum=1, maximum=5)},
        required=["reason", "score"],
        property_ordering=["reason", "score"],   # reason first, so the score follows from it
    )
    string_list = types.Schema(type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING))
    fields = ["main_ideas", "unsupported_claims", *CRITERIA]   # Steps 1 and 2 come before the scores
    return types.Schema(type=types.Type.OBJECT,
                        properties={"main_ideas": string_list, "unsupported_claims": string_list,
                                    **{c: criterion for c in CRITERIA}},
                        required=fields, property_ordering=fields)


def load_api_key(env_file=config.PROJECT_ROOT / ".env") -> str:
    """GEMINI_API_KEY from the environment, or from the project's .env file."""
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            key, _, value = line.strip().partition("=")
            if key.strip() == "GEMINI_API_KEY":
                return value.strip().strip('"').strip("'")
    raise RuntimeError("GEMINI_API_KEY not found: add it to .env in the project folder")


_CLIENT = None


def _client():
    global _CLIENT
    if _CLIENT is None:
        from google import genai
        _CLIENT = genai.Client(api_key=load_api_key())
    return _CLIENT


def rate_once(transcript: str, summary: str, model: str = JUDGE_MODEL, max_tries: int = 8) -> dict:
    """One rating. Retries with growing waits on rate limits (429) and overload (503)."""
    import json

    from google.genai import errors, types

    cfg = types.GenerateContentConfig(
        system_instruction=JUDGE_SYSTEM, temperature=0.0, seed=config.SEED,
        response_mime_type="application/json", response_schema=_response_schema(),
    )
    prompt = JUDGE_PROMPT.format(transcript=transcript, summary=summary)
    for attempt in range(1, max_tries + 1):
        try:
            r = _client().models.generate_content(model=model, contents=prompt, config=cfg)
            data = json.loads(r.text)
            return {
                "scores": {c: int(data[c]["score"]) for c in CRITERIA},
                "reasons": {c: data[c]["reason"] for c in CRITERIA},
                "main_ideas": data["main_ideas"],
                "unsupported_claims": data["unsupported_claims"],
                "model_version": r.model_version,
                "prompt_tokens": r.usage_metadata.prompt_token_count,
                "output_tokens": r.usage_metadata.candidates_token_count,
                "thinking_tokens": r.usage_metadata.thoughts_token_count or 0,
            }
        except errors.APIError as e:
            if e.code not in (429, 500, 503) or attempt == max_tries:
                raise
            wait = min(300, 15 * 2 ** (attempt - 1))   # 15 s, 30 s, 60 s, ... up to 5 min
            print(f"    judge: {e.code} on try {attempt}, waiting {wait} s", flush=True)
            time.sleep(wait)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
            if attempt == max_tries:
                raise RuntimeError(f"judge returned unusable output: {e}") from e
            print(f"    judge: unusable output on try {attempt} ({e}), retrying", flush=True)


def rate(transcript: str, summary: str, repeats: int = JUDGE_REPEATS, model: str = JUDGE_MODEL) -> dict:
    """Rate a summary `repeats` times and average the scores per criterion."""
    runs = [rate_once(transcript, summary, model) for _ in range(repeats)]
    mean = {c: sum(r["scores"][c] for r in runs) / repeats for c in CRITERIA}
    return {"judge_model": model, "runs": runs, "mean": mean,
            "overall": round(sum(mean.values()) / len(CRITERIA), 3)}
