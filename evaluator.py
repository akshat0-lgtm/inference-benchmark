"""
LLM-as-judge layer. Scores each response 1-10.

Uses whichever key is present, in order:
  1. GEMINI_API_KEY  -> Google Gemini (default gemini-2.5-flash)
  2. OPENAI_API_KEY  -> OpenAI (default gpt-4o-mini)

Errors are returned in eval_reason (not swallowed) so the UI shows WHY a judge
call failed instead of silently showing no score. No key => silent no-op.
"""

from __future__ import annotations

import json
import os
from typing import Optional

from providers.base import RunResult

_SYSTEM = (
    "You are a strict evaluator of LLM answer quality. Judge correctness, "
    "completeness, and clarity for the given prompt. Respond ONLY with a JSON "
    'object: {"score": <integer 1-10>, "reason": "<one short sentence>"}. '
    "No markdown, no extra text."
)
_USER_TMPL = "PROMPT:\n{prompt}\n\nMODEL RESPONSE:\n{response}"


def _parse(text: str) -> tuple[Optional[float], Optional[str]]:
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    data = json.loads(text)
    return float(data["score"]), str(data.get("reason", ""))[:200]


def _judge_gemini(prompt: str, response: str) -> tuple[Optional[float], Optional[str]]:
    from google import genai  # new unified SDK (google-genai)
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    r = client.models.generate_content(
        model=os.getenv("JUDGE_MODEL", "gemini-2.5-flash"),
        contents=_SYSTEM + "\n\n" + _USER_TMPL.format(prompt=prompt, response=response),
    )
    return _parse(r.text)


def _judge_openai(prompt: str, response: str) -> tuple[Optional[float], Optional[str]]:
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    r = client.chat.completions.create(
        model=os.getenv("JUDGE_MODEL", "gpt-4o-mini"),
        messages=[
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": _USER_TMPL.format(prompt=prompt, response=response)},
        ],
        max_tokens=200,
    )
    return _parse(r.choices[0].message.content)


def _judge(prompt: str, response: str) -> tuple[Optional[float], Optional[str]]:
    try:
        if os.getenv("GEMINI_API_KEY"):
            return _judge_gemini(prompt, response)
        if os.getenv("OPENAI_API_KEY"):
            return _judge_openai(prompt, response)
    except Exception as e:  # noqa: BLE001 - surface, don't swallow
        return None, f"judge error: {str(e)[:160]}"
    return None, None


def evaluate(prompt: str, results: list[RunResult]) -> list[RunResult]:
    for r in results:
        if r.success and r.response_text:
            r.eval_score, r.eval_reason = _judge(prompt, r.response_text)
    return results


def judge_available() -> bool:
    return any(os.getenv(k) for k in ("GEMINI_API_KEY", "OPENAI_API_KEY"))
