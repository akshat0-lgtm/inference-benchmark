"""
Provider abstraction + per-request metrics capture.

Almost every provider here (Groq, Fireworks, Cerebras, Together, Ollama,
Simplismart, Baseten) speaks the OpenAI chat-completions wire format, so a
single streaming implementation covers all of them. Only base_url, api_key and
model change. SageMaker is the exception (boto3) and lives in its own module.

Reasoning models (e.g. gpt-oss-120b): providers stream "thinking" tokens in a
separate delta field (delta.reasoning / delta.reasoning_content) BEFORE the
final answer. We start the TTFT clock on the first token of EITHER stream, so
TTFT reflects true time-to-first-token, not time-to-first-final-answer-token
(which would otherwise absorb the whole reasoning phase).

Metric definitions (state these precisely in the report):
  - ttft_s        : wall-clock to the first streamed token (reasoning OR
                    content). Closest API-observable proxy for prefill latency;
                    also includes network RTT + queueing.
  - total_time_s  : request send -> last token.
  - decode_time_s : total_time - ttft (generation phase).
  - prefill_time_s: reported == ttft (approx; no provider exposes the true split).
  - tps           : DECODE throughput = tokens_out / decode_time_s. For reasoning
                    models tokens_out includes reasoning tokens (per usage block).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

from openai import OpenAI


@dataclass
class RunResult:
    provider: str
    model: str
    success: bool

    response_text: str = ""
    reasoning_text: str = ""        # captured for reasoning models; may be ""

    # latency
    ttft_s: Optional[float] = None
    total_time_s: Optional[float] = None
    prefill_time_s: Optional[float] = None
    decode_time_s: Optional[float] = None

    # tokens
    tokens_in: Optional[int] = None
    tokens_out: Optional[int] = None
    tps: Optional[float] = None
    tokens_estimated: bool = False

    # health
    cold_start: bool = False
    error: Optional[str] = None
    status: str = "ok"              # ok | timeout | http_error | empty | error

    # eval (filled by evaluator.py)
    eval_score: Optional[float] = None
    eval_reason: Optional[str] = None

    n_chunks: int = 0

    def as_row(self) -> dict:
        return {
            "Provider": self.provider,
            "Model": self.model,
            "OK": self.success,
            "TTFT (s)": _r(self.ttft_s),
            "Total (s)": _r(self.total_time_s),
            "Decode (s)": _r(self.decode_time_s),
            "TPS": _r(self.tps),
            "Tok in": self.tokens_in,
            "Tok out": self.tokens_out,
            "Eval": self.eval_score,
            "Cold start": self.cold_start,
            "Status": self.status,
        }


def _r(x: Optional[float], n: int = 3):
    return round(x, n) if isinstance(x, (int, float)) else x


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, round(len(text.split()) / 0.75))


class OpenAICompatProvider:
    """One instance == one provider endpoint."""

    def __init__(self, name: str, base_url: str, api_key: str, model: str,
                 default_headers: Optional[dict] = None):
        self.name = name
        self.model = model
        self.client = OpenAI(base_url=base_url, api_key=api_key or "not-needed",
                             default_headers=default_headers or None)

    def run(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.2,
        timeout: float = 30.0,
        cold_start_threshold_s: float = 5.0,
        extra_body: Optional[dict] = None,
    ) -> RunResult:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        res = RunResult(provider=self.name, model=self.model, success=False)

        t0 = time.perf_counter()
        t_first: Optional[float] = None
        content_chunks: list[str] = []
        reasoning_chunks: list[str] = []
        usage = None

        try:
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                stream=True,
                stream_options={"include_usage": True},
                timeout=timeout,
                extra_body=extra_body or {},   # e.g. {"reasoning_effort": "low"}
            )

            for chunk in stream:
                res.n_chunks += 1
                if getattr(chunk, "usage", None):
                    usage = chunk.usage
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta

                # reasoning stream (gpt-oss et al.) — field name varies
                rpiece = getattr(delta, "reasoning", None) or getattr(
                    delta, "reasoning_content", None
                )
                cpiece = getattr(delta, "content", None)

                if rpiece:
                    if t_first is None:
                        t_first = time.perf_counter()
                    reasoning_chunks.append(rpiece)
                if cpiece:
                    if t_first is None:
                        t_first = time.perf_counter()
                    content_chunks.append(cpiece)

            t_end = time.perf_counter()

        except Exception as e:  # noqa: BLE001
            return _classify_error(res, e)

        content = "".join(content_chunks)
        reasoning = "".join(reasoning_chunks)

        if not content.strip() and not reasoning.strip():
            res.status = "empty"
            res.error = "200 response but no content returned"
            res.total_time_s = time.perf_counter() - t0
            return res

        res.success = True
        res.status = "ok"
        res.reasoning_text = reasoning
        # if a reasoning model spent its whole budget thinking, flag it
        res.response_text = content if content.strip() else "[no final answer emitted — raise max tokens]"

        res.total_time_s = t_end - t0
        if t_first is not None:
            res.ttft_s = t_first - t0
            res.prefill_time_s = res.ttft_s
            res.decode_time_s = max(t_end - t_first, 1e-6)
        else:
            res.decode_time_s = res.total_time_s

        if usage is not None:
            res.tokens_in = getattr(usage, "prompt_tokens", None)
            res.tokens_out = getattr(usage, "completion_tokens", None)
        if res.tokens_out is None:
            res.tokens_out = _estimate_tokens(content + reasoning)
            res.tokens_in = _estimate_tokens(prompt + (system or ""))
            res.tokens_estimated = True

        if res.tokens_out and res.decode_time_s:
            res.tps = res.tokens_out / res.decode_time_s

        if res.ttft_s and res.ttft_s > cold_start_threshold_s:
            res.cold_start = True

        return res


def _classify_error(res: RunResult, e: Exception) -> RunResult:
    msg = str(e)
    low = msg.lower()
    if "timeout" in low or "timed out" in low:
        res.status = "timeout"
    elif any(c in msg for c in ("401", "403", "404", "429", "500", "502", "503")):
        res.status = "http_error"
    else:
        res.status = "error"
    res.error = msg[:400]
    return res
