"""Orchestration: fire all selected providers concurrently, return RunResults."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from typing import Optional

from config import ProviderConfig
from providers.base import OpenAICompatProvider, RunResult


def run_one(cfg, prompt, system, max_tokens, temperature, timeout,
            cold_start_threshold_s, extra_body) -> RunResult:
    if not cfg.ready():
        return RunResult(provider=cfg.label, model=cfg.model, success=False,
                         status="error",
                         error="missing API key / endpoint not configured")
    provider = OpenAICompatProvider(
        name=cfg.label, base_url=cfg.base_url,
        api_key=cfg.resolve_key(), model=cfg.model,
        default_headers=getattr(cfg, "headers", None) or None,
    )
    return provider.run(
        prompt=prompt, system=system, max_tokens=max_tokens,
        temperature=temperature, timeout=timeout,
        cold_start_threshold_s=cold_start_threshold_s, extra_body=extra_body,
    )


def run_benchmark(
    cfgs: list[ProviderConfig],
    prompt: str,
    system: Optional[str] = None,
    max_tokens: int = 1024,
    temperature: float = 0.2,
    timeout: float = 60.0,
    cold_start_threshold_s: float = 5.0,
    extra_body: Optional[dict] = None,
) -> list[RunResult]:
    results: dict[int, RunResult] = {}
    with ThreadPoolExecutor(max_workers=max(1, len(cfgs))) as pool:
        futures = {
            pool.submit(run_one, cfg, prompt, system, max_tokens, temperature,
                        timeout, cold_start_threshold_s, extra_body or {}): i
            for i, cfg in enumerate(cfgs)
        }
        for fut in as_completed(futures):
            i = futures[fut]
            try:
                results[i] = fut.result()
            except Exception as e:  # noqa: BLE001
                cfg = cfgs[i]
                results[i] = RunResult(provider=cfg.label, model=cfg.model,
                                       success=False, status="error",
                                       error=str(e)[:400])
    return [results[i] for i in range(len(cfgs))]


def save_run(prompt: str, results: list[RunResult], path: str = "results") -> str:
    try:
        os.makedirs(path, exist_ok=True)
        fname = os.path.join(path, f"run_{int(time.time())}.json")
        with open(fname, "w") as f:
            json.dump({"prompt": prompt, "results": [asdict(r) for r in results]},
                      f, indent=2)
        return fname
    except Exception:  # noqa: BLE001 - deployed envs may be read-only; non-fatal
        return ""


# --------------------------------------------------------------------------- #
# Multi-run aggregation
# --------------------------------------------------------------------------- #
from dataclasses import dataclass  # noqa: E402 (already imported above via std)
import statistics


@dataclass
class AggregatedResult:
    provider: str
    model: str
    n_runs: int
    n_success: int

    # latency (seconds)
    mean_ttft: Optional[float] = None
    p50_ttft: Optional[float] = None
    p95_ttft: Optional[float] = None

    mean_total: Optional[float] = None

    # decode throughput (tokens/s)
    mean_tps: Optional[float] = None
    p95_tps: Optional[float] = None        # p95 = high end (fast is good)
    p5_tps: Optional[float] = None         # p5  = slow tail

    mean_tokens_out: Optional[float] = None

    success_rate: float = 0.0
    sample_response: str = ""              # first successful response text

    def as_row(self) -> dict:
        return {
            "Provider": self.provider,
            "n": self.n_runs,
            "OK": self.n_success,
            "Success %": f"{self.success_rate*100:.0f}%",
            "TTFT mean (s)": _r(self.mean_ttft),
            "TTFT p50 (s)": _r(self.p50_ttft),
            "TTFT p95 (s)": _r(self.p95_ttft),
            "TPS mean": _r(self.mean_tps, 1),
            "TPS p5": _r(self.p5_tps, 1),
            "Total mean (s)": _r(self.mean_total),
        }


def _r(x, n=3):
    return round(x, n) if isinstance(x, (int, float)) else x


def _pct(data: list[float], p: float) -> float:
    """Return the p-th percentile (0-100) of data."""
    if not data:
        return 0.0
    data = sorted(data)
    idx = (p / 100) * (len(data) - 1)
    lo, hi = int(idx), min(int(idx) + 1, len(data) - 1)
    return data[lo] + (data[hi] - data[lo]) * (idx - lo)


def aggregate(results: list[RunResult]) -> AggregatedResult:
    ok = [r for r in results if r.success]
    agg = AggregatedResult(
        provider=results[0].provider,
        model=results[0].model,
        n_runs=len(results),
        n_success=len(ok),
        success_rate=len(ok) / len(results) if results else 0.0,
        sample_response=next((r.response_text for r in ok), ""),
    )
    if not ok:
        return agg

    ttfts = [r.ttft_s for r in ok if r.ttft_s is not None]
    totals = [r.total_time_s for r in ok if r.total_time_s is not None]
    tpss = [r.tps for r in ok if r.tps is not None]
    toks = [r.tokens_out for r in ok if r.tokens_out is not None]

    if ttfts:
        agg.mean_ttft = statistics.mean(ttfts)
        agg.p50_ttft = _pct(ttfts, 50)
        agg.p95_ttft = _pct(ttfts, 95)
    if totals:
        agg.mean_total = statistics.mean(totals)
    if tpss:
        agg.mean_tps = statistics.mean(tpss)
        agg.p95_tps = _pct(tpss, 95)
        agg.p5_tps = _pct(tpss, 5)
    if toks:
        agg.mean_tokens_out = statistics.mean(toks)

    return agg


def run_benchmark_multi(
    cfgs: list[ProviderConfig],
    prompt: str,
    n_runs: int = 1,
    system: Optional[str] = None,
    max_tokens: int = 1024,
    temperature: float = 0.2,
    timeout: float = 60.0,
    cold_start_threshold_s: float = 5.0,
    extra_body: Optional[dict] = None,
) -> list[AggregatedResult]:
    """Run each provider n_runs times sequentially (avoids self-queueing), all
    providers in parallel with each other. Returns aggregated stats per provider."""

    def _run_provider(cfg: ProviderConfig) -> AggregatedResult:
        runs = []
        for _ in range(n_runs):
            runs.append(run_one(cfg, prompt, system, max_tokens, temperature,
                                timeout, cold_start_threshold_s, extra_body or {}))
        return aggregate(runs)

    results: dict[int, AggregatedResult] = {}
    with ThreadPoolExecutor(max_workers=max(1, len(cfgs))) as pool:
        futures = {pool.submit(_run_provider, cfg): i for i, cfg in enumerate(cfgs)}
        for fut in as_completed(futures):
            i = futures[fut]
            try:
                results[i] = fut.result()
            except Exception as e:  # noqa: BLE001
                cfg = cfgs[i]
                results[i] = AggregatedResult(provider=cfg.label, model=cfg.model,
                                              n_runs=n_runs, n_success=0, success_rate=0.0,
                                              sample_response=f"error: {str(e)[:200]}")
    return [results[i] for i in range(len(cfgs))]
