"""
Config for the cloud demo — two tabs (model sets):

  Tab 1  "gpt-oss-120b"     : serverless APIs across providers
  Tab 2  "Llama 3.1 8B"     : DEDICATED deployments (Simplismart, Baseten) vs
                              a serverless foil (Groq) — deployment-vs-deployment

Each provider pins the model string AS THAT PROVIDER NAMES IT (these differ and
drift — verify against each catalogue). Built to deploy: no local/Ollama.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ProviderConfig:
    key: str
    label: str
    base_url: str
    api_key_env: str
    model: str
    domain: str = ""
    enabled: bool = True
    logo_url: str = ""          # direct logo URL override (skips domain lookup)
    note: str = ""              # short tag under the label (e.g. "dedicated · H100")
    headers: dict = field(default_factory=dict)   # extra HTTP headers (e.g. Simplismart 'id')

    def resolve_key(self) -> str:
        return os.getenv(self.api_key_env, "") if self.api_key_env else ""

    def ready(self) -> bool:
        if not self.base_url or "<placeholder>" in self.base_url or "<your-" in self.base_url:
            return False
        return bool(self.resolve_key())


@dataclass
class ModelSet:
    key: str
    label: str
    providers: list[ProviderConfig]
    extra_body: dict = field(default_factory=dict)
    note: str = ""


# --------------------------------------------------------------------------- #
# Model sets
# --------------------------------------------------------------------------- #
MODEL_SETS: list[ModelSet] = [
    ModelSet(
        key="oss120b",
        label="gpt-oss-120b",
        note="Serverless APIs, same model, one prompt — head to head. Reasoning "
             "model: tokens_out includes reasoning tokens; keep max tokens >= 1024.",
        extra_body={},  # e.g. {"reasoning_effort": "low"}
        providers=[
            ProviderConfig("groq", "Groq (LPU)", "https://api.groq.com/openai/v1",
                           "GROQ_API_KEY",
                           os.getenv("GROQ_OSS_MODEL", "openai/gpt-oss-120b"),
                           domain="groq.com", note="serverless"),
            ProviderConfig("fireworks", "Fireworks", "https://api.fireworks.ai/inference/v1",
                           "FIREWORKS_API_KEY",
                           os.getenv("FIREWORKS_OSS_MODEL", "accounts/fireworks/models/gpt-oss-120b"),
                           domain="fireworks.ai", note="serverless",
                           logo_url="https://storage.googleapis.com/fireworks-public/image_assets/fireworks-ai-wordmark-color-dark.png"),
            ProviderConfig("cerebras", "Cerebras (WSE)", "https://api.cerebras.ai/v1",
                           "CEREBRAS_API_KEY",
                           os.getenv("CEREBRAS_OSS_MODEL", "gpt-oss-120b"),
                           domain="cerebras.ai", note="serverless"),
            ProviderConfig("simplismart", "Simplismart",
                           os.getenv("SIMPLISMART_BASE_URL", "<placeholder>"),
                           "SIMPLISMART_API_KEY",
                           os.getenv("SIMPLISMART_OSS_MODEL", "openai/gpt-oss-120b"),
                           domain="simplismart.ai", note="marketplace"),
            ProviderConfig("together", "Together AI", "https://api.together.xyz/v1",
                           "TOGETHER_API_KEY",
                           os.getenv("TOGETHER_OSS_MODEL", "openai/gpt-oss-120b"),
                           domain="together.ai", note="serverless"),
        ],
    ),

    ModelSet(
        key="llama8b",
        label="Llama 3.1 8B · Dedicated",
        note="Deployment vs deployment: dedicated endpoints (Simplismart H100, "
             "Baseten) vs a serverless foil (Groq). Same model, same prompt. "
             "Dedicated = no cold starts when warm, predictable tail latency.",
        extra_body={},
        providers=[
            ProviderConfig("simplismart_ded", "Simplismart",
                           os.getenv("SIMPLISMART_LLAMA_BASE_URL", "<placeholder>"),
                           "SIMPLISMART_LLAMA_API_KEY",
                           os.getenv("SIMPLISMART_LLAMA_MODEL", "meta-llama/Llama-3.1-8B-Instruct"),
                           domain="simplismart.ai", note="dedicated · H100 · India",
                           headers=({"id": os.getenv("SIMPLISMART_LLAMA_ID")}
                                    if os.getenv("SIMPLISMART_LLAMA_ID") else {})),
            ProviderConfig("baseten_ded", "Baseten",
                           os.getenv("BASETEN_LLAMA_BASE_URL", "<placeholder>"),
                           "BASETEN_LLAMA_API_KEY",
                           os.getenv("BASETEN_LLAMA_MODEL", "meta-llama/Llama-3.1-8B-Instruct"),
                           domain="baseten.co", note="dedicated"),
            ProviderConfig("groq_llama", "Groq (LPU)", "https://api.groq.com/openai/v1",
                           "GROQ_API_KEY",
                           os.getenv("GROQ_LLAMA_MODEL", "llama-3.1-8b-instant"),
                           domain="groq.com", note="serverless"),
        ],
    ),
]


def get_model_set(key: str) -> ModelSet:
    for ms in MODEL_SETS:
        if ms.key == key:
            return ms
    raise KeyError(key)


# Optimization-technique notes — keyed by provider key, shared across tabs.
OPTIMIZATION_NOTES: dict[str, str] = {
    "groq": "LPU architecture — model weights in on-chip SRAM, no HBM bottleneck. Deterministic dataflow gives consistent low TTFT.",
    "cerebras": "Wafer-Scale Engine (WSE) — entire model on one chip, weights in SRAM, no inter-chip comms. Up to 3,000 TPS on gpt-oss-120b. Trade-off: high throughput but cold-start TTFT on serverless.",
    "fireworks": "FireAttention custom CUDA kernels optimised for MoE sparse routing. gpt-oss has 128 experts, 4 active per token. Serverless 2.0 for reliability control.",
    "simplismart": "vLLM on H100 GPUs. gpt-oss-120b uses MXFP4 pre-quantization for memory efficiency. India-hosted (ss-in region) reduces latency from Bangalore.",
    "simplismart_ded": "Dedicated H100 endpoint, min=max=1 pod, scale-to-zero enabled. vLLM serving with MXFP4 quantized weights. India region (ss-in).",
    "groq_llama": "LPU architecture — same as gpt-oss tab. Serverless foil for dedicated comparison.",
    "together": "Together Inference Engine with FlashAttention and custom kernels for MoE models.",
    "baseten": "Truss-based serving (Baseten Engine). NOTE: deployment failed — stuck in Briton engine startup loop for 3.5hrs.",
}

DEFAULT_PROMPTS: dict[str, str] = {
    "reasoning_checkable": (
        "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than "
        "the ball. How much does the ball cost? Answer with just the amount."
    ),
    "short_factual": "What is the capital of France? Answer in one word.",
    "long_generation": (
        "Explain how a transformer language model works, covering tokenization, "
        "attention, and the prefill vs decode phases. Be thorough."
    ),
}
