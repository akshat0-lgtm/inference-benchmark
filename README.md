# Inference Arena (cloud)

Benchmark **gpt-oss-120b** across cloud inference providers — Groq, Fireworks,
Cerebras, Simplismart, Baseten, Together — from one prompt, side by side.
Captures TTFT, total/decode time, decode throughput (TPS), tokens in/out,
cold-start flag, errors, and an optional LLM-as-judge quality score.

No local/Ollama dependency — this version is built to deploy.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # fill in keys
streamlit run app.py
```

## Deploy (Streamlit Community Cloud — free)

1. Push this folder to a GitHub repo (`.env` and `secrets.toml` are gitignored —
   keys never get committed).
2. Go to share.streamlit.io → New app → pick the repo, branch, and `app.py`.
3. In the app's **Settings → Secrets**, paste your keys in TOML form (see
   `.streamlit/secrets.toml.example`). The app bridges Streamlit Secrets into
   environment variables automatically, so no code change is needed.
4. Deploy. Share the URL.

## Notes

- **Simplismart base URL**: their example used the bare root
  `https://api.simplismart.live` (no `/v1`). If you get a 404 with `/v1`, drop it.
- **gpt-oss-120b is a reasoning model**: `tokens_out` includes reasoning tokens,
  so keep max tokens ≥ 1024 or it may think without emitting a final answer.
  TTFT is timed from the first token of *either* the reasoning or answer stream.
- **Metrics**: TTFT ≈ prefill (also includes network RTT + queue);
  decode = total − TTFT; TPS = tokens_out / decode.
- **Eval**: set `GEMINI_API_KEY` (default model `gemini-2.5-flash`) or
  `OPENAI_API_KEY`. Judge errors are shown in the response box, not swallowed.
- **Logos** load at runtime with a fallback chain (brand logo → favicon); a
  missing logo just shows the name and never breaks the page.

## Edit surface

`config.py` — `PROVIDERS` (add/remove, fix model strings), `EXTRA_BODY`
(e.g. `{"reasoning_effort": "low"}`), `OPTIMIZATION_NOTES`, `DEFAULT_PROMPTS`.
