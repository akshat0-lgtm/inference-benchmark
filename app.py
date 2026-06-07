"""
Inference Arena (cloud) — two tabs:
  1. gpt-oss-120b across serverless providers
  2. Llama 3.1 8B: dedicated deployments (Simplismart, Baseten) vs serverless (Groq)

Run locally:  streamlit run app.py
Deploy:       Streamlit Community Cloud (keys go in the app's Secrets; see README)
"""

from __future__ import annotations

import os
import streamlit as st

# 1) local dev: load .env if present
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:  # noqa: BLE001
    pass

# 2) deployed: bridge Streamlit Secrets -> env (so os.getenv works everywhere)
try:
    for _k, _v in st.secrets.items():
        os.environ.setdefault(_k, str(_v))
except Exception:  # noqa: BLE001
    pass

# 3) only now import modules that read env at import time
import pandas as pd  # noqa: E402
from config import (MODEL_SETS, OPTIMIZATION_NOTES, DEFAULT_PROMPTS, ModelSet)  # noqa: E402
from benchmark import run_benchmark, run_benchmark_multi, save_run  # noqa: E402
from evaluator import evaluate, judge_available  # noqa: E402

st.set_page_config(page_title="Inference Arena", layout="wide")


def _fmt(x, n=3):
    return f"{x:.{n}f}" if isinstance(x, (int, float)) else "—"


@st.cache_data(show_spinner=False)
def _logo_bytes(domain: str, logo_url: str = ""):
    import requests
    candidates = []
    if logo_url:
        candidates.append(logo_url)
    if domain:
        candidates += [
            f"https://logo.clearbit.com/{domain}",
            f"https://www.google.com/s2/favicons?domain={domain}&sz=128",
            f"https://icons.duckduckgo.com/ip3/{domain}.ico",
        ]
    for url in candidates:
        try:
            r = requests.get(url, timeout=4)
            if r.status_code == 200 and r.content and len(r.content) > 100:
                return r.content
        except Exception:  # noqa: BLE001
            continue
    return None


def _big(text: str, size: str = "2.4rem", weight: int = 800):
    st.markdown(f"<div style='font-size:{size};font-weight:{weight};"
                f"line-height:1.15;margin:2px 0 4px 0'>{text}</div>",
                unsafe_allow_html=True)


def render_set(ms: ModelSet):
    """Render one model-set tab. All widget/session keys namespaced by ms.key."""
    k = ms.key
    notes_for = {p.label: OPTIMIZATION_NOTES.get(p.key, "") for p in ms.providers}
    domains = {p.label: p.domain for p in ms.providers}
    logo_urls = {p.label: p.logo_url for p in ms.providers}

    st.caption(ms.note)

    left, right = st.columns([3, 1])
    with left:
        def _apply_preset(set_key=k):
            choice = st.session_state[f"{set_key}_preset"]
            if choice != "— custom —":
                st.session_state[f"{set_key}_prompt"] = DEFAULT_PROMPTS[choice]

        st.selectbox("Preset prompt (optional)",
                     ["— custom —"] + list(DEFAULT_PROMPTS.keys()),
                     key=f"{k}_preset", on_change=_apply_preset)
        prompt = st.text_area("Prompt", height=130, key=f"{k}_prompt",
                              placeholder="Prompt to run on every selected provider…")
        system = st.text_input("System prompt (optional)", value="", key=f"{k}_system")
    with right:
        max_tokens = st.number_input("Max tokens", 16, 8192, 1024, step=64, key=f"{k}_mt")
        temperature = st.slider("Temperature", 0.0, 1.5, 0.2, 0.1, key=f"{k}_temp")
        timeout = st.number_input("Timeout (s)", 5, 180, 60, step=5, key=f"{k}_to")
        cold_thr = st.number_input("Cold-start TTFT flag (s)", 1, 60, 5, step=1, key=f"{k}_cold")
        n_runs = st.number_input("Runs per provider", 1, 50, 1, step=1, key=f"{k}_n",
                                 help="1 = single response; >1 = aggregate mean/p95 across N runs")
        do_eval = st.checkbox("Run LLM-as-judge eval", value=False, key=f"{k}_eval",
                              disabled=not judge_available(),
                              help="Set GEMINI_API_KEY or OPENAI_API_KEY"
                              if not judge_available() else "Scores each response 1-10")

    st.markdown("### Providers")
    cols = st.columns(len(ms.providers))
    selected = []
    for col, p in zip(cols, ms.providers):
        with col:
            ready = p.ready()
            logo = _logo_bytes(p.domain, p.logo_url)
            if logo:
                st.image(logo, width=34)
            _big(p.label, size="1.5rem", weight=700)
            if p.note:
                st.caption(f"_{p.note}_")
            checked = st.checkbox("select", value=p.enabled and ready,
                                  key=f"{k}_chk_{p.key}", disabled=not ready,
                                  label_visibility="collapsed",
                                  help=None if ready else "Not configured (set its base URL + key)")
            st.caption(f"`{p.model}`")
            if checked and ready:
                selected.append(p)

    run = st.button("▶ Run on selected providers", type="primary", key=f"{k}_run",
                    disabled=not (prompt.strip() and selected))

    if run:
        n = int(n_runs)
        with st.spinner(f"Running {len(selected)} providers × {n} run(s) in parallel…"):
            if n == 1:
                results = run_benchmark(
                    cfgs=selected, prompt=prompt, system=system or None,
                    max_tokens=int(max_tokens), temperature=float(temperature),
                    timeout=float(timeout), cold_start_threshold_s=float(cold_thr),
                    extra_body=ms.extra_body)
                if do_eval:
                    with st.spinner("Scoring with LLM-as-judge…"):
                        evaluate(prompt, results)
            else:
                results = run_benchmark_multi(
                    cfgs=selected, prompt=prompt, n_runs=n, system=system or None,
                    max_tokens=int(max_tokens), temperature=float(temperature),
                    timeout=float(timeout), cold_start_threshold_s=float(cold_thr),
                    extra_body=ms.extra_body)
            save_run(prompt, results)
        st.session_state[f"{k}_results"] = results
        st.session_state[f"{k}_multi"] = n > 1

    results = st.session_state.get(f"{k}_results")
    multi = st.session_state.get(f"{k}_multi", False)
    if not results:
        return

    st.divider()
    st.subheader("Responses")
    rcols = st.columns(len(results))

    if multi:
        for col, r in zip(rcols, results):
            with col:
                logo = _logo_bytes(domains.get(r.provider, ""), logo_urls.get(r.provider, ""))
                if logo:
                    st.image(logo, width=40)
                _big(r.provider)
                st.caption(f"{r.n_success}/{r.n_runs} runs OK ({r.success_rate*100:.0f}%)")
                if r.sample_response and not r.sample_response.startswith("error:"):
                    with st.expander("Sample response"):
                        st.text(r.sample_response[:1000])
                elif r.sample_response.startswith("error:"):
                    st.error(r.sample_response)
                m1, m2 = st.columns(2)
                m1.metric("TTFT mean (s)", _fmt(r.mean_ttft))
                m2.metric("TPS mean", _fmt(r.mean_tps, 1))
                m3, m4 = st.columns(2)
                m3.metric("TTFT p95 (s)", _fmt(r.p95_ttft))
                m4.metric("TPS p5", _fmt(r.p5_tps, 1))
                st.caption(f"TTFT p50: {_fmt(r.p50_ttft)} s · Total mean: {_fmt(r.mean_total)} s")
                with st.expander("Optimization techniques", expanded=True):
                    st.text_area("notes", value=notes_for.get(r.provider, ""), height=110,
                                 key=f"{k}_opt_{r.provider}", label_visibility="collapsed")
        st.divider()
        st.subheader("Summary")
        ok = [r for r in results if r.n_success > 0]
        if ok:
            c1, c2, c3 = st.columns(3)
            bt = min(ok, key=lambda r: r.mean_ttft or 1e9)
            bp = max(ok, key=lambda r: r.mean_tps or -1)
            bs = max(ok, key=lambda r: r.success_rate)
            c1.metric("Lowest TTFT mean", bt.provider, _fmt(bt.mean_ttft) + " s")
            c2.metric("Highest TPS mean", bp.provider, _fmt(bp.mean_tps, 1))
            c3.metric("Best success rate", bs.provider, f"{bs.success_rate*100:.0f}%")
            st.dataframe(pd.DataFrame([r.as_row() for r in results]),
                         use_container_width=True, hide_index=True)
    else:
        for col, r in zip(rcols, results):
            with col:
                logo = _logo_bytes(domains.get(r.provider, ""), logo_urls.get(r.provider, ""))
                if logo:
                    st.image(logo, width=40)
                _big(r.provider)
                if not r.success:
                    st.error(f"{r.status}: {r.error}")
                else:
                    if r.cold_start:
                        st.warning("Likely cold start")
                    st.text_area("Response", value=r.response_text, height=200,
                                 key=f"{k}_resp_{r.provider}", label_visibility="collapsed")
                    if r.reasoning_text:
                        with st.expander("Reasoning trace"):
                            st.text(r.reasoning_text[:4000])
                    m1, m2 = st.columns(2)
                    m1.metric("TTFT (s)", _fmt(r.ttft_s))
                    m2.metric("TPS", _fmt(r.tps, 1))
                    m3, m4 = st.columns(2)
                    m3.metric("Total (s)", _fmt(r.total_time_s))
                    m4.metric("Decode (s)", _fmt(r.decode_time_s))
                    tin = r.tokens_in if r.tokens_in is not None else "—"
                    tout = r.tokens_out if r.tokens_out is not None else "—"
                    est = " *(est)*" if r.tokens_estimated else ""
                    st.caption(f"Tokens in/out: {tin} / {tout}{est}")
                    if r.eval_score is not None:
                        st.caption(f"Eval: **{r.eval_score}/10** — {r.eval_reason or ''}")
                    elif r.eval_reason:
                        st.caption(f"Eval: {r.eval_reason}")
                with st.expander("Optimization techniques", expanded=True):
                    st.text_area("notes", value=notes_for.get(r.provider, ""), height=110,
                                 key=f"{k}_opt_{r.provider}", label_visibility="collapsed")
        st.divider()
        st.subheader("Summary")
        ok = [r for r in results if r.success]
        if ok:
            ft = min(ok, key=lambda r: r.ttft_s or 1e9)
            ht = max(ok, key=lambda r: r.tps or -1)
            fto = min(ok, key=lambda r: r.total_time_s or 1e9)
            be = max([r for r in ok if r.eval_score is not None],
                     key=lambda r: r.eval_score, default=None)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Lowest TTFT", ft.provider, _fmt(ft.ttft_s) + " s")
            c2.metric("Highest TPS", ht.provider, _fmt(ht.tps, 1))
            c3.metric("Fastest total", fto.provider, _fmt(fto.total_time_s) + " s")
            c4.metric("Best eval", be.provider if be else "—",
                      f"{be.eval_score}/10" if be else "run eval")
            st.dataframe(pd.DataFrame([r.as_row() for r in results]),
                         use_container_width=True, hide_index=True)
        else:
            st.error("No successful responses to summarize.")


st.title("⚡ Inference Arena")
st.caption("Same model, many providers, one prompt — head to head. "
           "Client-side measurement (incl. network) — the cross-provider view a "
           "single platform dashboard can't give you.")

tabs = st.tabs([ms.label for ms in MODEL_SETS])
for tab, ms in zip(tabs, MODEL_SETS):
    with tab:
        render_set(ms)
