"""Interactive Streamlit dashboard for MT-Audit (English -> French NMT Evaluation)."""

from __future__ import annotations

import html
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sacrebleu.metrics import BLEU, CHRF

from src.config import GITHUB_REPO_URL, load_settings

SETTINGS = load_settings()
OUTPUTS_DIR = SETTINGS.output_dir
METRICS_PATH = SETTINGS.metrics_path
ERROR_CANDIDATES_PATH = SETTINGS.error_candidates_csv_path
TRANSLATIONS_PATH = SETTINGS.translations_path

MODEL1_NAME = SETTINGS.model1_name
MODEL2_NAME = SETTINGS.model2_name

LIVE_EXAMPLES: dict[str, tuple[str, str]] = {
    "Google Subjunctive (row 82370)": (
        "Ukraine: “If Google Were a State-Owned Company…”",
        "Ukraine : “Si Google était une entreprise publique…”",
    ),
    "Myanmar Political Terms (row 182007)": (
        "Prof Kanbawza Win warns global leaders not be deceived by the so-called democratic reforms in Myanmar: “The West should not be carried away by some cosmetic reforms and that Burma's long-ruling military still wields enormous power despite a veneer of democracy provided by the sham elections with a dubious constitution.”",
        "Le Professeur Kanbawza Win avertit les dirigeants du monde qu'ils ne doivent pas être trompés par les soi-disant réformes démocratiques en Birmanie : “L'Occident ne doit pas se laisser leurrer par des réformes purement cosmétiques et les militaires, à la tête de la Birmanie depuis longtemps, qui exercent toujours un pouvoir énorme; et ce en dépit d'un vernis de démocratie né d'un simulacre d'élections et d'une constitution douteuse.  “",
    ),
    "Curly Apostrophe Effect (row 49117)": (
        "Rambler has to confess he was not expecting Malawians to vote on merit.",
        "Rambler doit confesser qu'il ne s'attendait pas à ce que les Malawiens votent suivant le mérite.",
    ),
}

st.set_page_config(
    page_title="MT-Audit | EN→FR Machine Translation Evaluation",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_custom_css() -> None:
    """Inject modern dark-slate Vercel/Linear/W&B styling for the dashboard."""
    st.markdown(
        """
        <style>
        /* Layout rhythm & typography */
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1380px;
        }
        [data-testid="stSidebar"] {
            background-color: #0F172A;
            border-right: 1px solid #1E293B;
        }
        [data-testid="stSidebar"] .block-container {
            padding-top: 1.25rem;
        }
        hr {
            border-color: #1E293B;
            margin: 1.15rem 0;
        }

        /* Hero Header */
        .mt-hero {
            background: linear-gradient(135deg, rgba(30, 27, 75, 0.78) 0%, rgba(17, 24, 39, 0.96) 55%, rgba(15, 23, 42, 0.98) 100%);
            border: 1px solid #334155;
            border-radius: 14px;
            padding: 1.35rem 1.7rem;
            margin-bottom: 1.25rem;
        }
        .mt-hero-top {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.75rem;
            margin-bottom: 0.5rem;
        }
        .mt-hero-title {
            font-size: 1.85rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            color: #F8FAFC;
            margin: 0;
            line-height: 1.2;
        }
        .mt-hero-subtitle {
            color: #94A3B8;
            font-size: 0.96rem;
            line-height: 1.5;
            margin: 0 0 0.85rem 0;
        }
        .mt-pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            align-items: center;
        }
        .mt-pill {
            display: inline-flex;
            align-items: center;
            padding: 0.22rem 0.65rem;
            border-radius: 9999px;
            font-size: 0.76rem;
            font-weight: 600;
            color: #CBD5E1;
            background-color: #1E293B;
            border: 1px solid #334155;
            font-variant-numeric: tabular-nums;
        }
        .mt-pill-accent {
            color: #C7D2FE;
            background-color: rgba(99, 102, 241, 0.16);
            border-color: rgba(99, 102, 241, 0.45);
        }
        .mt-pill-green {
            color: #A7F3D0;
            background-color: rgba(16, 185, 129, 0.14);
            border-color: rgba(16, 185, 129, 0.4);
        }

        /* KPI Metric Cards */
        div[data-testid="stMetric"] {
            background-color: #1E293B;
            border: 1px solid #334155;
            border-radius: 12px;
            padding: 1rem 1.15rem;
        }
        div[data-testid="stMetricLabel"] > div {
            color: #94A3B8;
            font-size: 0.82rem;
            font-weight: 600;
            letter-spacing: 0.01em;
        }
        div[data-testid="stMetricValue"] > div {
            color: #F8FAFC;
            font-size: 1.75rem;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
            line-height: 1.25;
        }
        div[data-testid="stMetricDelta"] {
            font-size: 0.78rem;
            font-weight: 600;
            font-variant-numeric: tabular-nums;
            margin-top: 0.25rem;
        }

        /* Pill-Styled Tabs */
        .stTabs [data-baseweb="tab-list"] {
            background-color: #111827;
            border: 1px solid #1E293B;
            border-radius: 12px;
            padding: 5px;
            gap: 6px;
            margin-bottom: 1rem;
        }
        .stTabs [data-baseweb="tab"] {
            height: auto;
            padding: 0.55rem 1.15rem;
            border-radius: 9px;
            font-size: 0.94rem;
            font-weight: 600;
            color: #94A3B8;
            background-color: transparent;
            border: 1px solid transparent;
            transition: background-color 0.15s ease, color 0.15s ease, border-color 0.15s ease;
        }
        .stTabs [data-baseweb="tab"]:hover {
            color: #F8FAFC;
            background-color: rgba(30, 41, 59, 0.55);
        }
        .stTabs [aria-selected="true"] {
            color: #F8FAFC !important;
            background-color: #1E293B !important;
            border: 1px solid rgba(99, 102, 241, 0.65) !important;
        }
        .stTabs [data-baseweb="tab-highlight"] {
            display: none;
        }
        .stTabs [data-baseweb="tab-border"] {
            display: none;
        }

        /* Sidebar Compact Cards */
        .sb-brand {
            padding: 0.25rem 0 0.6rem 0;
        }
        .sb-brand-title {
            font-size: 1.25rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 0 0 0.2rem 0;
        }
        .sb-brand-sub {
            font-size: 0.82rem;
            color: #94A3B8;
            margin: 0;
            line-height: 1.4;
        }
        .sb-card {
            background-color: #1E293B;
            border: 1px solid #334155;
            border-radius: 10px;
            padding: 0.8rem 0.9rem;
            margin-bottom: 0.75rem;
        }
        .sb-card-label {
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94A3B8;
            margin-bottom: 0.55rem;
        }
        .sb-model-row {
            padding: 0.45rem 0.55rem;
            border-radius: 8px;
            background-color: #111827;
            border: 1px solid #1E293B;
            margin-bottom: 0.45rem;
        }
        .sb-model-row:last-child {
            margin-bottom: 0;
        }
        .sb-model-role {
            font-size: 0.7rem;
            font-weight: 600;
            color: #94A3B8;
            margin-bottom: 0.1rem;
        }
        .sb-model-role-m2 {
            color: #A5B4FC;
        }
        .sb-model-name {
            font-size: 0.8rem;
            font-weight: 600;
            color: #F8FAFC;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .sb-stat-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 0.45rem;
        }
        .sb-stat-cell {
            background-color: #111827;
            border: 1px solid #1E293B;
            border-radius: 8px;
            padding: 0.45rem 0.55rem;
        }
        .sb-stat-k {
            font-size: 0.68rem;
            color: #94A3B8;
        }
        .sb-stat-v {
            font-size: 0.86rem;
            font-weight: 700;
            color: #F8FAFC;
            font-variant-numeric: tabular-nums;
        }
        .sb-link-list {
            display: flex;
            flex-direction: column;
            gap: 0.35rem;
            font-size: 0.82rem;
            color: #CBD5E1;
        }
        .sb-link-list a {
            color: #818CF8;
            text-decoration: none;
            font-weight: 500;
        }
        .sb-link-list a:hover {
            text-decoration: underline;
        }

        /* Accented Diagnostic Callout */
        .mt-callout {
            background-color: #1E1B4B;
            border: 1px solid rgba(99, 102, 241, 0.38);
            border-left: 4px solid #6366F1;
            border-radius: 10px;
            padding: 0.95rem 1.15rem;
            color: #E2E8F0;
            font-size: 0.88rem;
            line-height: 1.55;
            margin-top: 0.5rem;
        }
        .mt-callout strong {
            color: #F8FAFC;
        }
        .mt-callout code {
            background-color: rgba(15, 23, 42, 0.7);
            color: #C7D2FE;
            padding: 0.1rem 0.35rem;
            border-radius: 4px;
            font-size: 0.82rem;
        }

        /* Side-by-side Translation Cards (Explorer & Live Tabs) */
        .mt-trans-card {
            background-color: #111827;
            border: 1px solid #334155;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.4rem;
        }
        .mt-trans-m1 {
            border-top: 3px solid #64748B;
        }
        .mt-trans-m2 {
            border-top: 3px solid #6366F1;
        }
        .mt-trans-ref {
            background-color: #0F172A;
            border: 1px solid #1E293B;
            border-radius: 10px;
            padding: 0.75rem 0.95rem;
            margin-bottom: 0.65rem;
        }
        .mt-trans-title {
            font-size: 0.75rem;
            font-weight: 700;
            color: #94A3B8;
            margin-bottom: 0.35rem;
        }
        .mt-trans-body {
            font-size: 0.94rem;
            color: #F8FAFC;
            line-height: 1.5;
            word-break: break-word;
        }
        .mt-trans-meta {
            margin-top: 0.55rem;
            font-size: 0.78rem;
            color: #94A3B8;
            font-variant-numeric: tabular-nums;
        }

        /* Expanders & Dataframes */
        div[data-testid="stExpander"] {
            background-color: #111827;
            border: 1px solid #1E293B;
            border-radius: 10px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_metrics(path_str: str = str(METRICS_PATH)) -> dict[str, Any]:
    """Load corpus and bootstrap metrics JSON from disk."""
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"Metrics file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_error_candidates(path_str: str = str(ERROR_CANDIDATES_PATH)) -> pd.DataFrame:
    """Load extracted error candidate rows from CSV."""
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"Error candidates file not found: {path}")
    df = pd.read_csv(path, encoding="utf-8")
    for col in ("diagnostic_flags", "selection_reasons"):
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)
    return df


@st.cache_data(show_spinner=False)
def load_translations(path_str: str = str(TRANSLATIONS_PATH)) -> pd.DataFrame | None:
    """Load full scored translations Parquet if present."""
    path = Path(path_str)
    if not path.exists():
        return None
    return pd.read_parquet(path)


def normalize_typography(text: str) -> str:
    """Normalize curly apostrophes, smart quotes, guillemets, and NBSP to ASCII."""
    return (
        text.replace("’", "'")
        .replace("‘", "'")
        .replace("“", '"')
        .replace("”", '"')
        .replace("« ", '"')
        .replace(" »", '"')
        .replace("«", '"')
        .replace("»", '"')
        .replace("\u00a0", " ")
    )


@st.cache_resource(show_spinner=False)
def load_marian_model(model_name: str) -> tuple[Any, Any, str]:
    """Lazy-load MarianMT model & tokenizer only when live translation is requested."""
    import torch
    from transformers import MarianMTModel, MarianTokenizer

    if torch.cuda.is_available():
        device = torch.device("cuda")
        dtype = torch.float16
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        dtype = torch.float32
    else:
        device = torch.device("cpu")
        dtype = torch.float32

    auth_kwargs: dict[str, Any] = {"token": SETTINGS.hf_token} if SETTINGS.hf_token else {}
    tokenizer = MarianTokenizer.from_pretrained(model_name, **auth_kwargs)
    try:
        model = MarianMTModel.from_pretrained(model_name, dtype=dtype, **auth_kwargs)
    except TypeError:
        model = MarianMTModel.from_pretrained(model_name, torch_dtype=dtype, **auth_kwargs)

    model = model.to(device=device, dtype=dtype)
    model.eval()
    return model, tokenizer, str(device)


def translate_single(text: str, model_name: str, num_beams: int = 4) -> tuple[str, float, str]:
    """Translate a single English sentence with a lazy-cached MarianMT checkpoint."""
    import torch

    t0 = time.perf_counter()
    model, tokenizer, device_str = load_marian_model(model_name)
    encoded = tokenizer(
        [text],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,
    )
    device = torch.device(device_str)
    encoded = {k: v.to(device) for k, v in encoded.items()}
    with torch.inference_mode():
        generated_ids = model.generate(**encoded, num_beams=num_beams, max_length=512)
    translation = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
    elapsed = round(time.perf_counter() - t0, 3)
    return translation, elapsed, device_str


def _extract_unique_tags(series: pd.Series) -> list[str]:
    tags: set[str] = set()
    for val in series.dropna().astype(str):
        for item in val.split(";"):
            cleaned = item.strip()
            if cleaned:
                tags.add(cleaned)
    return sorted(tags)


def _short_model_id(model_id: str) -> tuple[str, str]:
    if "/" in model_id:
        org, name = model_id.split("/", 1)
        return org, name
    return "Model", model_id


def _render_hero_header(metrics: dict[str, Any] | None) -> None:
    ds_info = (metrics or {}).get("dataset", {})
    sample_n = (metrics or {}).get("sample_size", SETTINGS.sample_size)
    seed_val = ds_info.get("seed", SETTINGS.seed)

    st.markdown(
        f"""
        <div class="mt-hero">
            <div class="mt-hero-top">
                <h1 class="mt-hero-title">MT-Audit</h1>
                <div class="mt-pill-row">
                    <span class="mt-pill mt-pill-accent">EN → FR</span>
                    <span class="mt-pill">N = {int(sample_n)}</span>
                    <span class="mt-pill">Seed {int(seed_val)}</span>
                    <span class="mt-pill mt-pill-green">Global Voices · CC BY 3.0</span>
                </div>
            </div>
            <p class="mt-hero-subtitle">
                Benchmarking neural machine translation models on Parallel Global Voices with
                <code>sacrebleu</code> significance testing, typography ablation diagnostics, and
                sentence-level error inspection.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar(metrics: dict[str, Any] | None) -> None:
    ds_info = (metrics or {}).get("dataset", {})
    sample_n = (metrics or {}).get("sample_size", SETTINGS.sample_size)
    seed_val = ds_info.get("seed", SETTINGS.seed)
    raw_count = ds_info.get("raw_count", 342060)
    dedup_count = ds_info.get("post_dedup_count", 335035)

    m1_org, m1_short = _short_model_id(MODEL1_NAME)
    m2_org, m2_short = _short_model_id(MODEL2_NAME)

    with st.sidebar:
        st.markdown(
            """
            <div class="sb-brand">
                <div class="sb-brand-title">🌐 MT-Audit</div>
                <p class="sb-brand-sub">EN → FR NMT Evaluation Suite</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="sb-card">
                <div class="sb-card-label">Evaluated Models</div>
                <div class="sb-model-row">
                    <div class="sb-model-role">Model 1 · Baseline ({html.escape(m1_org)})</div>
                    <div class="sb-model-name" title="{html.escape(MODEL1_NAME)}">{html.escape(m1_short)}</div>
                </div>
                <div class="sb-model-row">
                    <div class="sb-model-role sb-model-role-m2">Model 2 · Transformer-Big ({html.escape(m2_org)})</div>
                    <div class="sb-model-name" title="{html.escape(MODEL2_NAME)}">{html.escape(m2_short)}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="sb-card">
                <div class="sb-card-label">Dataset & Sampling</div>
                <div class="sb-stat-grid">
                    <div class="sb-stat-cell">
                        <div class="sb-stat-k">Raw Pairs</div>
                        <div class="sb-stat-v">{raw_count:,}</div>
                    </div>
                    <div class="sb-stat-cell">
                        <div class="sb-stat-k">Filtered</div>
                        <div class="sb-stat-v">{dedup_count:,}</div>
                    </div>
                    <div class="sb-stat-cell">
                        <div class="sb-stat-k">Sample</div>
                        <div class="sb-stat-v">{sample_n}</div>
                    </div>
                    <div class="sb-stat-cell">
                        <div class="sb-stat-k">Seed</div>
                        <div class="sb-stat-v">{seed_val}</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="sb-card">
                <div class="sb-card-label">Attribution & Links</div>
                <div class="sb-link-list">
                    <a href="{html.escape(GITHUB_REPO_URL)}" target="_blank">GitHub · MT-Audit</a>
                    <a href="https://huggingface.co/datasets/Nicolas-BZRD/Parallel_Global_Voices_English_French" target="_blank">Parallel Global Voices (HF)</a>
                    <a href="https://globalvoices.org/" target="_blank">Global Voices Corpus</a>
                    <a href="https://creativecommons.org/licenses/by/3.0/" target="_blank">Data License · CC BY 3.0</a>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_evaluation_tab(metrics: dict[str, Any], translations_df: pd.DataFrame | None) -> None:
    m1 = metrics["model1"]
    m2 = metrics["model2"]
    m1_corp = m1["corpus"]
    m2_corp = m2["corpus"]
    deltas = metrics["comparison_m2_minus_m1"]
    bs_corpus = metrics.get("paired_bootstrap", {}).get("sacrebleu_corpus_paired_bs", {})
    typo = metrics.get("typography_ablation_diagnostic", {})

    bleu_p = bs_corpus.get("BLEU", {}).get("systems", {}).get("model2", {}).get("p_value")
    chrf_p = bs_corpus.get("chrF2", {}).get("systems", {}).get("model2", {}).get("p_value")

    st.subheader("Corpus Metric Snapshot (Model 2 vs. Model 1 Baseline)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        label=f"Corpus BLEU (p = {bleu_p:.4f})" if bleu_p is not None else "Corpus BLEU",
        value=f"{m2_corp['bleu']['score']:.2f}",
        delta=f"{deltas['bleu_diff_m2_minus_m1']:+.2f} vs M1 ({m1_corp['bleu']['score']:.2f})",
        delta_color="normal",
    )
    c2.metric(
        label=f"Corpus chrF (p = {chrf_p:.4f} ★)" if chrf_p is not None else "Corpus chrF",
        value=f"{m2_corp['chrf']['score']:.2f}",
        delta=f"{deltas['chrf_diff_m2_minus_m1']:+.2f} vs M1 ({m1_corp['chrf']['score']:.2f})",
    )
    c3.metric(
        label="Corpus chrF++",
        value=f"{m2_corp['chrfpp']['score']:.2f}",
        delta=f"{deltas['chrfpp_diff_m2_minus_m1']:+.2f} vs M1 ({m1_corp['chrfpp']['score']:.2f})",
    )
    if typo:
        m1_norm_bleu = typo["model1_normalized"]["bleu"]
        m2_norm_bleu = typo["model2_normalized"]["bleu"]
        norm_diff = typo["normalized_diff_m2_minus_m1"]["bleu"]
        c4.metric(
            label="Normalized BLEU (ASCII Punct.)",
            value=f"{m2_norm_bleu:.2f}",
            delta=f"{norm_diff:+.2f} vs M1 ({m1_norm_bleu:.2f})",
        )

    st.divider()
    col_left, col_right = st.columns([1.22, 1.0])

    with col_left:
        st.subheader("Typography-Normalization Ablation (`’` → `'`)")
        if typo:
            categories = ["Raw BLEU", "Normalized BLEU", "Raw chrF", "Normalized chrF"]
            m1_vals = [
                round(m1_corp["bleu"]["score"], 2),
                round(typo["model1_normalized"]["bleu"], 2),
                round(m1_corp["chrf"]["score"], 2),
                round(typo["model1_normalized"]["chrf"], 2),
            ]
            m2_vals = [
                round(m2_corp["bleu"]["score"], 2),
                round(typo["model2_normalized"]["bleu"], 2),
                round(m2_corp["chrf"]["score"], 2),
                round(typo["model2_normalized"]["chrf"], 2),
            ]

            fig = go.Figure(
                data=[
                    go.Bar(
                        name="Model 1 (opus-mt-en-fr)",
                        x=categories,
                        y=m1_vals,
                        text=[f"{v:.2f}" for v in m1_vals],
                        textposition="outside",
                        textfont=dict(color="#CBD5E1", size=11),
                        marker=dict(color="#64748B", line=dict(color="#94A3B8", width=0.5)),
                    ),
                    go.Bar(
                        name="Model 2 (opus-mt-tc-big-en-fr)",
                        x=categories,
                        y=m2_vals,
                        text=[f"{v:.2f}" for v in m2_vals],
                        textposition="outside",
                        textfont=dict(color="#F8FAFC", size=11),
                        marker=dict(color="#6366F1", line=dict(color="#818CF8", width=0.75)),
                    ),
                ]
            )
            bleu_gain = typo["model2_normalized"]["bleu"] - m2_corp["bleu"]["score"]
            fig.add_annotation(
                x="Normalized BLEU",
                y=m2_vals[1] + 6.5,
                text=f"+{bleu_gain:.2f} BLEU",
                showarrow=False,
                font=dict(color="#10B981", size=11, family="sans-serif"),
                bgcolor="rgba(16, 185, 129, 0.14)",
                bordercolor="rgba(16, 185, 129, 0.45)",
                borderpad=4,
            )
            fig.update_layout(
                barmode="group",
                bargap=0.26,
                bargroupgap=0.1,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E2E8F0", size=12),
                yaxis=dict(
                    title="SacreBLEU Score (0–100)",
                    range=[0, 76],
                    gridcolor="#1E293B",
                    zerolinecolor="#334155",
                ),
                xaxis=dict(gridcolor="rgba(0,0,0,0)"),
                legend=dict(
                    orientation="h",
                    yanchor="top",
                    y=-0.16,
                    xanchor="center",
                    x=0.5,
                    bgcolor="rgba(0,0,0,0)",
                ),
                margin=dict(t=40, b=70, l=16, r=16),
                height=405,
            )
            st.plotly_chart(
                fig,
                use_container_width=True,
                theme=None,
                config={"displayModeBar": False},
            )

            curly = typo["curly_apostrophe_sentence_counts"]
            st.markdown(
                f"""
                <div class="mt-callout">
                    <strong>Why raw BLEU hid Model 2's gain:</strong>
                    <code>{curly['model2_rows']} / {metrics['sample_size']}</code> Model 2 outputs
                    (<strong>29.0%</strong>) emit typographic curly apostrophes (<code>’</code>, U+2019),
                    compared to <code>{curly['reference_rows']}</code> in human references and
                    <code>{curly['model1_rows']}</code> in Model 1. Under <code>tok:13a</code>, normalizing
                    punctuation raises Model 2 BLEU from <strong>{m2_corp['bleu']['score']:.2f} →
                    {typo['model2_normalized']['bleu']:.2f}</strong>
                    (<strong>+{bleu_gain:.2f}</strong>), flipping the comparison to
                    <strong>{typo['normalized_diff_m2_minus_m1']['bleu']:+.2f} BLEU</strong>.
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_right:
        st.subheader("Sentence-Level ΔchrF (Model 2 − Model 1)")
        if translations_df is not None and "delta_chrf" in translations_df.columns:
            deltas_series = translations_df["delta_chrf"]
            m2_better = deltas_series[deltas_series > 0]
            m1_or_tie = deltas_series[deltas_series <= 0]

            win_count = int((deltas_series > 0).sum())
            tie_count = int((deltas_series == 0).sum())
            loss_count = int((deltas_series < 0).sum())

            hist = go.Figure(
                data=[
                    go.Histogram(
                        x=m1_or_tie,
                        xbins=dict(size=2.5),
                        marker=dict(color="#64748B", line=dict(color="#0B1120", width=0.6)),
                        opacity=0.88,
                        name="M1 Wins / Ties (Δ ≤ 0)",
                    ),
                    go.Histogram(
                        x=m2_better,
                        xbins=dict(size=2.5),
                        marker=dict(color="#10B981", line=dict(color="#0B1120", width=0.6)),
                        opacity=0.9,
                        name="M2 Gains (Δ > 0)",
                    ),
                ]
            )
            hist.add_vline(x=0.0, line_dash="dash", line_color="#6366F1", line_width=2)
            hist.update_layout(
                barmode="overlay",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E2E8F0", size=12),
                xaxis=dict(
                    title="ΔchrF (Model 2 − Model 1)",
                    gridcolor="#1E293B",
                    zerolinecolor="#334155",
                ),
                yaxis=dict(
                    title="Sentence Count",
                    gridcolor="#1E293B",
                    zerolinecolor="#334155",
                ),
                legend=dict(
                    orientation="h",
                    yanchor="top",
                    y=-0.16,
                    xanchor="center",
                    x=0.5,
                    bgcolor="rgba(0,0,0,0)",
                ),
                margin=dict(t=40, b=70, l=16, r=16),
                height=405,
            )
            st.plotly_chart(
                hist,
                use_container_width=True,
                theme=None,
                config={"displayModeBar": False},
            )
            st.caption(
                f"Head-to-head sentence chrF (`N={len(translations_df)}`): "
                f"**{win_count}** Model 2 wins ({win_count / len(translations_df):.1%}) · "
                f"**{tie_count}** ties ({tie_count / len(translations_df):.1%}) · "
                f"**{loss_count}** Model 1 wins ({loss_count / len(translations_df):.1%})."
            )
        else:
            st.warning("`outputs/translations.parquet` not found; sentence distribution unavailable.")

    st.subheader("Detailed Model Comparison Table")
    m1_tr = metrics.get("translation", {}).get("model1", {})
    m2_tr = metrics.get("translation", {}).get("model2", {})
    summary_rows = [
        {
            "Model": MODEL1_NAME,
            "Corpus BLEU": round(m1_corp["bleu"]["score"], 2),
            "Norm. BLEU": round(typo.get("model1_normalized", {}).get("bleu", 0.0), 2),
            "Corpus chrF": round(m1_corp["chrf"]["score"], 2),
            "Corpus chrF++": round(m1_corp["chrfpp"]["score"], 2),
            "Brevity Penalty": round(m1_corp["bleu"]["bp"], 4),
            "Length Ratio": round(m1_corp["bleu"]["length_ratio"], 4),
            "Median Sent. chrF": round(m1["sentence_summary"]["chrf"]["median"], 2),
            "CPU Throughput (sent/s)": m1_tr.get("sentences_per_sec"),
        },
        {
            "Model": MODEL2_NAME,
            "Corpus BLEU": round(m2_corp["bleu"]["score"], 2),
            "Norm. BLEU": round(typo.get("model2_normalized", {}).get("bleu", 0.0), 2),
            "Corpus chrF": round(m2_corp["chrf"]["score"], 2),
            "Corpus chrF++": round(m2_corp["chrfpp"]["score"], 2),
            "Brevity Penalty": round(m2_corp["bleu"]["bp"], 4),
            "Length Ratio": round(m2_corp["bleu"]["length_ratio"], 4),
            "Median Sent. chrF": round(m2["sentence_summary"]["chrf"]["median"], 2),
            "CPU Throughput (sent/s)": m2_tr.get("sentences_per_sec"),
        },
    ]
    st.dataframe(
        pd.DataFrame(summary_rows),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Model": st.column_config.TextColumn("Model Checkpoint", width="medium"),
            "Corpus BLEU": st.column_config.ProgressColumn(
                "Corpus BLEU", min_value=0, max_value=100, format="%.2f"
            ),
            "Norm. BLEU": st.column_config.ProgressColumn(
                "Norm. BLEU", min_value=0, max_value=100, format="%.2f"
            ),
            "Corpus chrF": st.column_config.ProgressColumn(
                "Corpus chrF", min_value=0, max_value=100, format="%.2f"
            ),
            "Corpus chrF++": st.column_config.ProgressColumn(
                "Corpus chrF++", min_value=0, max_value=100, format="%.2f"
            ),
            "Brevity Penalty": st.column_config.NumberColumn("Brevity Penalty", format="%.4f"),
            "Length Ratio": st.column_config.NumberColumn("Length Ratio", format="%.4f"),
            "Median Sent. chrF": st.column_config.ProgressColumn(
                "Median Sent. chrF", min_value=0, max_value=100, format="%.2f"
            ),
            "CPU Throughput (sent/s)": st.column_config.NumberColumn(
                "CPU Speed (sent/s)", format="%.2f"
            ),
        },
    )

    with st.expander("SacreBLEU Signatures & Paired Bootstrap Details"):
        st.markdown(
            f"- **BLEU signature:** `{m1_corp['bleu']['signature']}`\n"
            f"- **chrF signature:** `{m1_corp['chrf']['signature']}`\n"
            f"- **chrF++ signature:** `{m1_corp['chrfpp']['signature']}`"
        )
        st.json(metrics.get("paired_bootstrap", {}))


def _render_error_explorer_tab(candidates_df: pd.DataFrame) -> None:
    st.subheader("Interactive Error Candidate Explorer")
    st.caption(
        f"Exploring `{len(candidates_df)}` curated worst-scoring, highest-divergence, and "
        "diagnostically flagged segments extracted from the 500-sentence evaluation."
    )

    all_categories = _extract_unique_tags(candidates_df["diagnostic_flags"])
    all_reasons = _extract_unique_tags(candidates_df["selection_reasons"])

    f_col1, f_col2, f_col3 = st.columns([1.2, 1.2, 1.0])
    with f_col1:
        selected_cats = st.multiselect(
            "Filter by Error Category (`diagnostic_flags`)",
            options=all_categories,
            default=[],
            placeholder="All categories",
        )
    with f_col2:
        selected_reasons = st.multiselect(
            "Filter by Selection Reason (`selection_reasons`)",
            options=all_reasons,
            default=[],
            placeholder="All selection reasons",
        )
    with f_col3:
        max_m1_chrf = st.slider(
            "Max Model 1 chrF Score",
            min_value=0.0,
            max_value=100.0,
            value=100.0,
            step=1.0,
        )

    s_col1, s_col2, s_col3 = st.columns([1.8, 1.0, 0.7])
    with s_col1:
        keyword = st.text_input(
            "Keyword / Row ID Search",
            value="",
            placeholder="Search English source, French reference, model outputs, or row_id...",
        ).strip()
    with s_col2:
        sort_option = st.selectbox(
            "Sort Order",
            options=[
                "Lowest Model 1 chrF",
                "Largest Model 2 Improvement (ΔchrF desc)",
                "Largest Model 2 Regression (ΔchrF asc)",
                "Lowest Model Agreement",
                "Lowest Model 1 BLEU",
            ],
        )
    with s_col3:
        card_limit = st.selectbox("Detail Cards", options=[5, 10, 20, 50], index=1)

    filtered = candidates_df.copy()
    if selected_cats:
        cat_mask = filtered["diagnostic_flags"].apply(
            lambda s: any(cat in s.split(";") for cat in selected_cats)
        )
        filtered = filtered.loc[cat_mask]

    if selected_reasons:
        reason_mask = filtered["selection_reasons"].apply(
            lambda s: any(r in s.split(";") for r in selected_reasons)
        )
        filtered = filtered.loc[reason_mask]

    filtered = filtered.loc[filtered["m1_chrf"] <= max_m1_chrf]

    if keyword:
        kw_lower = keyword.lower()
        kw_mask = (
            filtered["row_id"].astype(str).str.contains(kw_lower, regex=False)
            | filtered["en"].astype(str).str.lower().str.contains(kw_lower, regex=False)
            | filtered["fr"].astype(str).str.lower().str.contains(kw_lower, regex=False)
            | filtered["hyp_model1"].astype(str).str.lower().str.contains(kw_lower, regex=False)
            | filtered["hyp_model2"].astype(str).str.lower().str.contains(kw_lower, regex=False)
        )
        filtered = filtered.loc[kw_mask]

    sort_map = {
        "Lowest Model 1 chrF": ("m1_chrf", True),
        "Largest Model 2 Improvement (ΔchrF desc)": ("delta_chrf", False),
        "Largest Model 2 Regression (ΔchrF asc)": ("delta_chrf", True),
        "Lowest Model Agreement": ("m1_m2_agreement_chrf", True),
        "Lowest Model 1 BLEU": ("m1_bleu", True),
    }
    sort_col, sort_asc = sort_map[sort_option]
    filtered = filtered.sort_values(by=sort_col, ascending=sort_asc).reset_index(drop=True)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Matching Candidates", f"{len(filtered)} / {len(candidates_df)}")
    if not filtered.empty:
        k2.metric("Mean M1 chrF (Filtered)", f"{filtered['m1_chrf'].mean():.2f}")
        k3.metric("Mean M2 chrF (Filtered)", f"{filtered['m2_chrf'].mean():.2f}")
        k4.metric("Mean ΔchrF (M2 − M1)", f"{filtered['delta_chrf'].mean():+.2f}")
    else:
        k2.metric("Mean M1 chrF (Filtered)", "—")
        k3.metric("Mean M2 chrF (Filtered)", "—")
        k4.metric("Mean ΔchrF (M2 − M1)", "—")

    display_cols = [
        "row_id",
        "diagnostic_flags",
        "m1_chrf",
        "m2_chrf",
        "delta_chrf",
        "m1_bleu",
        "m2_bleu",
        "en",
        "fr",
        "hyp_model1",
        "hyp_model2",
    ]
    existing_cols = [c for c in display_cols if c in filtered.columns]
    st.dataframe(
        filtered[existing_cols],
        use_container_width=True,
        height=340,
        hide_index=True,
        column_config={
            "row_id": st.column_config.NumberColumn("Row ID", format="%d"),
            "diagnostic_flags": st.column_config.TextColumn("Diagnostic Flags", width="medium"),
            "m1_chrf": st.column_config.ProgressColumn(
                "M1 chrF", min_value=0, max_value=100, format="%.1f"
            ),
            "m2_chrf": st.column_config.ProgressColumn(
                "M2 chrF", min_value=0, max_value=100, format="%.1f"
            ),
            "delta_chrf": st.column_config.NumberColumn("ΔchrF", format="%+.1f"),
            "m1_bleu": st.column_config.NumberColumn("M1 BLEU", format="%.1f"),
            "m2_bleu": st.column_config.NumberColumn("M2 BLEU", format="%.1f"),
        },
    )

    st.download_button(
        label="Download Filtered Candidates (CSV)",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="mt_audit_filtered_candidates.csv",
        mime="text/csv",
        disabled=filtered.empty,
    )

    st.markdown("### Side-by-Side Candidate Inspection")
    if filtered.empty:
        st.info("No error candidates match the active filters.")
        return

    for idx, row in filtered.head(int(card_limit)).iterrows():
        flags_label = row["diagnostic_flags"] or "none"
        header = (
            f"row_id={int(row['row_id'])} | M1 chrF={row['m1_chrf']:.1f} · "
            f"M2 chrF={row['m2_chrf']:.1f} (Δ {row['delta_chrf']:+.1f}) | [{flags_label}]"
        )
        with st.expander(header, expanded=(idx == 0)):
            st.markdown(
                f"""
                <div class="mt-trans-ref">
                    <div class="mt-trans-title">Source (EN) & Reference (FR) · Selection: {html.escape(str(row['selection_reasons']))}</div>
                    <div class="mt-trans-body"><strong>EN:</strong> {html.escape(str(row['en']))}</div>
                    <div class="mt-trans-body" style="margin-top:0.4rem;"><strong>FR:</strong> {html.escape(str(row['fr']))}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            left, right = st.columns(2)
            with left:
                st.markdown(
                    f"""
                    <div class="mt-trans-card mt-trans-m1">
                        <div class="mt-trans-title">Model 1 · {html.escape(MODEL1_NAME)}</div>
                        <div class="mt-trans-body">{html.escape(str(row['hyp_model1']))}</div>
                        <div class="mt-trans-meta">
                            BLEU: <strong>{row['m1_bleu']:.2f}</strong> ·
                            chrF: <strong>{row['m1_chrf']:.2f}</strong> ·
                            chrF++: <strong>{row['m1_chrfpp']:.2f}</strong>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with right:
                st.markdown(
                    f"""
                    <div class="mt-trans-card mt-trans-m2">
                        <div class="mt-trans-title">Model 2 · {html.escape(MODEL2_NAME)}</div>
                        <div class="mt-trans-body">{html.escape(str(row['hyp_model2']))}</div>
                        <div class="mt-trans-meta">
                            BLEU: <strong>{row['m2_bleu']:.2f}</strong> ·
                            chrF: <strong>{row['m2_chrf']:.2f}</strong> ·
                            chrF++: <strong>{row['m2_chrfpp']:.2f}</strong>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def _render_live_comparison_tab() -> None:
    st.subheader("Live Side-by-Side Model Comparison")
    st.caption(
        "Models load lazily via `@st.cache_resource` only when you click **Translate & Compare**, "
        "keeping startup memory minimal."
    )

    if "live_en" not in st.session_state:
        st.session_state["live_en"] = LIVE_EXAMPLES["Google Subjunctive (row 82370)"][0]
    if "live_fr" not in st.session_state:
        st.session_state["live_fr"] = LIVE_EXAMPLES["Google Subjunctive (row 82370)"][1]

    st.markdown("**Quick Examples from Global Voices:**")
    ex_cols = st.columns(len(LIVE_EXAMPLES))
    for col, (label, (src_ex, ref_ex)) in zip(ex_cols, LIVE_EXAMPLES.items()):
        if col.button(label, use_container_width=True):
            st.session_state["live_en"] = src_ex
            st.session_state["live_fr"] = ref_ex

    src_text = st.text_area(
        "English Source Sentence",
        key="live_en",
        height=110,
        placeholder="Enter an English sentence to translate into French...",
    )
    ref_text = st.text_area(
        "Optional French Reference Translation (for sentence BLEU & chrF)",
        key="live_fr",
        height=90,
        placeholder="Optional: paste a French reference translation to compute sacrebleu scores...",
    )
    num_beams = st.slider("Beam Search Width (`num_beams`)", min_value=1, max_value=6, value=4)

    if st.button("Translate & Compare", type="primary"):
        clean_src = src_text.strip()
        clean_ref = ref_text.strip()
        if not clean_src:
            st.warning("Please enter an English sentence before running translation.")
            return

        with st.spinner("Loading MarianMT models (first run downloads weights) and translating..."):
            hyp1, t1, dev1 = translate_single(clean_src, MODEL1_NAME, num_beams=num_beams)
            hyp2, t2, dev2 = translate_single(clean_src, MODEL2_NAME, num_beams=num_beams)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown(
                f"""
                <div class="mt-trans-card mt-trans-m1">
                    <div class="mt-trans-title">Model 1 · {html.escape(MODEL1_NAME)}</div>
                    <div class="mt-trans-body">{html.escape(hyp1)}</div>
                    <div class="mt-trans-meta">
                        Latency: <strong>{t1:.2f}s</strong> on <code>{html.escape(dev1)}</code> ·
                        Curly apostrophe <code>’</code>: <strong>{'Yes' if '’' in hyp1 else 'No'}</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col2:
            st.markdown(
                f"""
                <div class="mt-trans-card mt-trans-m2">
                    <div class="mt-trans-title">Model 2 · {html.escape(MODEL2_NAME)}</div>
                    <div class="mt-trans-body">{html.escape(hyp2)}</div>
                    <div class="mt-trans-meta">
                        Latency: <strong>{t2:.2f}s</strong> on <code>{html.escape(dev2)}</code> ·
                        Curly apostrophe <code>’</code>: <strong>{'Yes' if '’' in hyp2 else 'No'}</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if clean_ref:
            sent_bleu = BLEU(effective_order=True)
            sent_chrf = CHRF(char_order=6, word_order=0, beta=2)

            b1 = sent_bleu.sentence_score(hyp1, [clean_ref]).score
            c1 = sent_chrf.sentence_score(hyp1, [clean_ref]).score
            b2 = sent_bleu.sentence_score(hyp2, [clean_ref]).score
            c2 = sent_chrf.sentence_score(hyp2, [clean_ref]).score

            norm_ref = normalize_typography(clean_ref)
            b1_n = sent_bleu.sentence_score(normalize_typography(hyp1), [norm_ref]).score
            c1_n = sent_chrf.sentence_score(normalize_typography(hyp1), [norm_ref]).score
            b2_n = sent_bleu.sentence_score(normalize_typography(hyp2), [norm_ref]).score
            c2_n = sent_chrf.sentence_score(normalize_typography(hyp2), [norm_ref]).score

            st.markdown("#### Reference-Based Sentence Scores (`sacrebleu`)")
            score_table = pd.DataFrame(
                [
                    {
                        "Model": MODEL1_NAME,
                        "Raw BLEU": round(b1, 2),
                        "Norm. BLEU": round(b1_n, 2),
                        "Raw chrF": round(c1, 2),
                        "Norm. chrF": round(c1_n, 2),
                    },
                    {
                        "Model": MODEL2_NAME,
                        "Raw BLEU": round(b2, 2),
                        "Norm. BLEU": round(b2_n, 2),
                        "Raw chrF": round(c2, 2),
                        "Norm. chrF": round(c2_n, 2),
                    },
                ]
            )
            st.dataframe(
                score_table,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Raw BLEU": st.column_config.ProgressColumn(
                        "Raw BLEU", min_value=0, max_value=100, format="%.2f"
                    ),
                    "Norm. BLEU": st.column_config.ProgressColumn(
                        "Norm. BLEU", min_value=0, max_value=100, format="%.2f"
                    ),
                    "Raw chrF": st.column_config.ProgressColumn(
                        "Raw chrF", min_value=0, max_value=100, format="%.2f"
                    ),
                    "Norm. chrF": st.column_config.ProgressColumn(
                        "Norm. chrF", min_value=0, max_value=100, format="%.2f"
                    ),
                },
            )


def main() -> None:
    _inject_custom_css()

    metrics: dict[str, Any] | None = None
    candidates_df: pd.DataFrame | None = None
    translations_df: pd.DataFrame | None = None

    try:
        metrics = load_metrics()
    except Exception as exc:
        st.error(f"Could not load evaluation metrics: {exc}")

    try:
        candidates_df = load_error_candidates()
    except Exception as exc:
        st.error(f"Could not load error candidates: {exc}")

    translations_df = load_translations()
    _render_sidebar(metrics)
    _render_hero_header(metrics)

    tab1, tab2, tab3 = st.tabs(
        [
            "📊 Evaluation Dashboard",
            "🔍 Error Analysis Explorer",
            "⚡ Live Model Comparison",
        ]
    )

    with tab1:
        if metrics is not None:
            _render_evaluation_tab(metrics, translations_df)
        else:
            st.info("Run `python main.py --sample-size 500 --seed 42` to generate `outputs/metrics.json`.")

    with tab2:
        if candidates_df is not None:
            _render_error_explorer_tab(candidates_df)
        else:
            st.info("Run `python main.py --sample-size 500 --seed 42` to generate `outputs/error_candidates.csv`.")

    with tab3:
        _render_live_comparison_tab()


if __name__ == "__main__":
    main()
