"""Interactive Streamlit dashboard for MT-Audit (English -> French NMT Evaluation)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sacrebleu.metrics import BLEU, CHRF

BASE_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = BASE_DIR / "outputs"
METRICS_PATH = OUTPUTS_DIR / "metrics.json"
ERROR_CANDIDATES_PATH = OUTPUTS_DIR / "error_candidates.csv"
TRANSLATIONS_PATH = OUTPUTS_DIR / "translations.parquet"

MODEL1_NAME = "Helsinki-NLP/opus-mt-en-fr"
MODEL2_NAME = "Helsinki-NLP/opus-mt-tc-big-en-fr"
GITHUB_REPO_URL = "https://github.com/abg11hani235-commits/MT-Audit"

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

    tokenizer = MarianTokenizer.from_pretrained(model_name)
    try:
        model = MarianMTModel.from_pretrained(model_name, dtype=dtype)
    except TypeError:
        model = MarianMTModel.from_pretrained(model_name, torch_dtype=dtype)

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


def _render_sidebar(metrics: dict[str, Any] | None) -> None:
    with st.sidebar:
        st.title("🌐 MT-Audit")
        st.caption("English → French Neural Machine Translation Evaluation & Error Analysis")
        st.divider()

        ds_info = (metrics or {}).get("dataset", {})
        sample_n = (metrics or {}).get("sample_size", 500)
        seed_val = ds_info.get("seed", 42)
        raw_count = ds_info.get("raw_count", 342060)
        dedup_count = ds_info.get("post_dedup_count", 335035)

        st.markdown("### Evaluation Setup")
        st.markdown(
            f"- **Corpus:** Parallel Global Voices (EN–FR)\n"
            f"- **Raw / Filtered:** `{raw_count:,}` / `{dedup_count:,}` pairs\n"
            f"- **Sample:** `N = {sample_n}` (`seed = {seed_val}`)\n"
            f"- **Model 1:** `{MODEL1_NAME}`\n"
            f"- **Model 2:** `{MODEL2_NAME}`"
        )

        st.divider()
        st.markdown("### Links & Attribution")
        st.markdown(f"- [GitHub Repository]({GITHUB_REPO_URL})")
        st.markdown(
            "- **Corpus Credit:** [Global Voices](https://globalvoices.org/) "
            "(ILSP Parallel Global Voices / `Nicolas-BZRD/Parallel_Global_Voices_English_French`)"
        )
        st.markdown(
            "- **Data License:** [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)"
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
    col_left, col_right = st.columns([1.25, 1.0])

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
                        marker_color="#64748B",
                    ),
                    go.Bar(
                        name="Model 2 (opus-mt-tc-big-en-fr)",
                        x=categories,
                        y=m2_vals,
                        text=[f"{v:.2f}" for v in m2_vals],
                        textposition="outside",
                        marker_color="#2563EB",
                    ),
                ]
            )
            fig.update_layout(
                barmode="group",
                yaxis_title="SacreBLEU Score (0–100)",
                yaxis=dict(range=[0, 75]),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(t=40, b=20, l=20, r=20),
                height=390,
            )
            st.plotly_chart(fig, use_container_width=True)

            curly = typo["curly_apostrophe_sentence_counts"]
            st.info(
                f"**Why raw BLEU hid Model 2's gain:** `{curly['model2_rows']}` / `{metrics['sample_size']}` "
                f"Model 2 outputs (`29.0%`) emit typographic curly apostrophes (`’`, U+2019), compared to "
                f"`{curly['reference_rows']}` in the human references and `{curly['model1_rows']}` in Model 1. "
                f"Because `sacrebleu` `tok:13a` treats `’` differently from `'`, normalizing punctuation raises "
                f"Model 2 BLEU from **{m2_corp['bleu']['score']:.2f} → {typo['model2_normalized']['bleu']:.2f}** "
                f"(**+{typo['model2_normalized']['bleu'] - m2_corp['bleu']['score']:.2f}**), reversing the gap to "
                f"**{typo['normalized_diff_m2_minus_m1']['bleu']:+.2f} BLEU**."
            )

    with col_right:
        st.subheader("Sentence-Level ΔchrF (Model 2 − Model 1)")
        if translations_df is not None and "delta_chrf" in translations_df.columns:
            win_count = int((translations_df["delta_chrf"] > 0).sum())
            tie_count = int((translations_df["delta_chrf"] == 0).sum())
            loss_count = int((translations_df["delta_chrf"] < 0).sum())

            hist = go.Figure(
                data=[
                    go.Histogram(
                        x=translations_df["delta_chrf"],
                        nbinsx=35,
                        marker_color="#2563EB",
                        opacity=0.85,
                        name="Sentence ΔchrF",
                    )
                ]
            )
            hist.add_vline(x=0.0, line_dash="dash", line_color="#DC2626")
            hist.update_layout(
                xaxis_title="ΔchrF (Model 2 − Model 1)",
                yaxis_title="Sentence Count",
                margin=dict(t=40, b=20, l=20, r=20),
                height=390,
            )
            st.plotly_chart(hist, use_container_width=True)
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
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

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
    st.dataframe(filtered[existing_cols], use_container_width=True, height=340, hide_index=True)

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
            st.markdown(f"**English Source (`en`):** {row['en']}")
            st.markdown(f"**Human Reference (`fr`):** {row['fr']}")
            st.caption(f"Selection reasons: `{row['selection_reasons']}`")
            left, right = st.columns(2)
            with left:
                st.markdown(f"**Model 1 (`{MODEL1_NAME}`)**")
                st.info(str(row["hyp_model1"]))
                st.caption(
                    f"Sentence BLEU: `{row['m1_bleu']:.2f}` | "
                    f"chrF: `{row['m1_chrf']:.2f}` | chrF++: `{row['m1_chrfpp']:.2f}`"
                )
            with right:
                st.markdown(f"**Model 2 (`{MODEL2_NAME}`)**")
                st.success(str(row["hyp_model2"]))
                st.caption(
                    f"Sentence BLEU: `{row['m2_bleu']:.2f}` | "
                    f"chrF: `{row['m2_chrf']:.2f}` | chrF++: `{row['m2_chrfpp']:.2f}`"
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
            st.markdown(f"#### Model 1 (`{MODEL1_NAME}`)")
            st.info(hyp1)
            st.caption(f"Latency: `{t1:.2f}s` on `{dev1}` · Curly apostrophe `’`: `{'Yes' if '’' in hyp1 else 'No'}`")
        with col2:
            st.markdown(f"#### Model 2 (`{MODEL2_NAME}`)")
            st.success(hyp2)
            st.caption(f"Latency: `{t2:.2f}s` on `{dev2}` · Curly apostrophe `’`: `{'Yes' if '’' in hyp2 else 'No'}`")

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
            st.dataframe(score_table, use_container_width=True, hide_index=True)


def main() -> None:
    st.title("🌐 MT-Audit: English → French Machine Translation Evaluation")
    st.markdown(
        "Systematic automatic evaluation and error analysis comparing **`Helsinki-NLP/opus-mt-en-fr`** "
        "and **`Helsinki-NLP/opus-mt-tc-big-en-fr`** on the **Parallel Global Voices** corpus."
    )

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
