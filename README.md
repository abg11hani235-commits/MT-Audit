# MT-Audit

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%2FGPU-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/docs/transformers)
[![SacreBLEU](https://img.shields.io/badge/Metrics-SacreBLEU%202.6.0-0F766E)](https://github.com/mjpost/sacrebleu)
[![Streamlit App](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit&logoColor=white)](https://mt-audit.streamlit.app)
[![License: CC BY 3.0](https://img.shields.io/badge/Dataset%20License-CC%20BY%203.0-lightgrey)](https://creativecommons.org/licenses/by/3.0/)

**Reproducible English → French Neural Machine Translation (NMT) Evaluation, Error Analysis, and Interactive Audit Dashboard** comparing `Helsinki-NLP/opus-mt-en-fr` (transformer-base) against `Helsinki-NLP/opus-mt-tc-big-en-fr` (transformer-big) on `Nicolas-BZRD/Parallel_Global_Voices_English_French` (`N = 500`, `seed = 42`).

> **Live Interactive Dashboard:** [`https://mt-audit.streamlit.app`](https://mt-audit.streamlit.app) *(deploy from this repository via Streamlit Community Cloud using `app.py`)*

---

## Executive Summary & Key Findings

Out of **342,060** raw parallel segments (`335,035` unique filtered pairs), **500** English–French sentences were deterministically sampled (`seed = 42`) and translated zero-shot with beam width `4`.

| Metric (`sacrebleu 2.6.0`) | Model 1 (`opus-mt-en-fr`) | Model 2 (`opus-mt-tc-big-en-fr`) | Delta (`M2 − M1`) | Paired Bootstrap (`n=1000`) |
|---|---:|---:|---:|---|
| **Corpus BLEU (Raw)** | `34.59` | `34.55` | `-0.04` | `p = 0.3756` (n.s.) |
| **Corpus chrF (chrF2)** | `60.63` | **`61.14`** | **`+0.51`** | **`p = 0.0370`** (`p < 0.05`) |
| **Corpus chrF++** | `58.10` | **`58.47`** | **`+0.37`** | — |
| **BLEU (ASCII Punct. Normalized)** | `34.84` | **`37.06`** | **`+2.22`** | Curly-apostrophe (`’`) diagnostic |
| **chrF (ASCII Punct. Normalized)** | `60.75` | **`62.21`** | **`+1.46`** | Curly-apostrophe (`’`) diagnostic |

### Key Diagnostic Discovery: The Curly-Apostrophe (`’`) Penalty
- Under raw `sacrebleu` (`tok:13a`), Model 2 appears slightly *worse* on BLEU (`34.55` vs. `34.59`) despite beating Model 1 significantly on chrF (`p = 0.0370`).
- **Root cause:** **`145 / 500` (`29.0%`)** of Model 2's translations use typographic curly apostrophes (`’`, U+2019, e.g., `l’armée`, `qu’il`), whereas **0 / 500** human references and **0 / 500** Model 1 outputs do. Because `tok:13a` does not split or equate `’` with `'`, valid elided French tokens fail exact n-gram matching (even when outputs are word-for-word identical, as in `row_id=49117`).
- Normalizing typographic apostrophes/quotes uniformly boosts Model 2 by **`+2.51` BLEU** (`34.55 → 37.06`), revealing a **`+2.22` BLEU** gain over Model 1.

---

## Systematic Error Analysis Highlights

Full sentence-level evidence across **24 verified examples** is documented in [REPORT.md](REPORT.md):
1. **Named Entities:** Model 2 preserves opaque proper blog titles (`The View from Taiwan`, `Letters from Taiwan`, `row_id=41694`) and localizes political entities (`génération 88`, `row_id=6315`), but occasionally strips `@` on Twitter handles (`row_id=132884`, `274629`) or drops rare diacritics (`Indgena`, `row_id=119656`).
2. **Negation:** Both models struggle with scalar modifiers (`not that black` → truncated `"il n'est pas noir.` in Model 2, `row_id=274629`), while Model 2 resolves double-negation temporal scope (`didn't recognize ... until`, `row_id=125205`) and negated false friends (`sympathetic`, `row_id=52770`) cleanly.
3. **Terminology:** Model 2 fixes political/journalistic false friends from Model 1 (`cosmetic reforms`, `veneer of democracy`, `sham elections` in `row_id=182007`; `suppress` → `réprimer` in `132884`; `pro-whaling` → `pro-baleinière` in `307739`).
4. **Word Order:** Both models calque English zero-relativizer syntax (`row_id=83736`), omitting obligatory French `que`; Model 2 resolves English head-final noun stacking (`row_id=6315`) and run-on clause boundaries (`row_id=125561`).
5. **Meaning Preservation:** Both models suffer comparative ellipsis collapse (`more interested in us than we are in it` → `plus à nous qu'à nous`, `row_id=170332`), and Model 2 silently drops a 15-word clause on a long 73-word sentence (`row_id=45287`).

---

## Project Structure

```text
MT-Audit/
├── .github/
│   └── workflows/
│       └── ci.yml             # GitHub Actions CI running pytest on Python 3.11 / 3.12
├── .streamlit/
│   └── config.toml            # Streamlit dark theme & telemetry opt-out
├── outputs/                   # Precomputed reproducible artifacts (tracked for Cloud deploy)
│   ├── sample_ids.csv         # N=500 deterministic sample with raw row_ids (seed=42)
│   ├── translations.parquet   # Cached Model 1 & Model 2 translations + sentence scores
│   ├── metrics.json           # Corpus BLEU/chrF/chrF++, bootstrap CIs, & typography ablation
│   ├── error_candidates.csv   # 116 curated error & model-divergence candidates
│   └── error_candidates.json  # Structured JSON mirror of error candidates
├── src/
│   ├── __init__.py
│   ├── config.py              # Centralized model IDs, paths, & .env / env-var settings
│   ├── data_loader.py         # Dataset loading, cleaning, filtering, & seeded sampling
│   ├── translate.py           # Auto-device batched inference + incremental Parquet caching
│   ├── evaluate.py            # SacreBLEU corpus/sentence scoring & paired bootstrap tests
│   └── error_analysis.py      # Diagnostic tagging & candidate extraction
├── tests/
│   ├── test_pipeline.py       # Unit & generated-artifact tests
│   ├── test_config.py         # Settings, .env, & CLI override tests
│   └── test_app.py            # Streamlit AppTest UI & lazy-loading smoke tests
├── .env.example               # Example environment configuration template
├── .gitignore
├── app.py                     # 3-tab interactive Streamlit dashboard (MT-Audit)
├── LICENSE                    # MIT (code) + CC BY 3.0 (Global Voices data attribution)
├── main.py                    # End-to-end CLI pipeline runner
├── REPORT.md                  # Full evaluation & error analysis report
└── requirements.txt           # CPU-compatible Python dependencies
```

---

## Quickstart

### 1. Clone & Install
```bash
git clone https://github.com/abg11hani235-commits/MT-Audit.git
cd MT-Audit
pip install -r requirements.txt
```

### 2. Launch the Interactive Dashboard
Precomputed `outputs/` artifacts are included in the repository so the dashboard boots immediately:
```bash
streamlit run app.py
```
- **Tab 1 — Evaluation Dashboard:** Corpus KPI cards (`st.metric`), paired bootstrap p-values, typography-normalization ablation chart, and sentence-level `ΔchrF` distribution.
- **Tab 2 — Error Analysis Explorer:** Filter `116` curated error candidates by category (`named_entities`, `negation`, `terminology`, `word_order`, `meaning_preservation`), selection reason, score threshold, and keyword search with side-by-side comparison cards.
- **Tab 3 — Live Model Comparison:** Lazy-loads `Helsinki-NLP/opus-mt-en-fr` and `Helsinki-NLP/opus-mt-tc-big-en-fr` via `@st.cache_resource` only when **Translate & Compare** is clicked, scoring optional French references live with `sacrebleu`.

### 3. Re-Run the Evaluation Pipeline (CLI)
Copy `.env.example` to `.env` if you want to customize `MT_SAMPLE_SIZE`, `MT_SEED`, `MT_DEVICE`, `MT_OUTPUT_DIR`, or `HF_TOKEN`, or pass explicit CLI flags (CLI flags always take precedence):
```bash
python main.py --sample-size 500 --seed 42
```
Use `--force-translate` to bypass `outputs/translations.parquet` and re-run inference from scratch.

### 4. Run Tests
```bash
pytest -v tests/
```

---

## Deploying to Streamlit Community Cloud
1. Push this repository to `https://github.com/abg11hani235-commits/MT-Audit`.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), click **New app** and select:
   - **Repository:** `abg11hani235-commits/MT-Audit`
   - **Branch:** `main`
   - **Main file path:** `app.py`
3. Deploy — Tab 1 and Tab 2 load directly from the committed `outputs/` artifacts with low startup memory, and Tab 3 lazy-loads MarianMT models on demand.

---

## Attribution & License

- **Code License:** Source code in this repository is licensed under the [MIT License](LICENSE).
- **Dataset Attribution:** Parallel English–French journalistic segments are drawn from the **Parallel Global Voices** corpus, originally created and translated by volunteer contributors at [**Global Voices**](https://globalvoices.org/), compiled by the Institute for Language and Speech Processing (ILSP; Prokopidis et al., 2015), and hosted on Hugging Face as [`Nicolas-BZRD/Parallel_Global_Voices_English_French`](https://huggingface.co/datasets/Nicolas-BZRD/Parallel_Global_Voices_English_French).
- **Dataset License:** Content from Global Voices is used and attributed under the [**Creative Commons Attribution 3.0 Unported (CC BY 3.0)**](https://creativecommons.org/licenses/by/3.0/) license.
- **Model Attribution:** Evaluated models (`Helsinki-NLP/opus-mt-en-fr` and `Helsinki-NLP/opus-mt-tc-big-en-fr`) are part of the OPUS-MT project (Tiedemann & Thottingal, 2020; CC BY 4.0).
