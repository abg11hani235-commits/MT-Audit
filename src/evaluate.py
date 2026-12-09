"""Corpus-level and sentence-level MT evaluation using sacrebleu."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sacrebleu.metrics import BLEU, CHRF


def compute_corpus_metrics(
    hypotheses: list[str], references: list[str]
) -> dict[str, Any]:
    """Compute corpus-level BLEU, chrF, and chrF++ with sacrebleu signatures."""
    if len(hypotheses) != len(references):
        raise ValueError(
            f"Length mismatch: {len(hypotheses)} hypotheses vs {len(references)} references"
        )

    bleu_metric = BLEU()
    chrf_metric = CHRF(char_order=6, word_order=0, beta=2)
    chrfpp_metric = CHRF(char_order=6, word_order=2, beta=2)

    bleu_res = bleu_metric.corpus_score(hypotheses, [references])
    chrf_res = chrf_metric.corpus_score(hypotheses, [references])
    chrfpp_res = chrfpp_metric.corpus_score(hypotheses, [references])

    return {
        "bleu": {
            "score": round(float(bleu_res.score), 4),
            "bp": round(float(bleu_res.bp), 6),
            "precisions": [round(float(p), 4) for p in bleu_res.precisions],
            "sys_len": int(bleu_res.sys_len),
            "ref_len": int(bleu_res.ref_len),
            "length_ratio": round(
                float(bleu_res.sys_len) / float(bleu_res.ref_len)
                if bleu_res.ref_len > 0
                else 0.0,
                4,
            ),
            "formatted": str(bleu_res),
            "signature": str(bleu_metric.get_signature()),
        },
        "chrf": {
            "score": round(float(chrf_res.score), 4),
            "formatted": str(chrf_res),
            "signature": str(chrf_metric.get_signature()),
        },
        "chrfpp": {
            "score": round(float(chrfpp_res.score), 4),
            "formatted": str(chrfpp_res),
            "signature": str(chrfpp_metric.get_signature()),
        },
    }


def compute_sentence_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute sentence-level BLEU, chrF, chrF++, deltas, and inter-model agreement."""
    required = {"fr", "hyp_model1", "hyp_model2"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for scoring: {sorted(missing)}")

    sent_bleu = BLEU(effective_order=True)
    sent_chrf = CHRF(char_order=6, word_order=0, beta=2)
    sent_chrfpp = CHRF(char_order=6, word_order=2, beta=2)

    refs = df["fr"].astype(str).tolist()
    hyps1 = df["hyp_model1"].astype(str).tolist()
    hyps2 = df["hyp_model2"].astype(str).tolist()

    m1_bleu: list[float] = []
    m1_chrf: list[float] = []
    m1_chrfpp: list[float] = []
    m2_bleu: list[float] = []
    m2_chrf: list[float] = []
    m2_chrfpp: list[float] = []
    agreement_chrf: list[float] = []

    for ref, h1, h2 in zip(refs, hyps1, hyps2):
        m1_bleu.append(float(sent_bleu.sentence_score(h1, [ref]).score))
        m1_chrf.append(float(sent_chrf.sentence_score(h1, [ref]).score))
        m1_chrfpp.append(float(sent_chrfpp.sentence_score(h1, [ref]).score))

        m2_bleu.append(float(sent_bleu.sentence_score(h2, [ref]).score))
        m2_chrf.append(float(sent_chrf.sentence_score(h2, [ref]).score))
        m2_chrfpp.append(float(sent_chrfpp.sentence_score(h2, [ref]).score))

        agreement_chrf.append(float(sent_chrf.sentence_score(h1, [h2]).score))

    scored = df.copy()
    scored["m1_bleu"] = np.round(m1_bleu, 4)
    scored["m1_chrf"] = np.round(m1_chrf, 4)
    scored["m1_chrfpp"] = np.round(m1_chrfpp, 4)
    scored["m2_bleu"] = np.round(m2_bleu, 4)
    scored["m2_chrf"] = np.round(m2_chrf, 4)
    scored["m2_chrfpp"] = np.round(m2_chrfpp, 4)
    scored["delta_bleu"] = np.round(scored["m2_bleu"] - scored["m1_bleu"], 4)
    scored["delta_chrf"] = np.round(scored["m2_chrf"] - scored["m1_chrf"], 4)
    scored["delta_chrfpp"] = np.round(scored["m2_chrfpp"] - scored["m1_chrfpp"], 4)
    scored["m1_m2_agreement_chrf"] = np.round(agreement_chrf, 4)
    return scored


def _summarize_series(values: pd.Series) -> dict[str, float]:
    """Compute descriptive summary statistics for a numeric series."""
    q25, q50, q75 = np.percentile(values.to_numpy(dtype=float), [25, 50, 75])
    return {
        "mean": round(float(values.mean()), 4),
        "std": round(float(values.std(ddof=1)) if len(values) > 1 else 0.0, 4),
        "min": round(float(values.min()), 4),
        "q25": round(float(q25), 4),
        "median": round(float(q50), 4),
        "q75": round(float(q75), 4),
        "iqr": round(float(q75 - q25), 4),
        "max": round(float(values.max()), 4),
    }


def compute_paired_bootstrap_summary(
    df: pd.DataFrame, n_boot: int = 1000, seed: int = 42
) -> dict[str, Any]:
    """Compute paired bootstrap 95% CIs and two-sided p-values for Model 2 - Model 1."""
    n = len(df)
    if n == 0:
        return {}

    rng = np.random.default_rng(seed)
    idx_samples = rng.integers(0, n, size=(n_boot, n))

    def _bootstrap_diff(arr1: np.ndarray, arr2: np.ndarray) -> dict[str, float]:
        observed = float(np.mean(arr2 - arr1))
        diffs = np.mean(arr2[idx_samples] - arr1[idx_samples], axis=1)
        ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
        if observed >= 0:
            p_two_sided = float(2.0 * min(np.mean(diffs <= 0.0), 0.5))
        else:
            p_two_sided = float(2.0 * min(np.mean(diffs >= 0.0), 0.5))
        return {
            "mean_diff_m2_minus_m1": round(observed, 4),
            "ci95_low": round(float(ci_low), 4),
            "ci95_high": round(float(ci_high), 4),
            "p_value_two_sided": round(max(p_two_sided, 1.0 / n_boot), 4),
        }

    m1_chrf = df["m1_chrf"].to_numpy(dtype=float)
    m2_chrf = df["m2_chrf"].to_numpy(dtype=float)
    m1_chrfpp = df["m1_chrfpp"].to_numpy(dtype=float)
    m2_chrfpp = df["m2_chrfpp"].to_numpy(dtype=float)
    m1_bleu = df["m1_bleu"].to_numpy(dtype=float)
    m2_bleu = df["m2_bleu"].to_numpy(dtype=float)

    # Also compute corpus-level paired bootstrap via sacrebleu PairedTest if small enough
    refs = df["fr"].astype(str).tolist()
    hyps1 = df["hyp_model1"].astype(str).tolist()
    hyps2 = df["hyp_model2"].astype(str).tolist()

    corpus_bleu_boot: dict[str, Any] = {}
    try:
        from sacrebleu.significance import PairedTest

        pt = PairedTest(
            [("model1", hyps1), ("model2", hyps2)],
            metrics={"BLEU": BLEU(), "chrF": CHRF(char_order=6, word_order=0, beta=2)},
            references=[refs],
            test_type="bs",
            n_samples=n_boot,
        )
        sigs, scores = pt()
        sys_names = scores.get("System", ["model1", "model2"])
        corpus_bleu_boot = {
            metric_name: {
                "signature": str(sigs.get(metric_name, "")),
                "systems": {
                    sys_name: {
                        "score": round(float(s.score), 4),
                        "p_value": round(float(s.p_value), 4)
                        if s.p_value is not None
                        else None,
                        "mean": round(float(s.mean), 4) if s.mean is not None else None,
                        "ci": round(float(s.ci), 4) if s.ci is not None else None,
                    }
                    for sys_name, s in zip(sys_names, sys_list)
                },
            }
            for metric_name, sys_list in scores.items()
            if metric_name != "System"
        }
    except Exception as exc:
        corpus_bleu_boot = {"error": str(exc)}

    return {
        "n_bootstrap": int(n_boot),
        "seed": int(seed),
        "sentence_chrf": _bootstrap_diff(m1_chrf, m2_chrf),
        "sentence_chrfpp": _bootstrap_diff(m1_chrfpp, m2_chrfpp),
        "sentence_bleu": _bootstrap_diff(m1_bleu, m2_bleu),
        "sacrebleu_corpus_paired_bs": corpus_bleu_boot,
    }


def evaluate_models(
    df: pd.DataFrame,
    run_metadata: dict[str, Any],
    output_metrics_path: str | Path = "outputs/metrics.json",
    translations_parquet_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run corpus + sentence evaluations, save metrics.json, and update Parquet scores."""
    scored_df = compute_sentence_metrics(df)

    if translations_parquet_path is not None:
        pq_path = Path(translations_parquet_path)
        pq_path.parent.mkdir(parents=True, exist_ok=True)
        scored_df.to_parquet(pq_path, index=False)

    refs = scored_df["fr"].astype(str).tolist()
    hyps1 = scored_df["hyp_model1"].astype(str).tolist()
    hyps2 = scored_df["hyp_model2"].astype(str).tolist()

    m1_corpus = compute_corpus_metrics(hyps1, refs)
    m2_corpus = compute_corpus_metrics(hyps2, refs)

    deltas = {
        "bleu_diff_m2_minus_m1": round(
            m2_corpus["bleu"]["score"] - m1_corpus["bleu"]["score"], 4
        ),
        "chrf_diff_m2_minus_m1": round(
            m2_corpus["chrf"]["score"] - m1_corpus["chrf"]["score"], 4
        ),
        "chrfpp_diff_m2_minus_m1": round(
            m2_corpus["chrfpp"]["score"] - m1_corpus["chrfpp"]["score"], 4
        ),
        "m2_win_rate_chrf": round(
            float((scored_df["delta_chrf"] > 0).mean()), 4
        ),
        "m2_loss_rate_chrf": round(
            float((scored_df["delta_chrf"] < 0).mean()), 4
        ),
        "tie_rate_chrf": round(
            float((scored_df["delta_chrf"] == 0).mean()), 4
        ),
    }

    def _norm_typography(text: str) -> str:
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

    refs_norm = [_norm_typography(t) for t in refs]
    hyps1_norm = [_norm_typography(t) for t in hyps1]
    hyps2_norm = [_norm_typography(t) for t in hyps2]
    m1_norm_corpus = compute_corpus_metrics(hyps1_norm, refs_norm)
    m2_norm_corpus = compute_corpus_metrics(hyps2_norm, refs_norm)

    typography_ablation = {
        "description": "Diagnostic corpus scores after normalizing curly apostrophes/quotes and NBSP to ASCII equivalents.",
        "curly_apostrophe_sentence_counts": {
            "reference_rows": int(sum("’" in t for t in refs)),
            "model1_rows": int(sum("’" in t for t in hyps1)),
            "model2_rows": int(sum("’" in t for t in hyps2)),
        },
        "model1_normalized": {
            "bleu": m1_norm_corpus["bleu"]["score"],
            "chrf": m1_norm_corpus["chrf"]["score"],
            "chrfpp": m1_norm_corpus["chrfpp"]["score"],
        },
        "model2_normalized": {
            "bleu": m2_norm_corpus["bleu"]["score"],
            "chrf": m2_norm_corpus["chrf"]["score"],
            "chrfpp": m2_norm_corpus["chrfpp"]["score"],
        },
        "normalized_diff_m2_minus_m1": {
            "bleu": round(m2_norm_corpus["bleu"]["score"] - m1_norm_corpus["bleu"]["score"], 4),
            "chrf": round(m2_norm_corpus["chrf"]["score"] - m1_norm_corpus["chrf"]["score"], 4),
            "chrfpp": round(m2_norm_corpus["chrfpp"]["score"] - m1_norm_corpus["chrfpp"]["score"], 4),
        },
    }

    metrics_payload: dict[str, Any] = {
        "dataset": run_metadata.get("dataset", {}),
        "translation": run_metadata.get("translation", {}),
        "sample_size": int(len(scored_df)),
        "model1": {
            "name": str(scored_df["model1_name"].iloc[0]),
            "corpus": m1_corpus,
            "sentence_summary": {
                "bleu": _summarize_series(scored_df["m1_bleu"]),
                "chrf": _summarize_series(scored_df["m1_chrf"]),
                "chrfpp": _summarize_series(scored_df["m1_chrfpp"]),
            },
        },
        "model2": {
            "name": str(scored_df["model2_name"].iloc[0]),
            "corpus": m2_corpus,
            "sentence_summary": {
                "bleu": _summarize_series(scored_df["m2_bleu"]),
                "chrf": _summarize_series(scored_df["m2_chrf"]),
                "chrfpp": _summarize_series(scored_df["m2_chrfpp"]),
            },
        },
        "comparison_m2_minus_m1": deltas,
        "paired_bootstrap": compute_paired_bootstrap_summary(scored_df),
        "typography_ablation_diagnostic": typography_ablation,
    }

    out_path = Path(output_metrics_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return scored_df, metrics_payload
