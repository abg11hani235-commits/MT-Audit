"""Unit and artifact verification tests for the MT evaluation pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.data_loader import clean_and_filter_dataset, sample_dataset
from src.error_analysis import diagnose_row, extract_error_candidates
from src.evaluate import compute_corpus_metrics, compute_sentence_metrics


def _build_synthetic_raw_df() -> pd.DataFrame:
    rows = [
        {"en": "The government announced new economic reforms in Paris.", "fr": "Le gouvernement a annoncé de nouvelles réformes économiques à Paris."},
        {"en": "Journalists did not attend the press conference yesterday.", "fr": "Les journalistes n'ont pas assisté à la conférence de presse hier."},
        {"en": "Community radio stations connect rural villages across Senegal.", "fr": "Les stations de radio communautaires relient les villages ruraux au Sénégal."},
        {"en": "Local activists documented internet censorship during elections.", "fr": "Les militants locaux ont documenté la censure d'Internet pendant les élections."},
        {"en": "Water shortages affected thousands of families in northern Peru.", "fr": "Les pénuries d'eau ont touché des milliers de familles dans le nord du Pérou."},
        {"en": "   ", "fr": "Vide"},
        {"en": "Short", "fr": "Court"},
        {"en": "Identical text here now", "fr": "Identical text here now"},
        {"en": "Duplicate sentence for testing deduplication behavior here.", "fr": "Phrase en double pour tester la déduplication ici."},
        {"en": "Duplicate sentence for testing deduplication behavior here.", "fr": "Phrase en double pour tester la déduplication ici."},
    ]
    df = pd.DataFrame(rows)
    df["row_id"] = list(range(len(df)))
    return df


def test_clean_filter_and_reproducible_sampling(tmp_path: Path) -> None:
    raw = _build_synthetic_raw_df()
    filtered, stats = clean_and_filter_dataset(raw)

    assert stats["raw_count"] == 10
    assert stats["post_dedup_count"] == 6
    assert len(filtered) == 6
    # Identical, short, empty, and duplicate rows should be removed
    assert 5 not in filtered["row_id"].tolist()
    assert 6 not in filtered["row_id"].tolist()
    assert 7 not in filtered["row_id"].tolist()

    s1 = sample_dataset(filtered, sample_size=4, seed=42, output_csv_path=tmp_path / "s1.csv")
    s2 = sample_dataset(filtered, sample_size=4, seed=42, output_csv_path=tmp_path / "s2.csv")

    assert s1["row_id"].tolist() == s2["row_id"].tolist()
    assert s1["seed"].unique().tolist() == [42]
    assert (tmp_path / "s1.csv").exists()


def test_corpus_and_sentence_metrics_wrappers() -> None:
    refs = [
        "Le gouvernement a annoncé de nouvelles réformes économiques à Paris.",
        "Les journalistes n'ont pas assisté à la conférence de presse hier.",
    ]
    hyps_exact = list(refs)
    hyps_perturbed = [
        "Le gouvernement a annoncé des réformes économiques à Lyon.",
        "Les journalistes ont assisté à la conférence de presse hier.",
    ]

    exact_metrics = compute_corpus_metrics(hyps_exact, refs)
    pert_metrics = compute_corpus_metrics(hyps_perturbed, refs)

    assert exact_metrics["bleu"]["score"] == pytest.approx(100.0, abs=1e-3)
    assert exact_metrics["chrf"]["score"] == pytest.approx(100.0, abs=1e-3)
    assert exact_metrics["chrfpp"]["score"] == pytest.approx(100.0, abs=1e-3)
    assert "BLEU" in exact_metrics["bleu"]["signature"] or "nrefs:" in exact_metrics["bleu"]["signature"]
    assert pert_metrics["bleu"]["score"] < exact_metrics["bleu"]["score"]
    assert pert_metrics["chrf"]["score"] < exact_metrics["chrf"]["score"]

    df = pd.DataFrame(
        {
            "sample_idx": [0, 1],
            "row_id": [0, 1],
            "en": [
                "The government announced new economic reforms in Paris.",
                "Journalists did not attend the press conference yesterday.",
            ],
            "fr": refs,
            "hyp_model1": hyps_perturbed,
            "hyp_model2": hyps_exact,
            "en_word_count": [8, 8],
            "fr_word_count": [10, 11],
        }
    )
    scored = compute_sentence_metrics(df)
    assert {"m1_bleu", "m1_chrf", "m2_bleu", "m2_chrf", "delta_chrf", "m1_m2_agreement_chrf"}.issubset(
        scored.columns
    )
    assert (scored["delta_chrf"] > 0).all()


def test_error_diagnostics_and_extraction(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "sample_idx": [0, 1, 2],
            "row_id": [10, 20, 30],
            "en": [
                "Activists in Nairobi did not support the bill.",
                "Telecommunications infrastructure requires long-term investment.",
                "Citizens protested peacefully in the capital.",
            ],
            "fr": [
                "Les militants à Nairobi n'ont pas soutenu le projet de loi.",
                "L'infrastructure des télécommunications nécessite un investissement à long terme.",
                "Les citoyens ont manifesté pacifiquement dans la capitale.",
            ],
            "hyp_model1": [
                "Les militants ont soutenu le projet de loi.",  # misses Nairobi & negation
                "Infrastructure des télécommunications demande investissement.",
                "Dans la capitale pacifiquement citoyens manifesté.",
            ],
            "hyp_model2": [
                "Les militants à Nairobi n'ont pas soutenu le projet de loi.",
                "L'infrastructure des télécommunications exige un investissement à long terme.",
                "Les citoyens ont manifesté pacifiquement dans la capitale.",
            ],
            "en_word_count": [8, 6, 6],
            "fr_word_count": [11, 10, 8],
        }
    )
    scored = compute_sentence_metrics(df)
    flags_row0 = diagnose_row(scored.iloc[0])
    assert "named_entities" in flags_row0
    assert "negation" in flags_row0

    out_csv = tmp_path / "error_candidates.csv"
    out_json = tmp_path / "error_candidates.json"
    cands = extract_error_candidates(scored, output_csv_path=out_csv, output_json_path=out_json)
    assert out_csv.exists() and out_json.exists()
    assert len(cands) >= 1
    assert "selection_reasons" in cands.columns
    assert "diagnostic_flags" in cands.columns


def test_generated_pipeline_artifacts_if_present() -> None:
    out_dir = Path("outputs")
    sample_csv = out_dir / "sample_ids.csv"
    trans_pq = out_dir / "translations.parquet"
    metrics_json = out_dir / "metrics.json"
    err_csv = out_dir / "error_candidates.csv"

    if not sample_csv.exists():
        pytest.skip("Pipeline artifacts not generated yet.")

    sample_df = pd.read_csv(sample_csv)
    trans_df = pd.read_parquet(trans_pq)
    metrics = json.loads(metrics_json.read_text(encoding="utf-8"))
    err_df = pd.read_csv(err_csv)

    assert len(sample_df) == metrics["sample_size"]
    assert len(trans_df) == len(sample_df)
    assert sample_df["row_id"].tolist() == trans_df["row_id"].tolist()
    assert not trans_df["hyp_model1"].isna().any()
    assert not trans_df["hyp_model2"].isna().any()
    assert "bleu" in metrics["model1"]["corpus"]
    assert "chrf" in metrics["model1"]["corpus"]
    assert "chrfpp" in metrics["model1"]["corpus"]
    assert "bleu" in metrics["model2"]["corpus"]
    assert "chrf" in metrics["model2"]["corpus"]
    assert len(err_df) > 0
