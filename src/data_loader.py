"""Dataset loading, cleaning, filtering, and reproducible sampling."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_DATASET_NAME = "Nicolas-BZRD/Parallel_Global_Voices_English_French"


def load_raw_dataset(dataset_name: str = DEFAULT_DATASET_NAME) -> pd.DataFrame:
    """Load the raw English-French dataset and attach 0-based raw row_id.

    Falls back to the Hugging Face Parquet API endpoint if ``datasets.load_dataset``
    fails due to cache/network issues.
    """
    try:
        from datasets import load_dataset

        ds = load_dataset(dataset_name, split="train")
        df = ds.to_pandas()
    except Exception as exc:
        print(
            f"[data_loader] datasets.load_dataset failed ({exc}); "
            "falling back to Hugging Face Parquet API..."
        )
        api_url = f"https://huggingface.co/api/datasets/{dataset_name}/parquet"
        with urllib.request.urlopen(api_url, timeout=30) as resp:
            parquet_info = json.loads(resp.read().decode("utf-8"))
        train_urls = parquet_info.get("default", {}).get("train", [])
        if not train_urls:
            raise RuntimeError(
                f"No train parquet files found for {dataset_name}: {parquet_info}"
            ) from exc
        frames = [pd.read_parquet(url) for url in train_urls]
        df = pd.concat(frames, ignore_index=True)

    missing_cols = {"en", "fr"} - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"Expected columns 'en' and 'fr' in dataset, missing: {sorted(missing_cols)}"
        )

    df = df[["en", "fr"]].copy()
    df["row_id"] = np.arange(len(df), dtype=np.int64)
    return df


def _normalize_outer_whitespace(series: pd.Series) -> pd.Series:
    """Normalize line breaks to spaces and trim outer whitespace only."""
    return (
        series.astype(str)
        .str.replace("\r\n", " ", regex=False)
        .str.replace("\r", " ", regex=False)
        .str.replace("\n", " ", regex=False)
        .str.strip()
    )


def clean_and_filter_dataset(
    df: pd.DataFrame,
    min_words: int = 4,
    max_words: int = 120,
    min_chars: int = 15,
    max_chars: int = 800,
    min_ratio: float = 0.4,
    max_ratio: float = 2.5,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean nulls/whitespace, filter length/ratio outliers, and deduplicate pairs."""
    raw_count = int(len(df))
    work = df.copy()
    if "row_id" not in work.columns:
        work["row_id"] = np.arange(len(work), dtype=np.int64)

    work = work.dropna(subset=["en", "fr"]).copy()
    work["en"] = _normalize_outer_whitespace(work["en"])
    work["fr"] = _normalize_outer_whitespace(work["fr"])

    non_empty_mask = (work["en"] != "") & (work["fr"] != "")
    work = work.loc[non_empty_mask].copy()
    post_nonempty_count = int(len(work))

    work["en_word_count"] = work["en"].str.split().str.len().astype(np.int64)
    work["fr_word_count"] = work["fr"].str.split().str.len().astype(np.int64)
    en_char_len = work["en"].str.len().astype(np.int64)
    fr_char_len = work["fr"].str.len().astype(np.int64)

    word_ratio = work["fr_word_count"] / work["en_word_count"].clip(lower=1)
    char_ratio = fr_char_len / en_char_len.clip(lower=1)

    valid_mask = (
        (work["en_word_count"] >= min_words)
        & (work["en_word_count"] <= max_words)
        & (work["fr_word_count"] >= min_words)
        & (work["fr_word_count"] <= max_words)
        & (en_char_len >= min_chars)
        & (en_char_len <= max_chars)
        & (fr_char_len >= min_chars)
        & (fr_char_len <= max_chars)
        & (word_ratio >= min_ratio)
        & (word_ratio <= max_ratio)
        & (char_ratio >= min_ratio)
        & (char_ratio <= max_ratio)
        & (work["en"].str.lower() != work["fr"].str.lower())
    )
    work = work.loc[valid_mask].copy()
    post_length_ratio_count = int(len(work))

    work = work.drop_duplicates(subset=["en", "fr"], keep="first").reset_index(drop=True)
    post_dedup_count = int(len(work))

    stats: dict[str, Any] = {
        "raw_count": raw_count,
        "post_nonempty_count": post_nonempty_count,
        "post_length_ratio_count": post_length_ratio_count,
        "post_dedup_count": post_dedup_count,
        "filtered_out_total": raw_count - post_dedup_count,
        "filter_params": {
            "min_words": min_words,
            "max_words": max_words,
            "min_chars": min_chars,
            "max_chars": max_chars,
            "min_ratio": min_ratio,
            "max_ratio": max_ratio,
        },
    }
    return work, stats


def sample_dataset(
    filtered_df: pd.DataFrame,
    sample_size: int = 500,
    seed: int = 42,
    output_csv_path: str | Path = "outputs/sample_ids.csv",
) -> pd.DataFrame:
    """Deterministically sample N rows and save exact row_id provenance to CSV."""
    if sample_size <= 0:
        raise ValueError(f"sample_size must be positive, got {sample_size}")
    if sample_size > len(filtered_df):
        raise ValueError(
            f"Requested sample_size={sample_size} exceeds filtered dataset size={len(filtered_df)}"
        )

    sampled = (
        filtered_df.sample(n=sample_size, random_state=seed)
        .reset_index(drop=True)
        .copy()
    )
    sampled["sample_idx"] = np.arange(len(sampled), dtype=np.int64)
    sampled["seed"] = np.int64(seed)

    cols = [
        "sample_idx",
        "row_id",
        "seed",
        "en",
        "fr",
        "en_word_count",
        "fr_word_count",
    ]
    sampled = sampled[cols]

    out_path = Path(output_csv_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sampled.to_csv(out_path, index=False, encoding="utf-8")
    return sampled
