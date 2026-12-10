"""Batched neural machine translation inference with device auto-detection and disk caching."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from transformers import MarianMTModel, MarianTokenizer

from src.config import DEFAULT_MODEL1, DEFAULT_MODEL2, load_settings


def detect_device(requested: str = "auto") -> torch.device:
    """Auto-detect CUDA or MPS GPU and cleanly fall back to CPU."""
    req = (requested or "auto").strip().lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    if req.startswith("cuda") and not torch.cuda.is_available():
        print(f"[translate] Requested device '{requested}' unavailable; falling back to cpu.")
        return torch.device("cpu")
    if req == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        print("[translate] Requested device 'mps' unavailable; falling back to cpu.")
        return torch.device("cpu")

    return torch.device(req)


def translate_texts(
    texts: list[str],
    model_name: str,
    device: torch.device,
    batch_size: int = 16,
    num_beams: int = 4,
    max_length: int = 512,
    hf_token: str | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Run length-sorted batched MarianMT translation and return predictions + runtime metadata."""
    if not texts:
        return [], {
            "model_name": model_name,
            "device": str(device),
            "dtype": "float32",
            "batch_size": int(batch_size),
            "num_beams": int(num_beams),
            "num_sentences": 0,
            "load_seconds": 0.0,
            "inference_seconds": 0.0,
            "elapsed_seconds": 0.0,
            "sentences_per_sec": 0.0,
        }

    # Explicitly enforce float32 on CPU/MPS even when model config specifies float16
    # (e.g., Helsinki-NLP/opus-mt-tc-big-en-fr) to avoid slow/unsupported CPU half ops.
    target_dtype = torch.float16 if device.type == "cuda" else torch.float32
    resolved_token = hf_token if hf_token is not None else load_settings().hf_token
    auth_kwargs: dict[str, Any] = {"token": resolved_token} if resolved_token else {}

    t_load = time.perf_counter()
    print(f"[translate] Loading {model_name} on {device} ({target_dtype})...")
    tokenizer = MarianTokenizer.from_pretrained(model_name, **auth_kwargs)
    try:
        model = MarianMTModel.from_pretrained(model_name, dtype=target_dtype, **auth_kwargs)
    except TypeError:
        model = MarianMTModel.from_pretrained(model_name, torch_dtype=target_dtype, **auth_kwargs)
    model = model.to(device=device, dtype=target_dtype)
    model.eval()
    load_seconds = round(time.perf_counter() - t_load, 3)
    print(f"[translate] Loaded {model_name} in {load_seconds:.2f}s.")

    # Length-sort inputs to minimize padding waste across batches, then restore original order.
    indexed_pairs = sorted(enumerate(texts), key=lambda pair: len(pair[1]), reverse=True)
    predictions = [""] * len(texts)
    total_batches = (len(indexed_pairs) + batch_size - 1) // batch_size

    t_inf = time.perf_counter()
    with torch.inference_mode():
        for batch_idx, start in enumerate(range(0, len(indexed_pairs), batch_size), start=1):
            chunk = indexed_pairs[start : start + batch_size]
            orig_indices = [idx for idx, _ in chunk]
            batch_texts = [txt for _, txt in chunk]

            encoded = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            encoded = {k: v.to(device) for k, v in encoded.items()}

            generated_ids = model.generate(
                **encoded,
                num_beams=num_beams,
                max_length=max_length,
            )
            decoded = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)

            for orig_idx, text_out in zip(orig_indices, decoded):
                predictions[orig_idx] = text_out.strip()

            if batch_idx == 1 or batch_idx % 4 == 0 or batch_idx == total_batches:
                elapsed = time.perf_counter() - t_inf
                done = min(start + batch_size, len(indexed_pairs))
                print(
                    f"[translate] {model_name}: batch {batch_idx}/{total_batches} "
                    f"({done}/{len(indexed_pairs)} sentences, {elapsed:.1f}s)"
                )

    inference_seconds = round(time.perf_counter() - t_inf, 3)
    total_elapsed = round(load_seconds + inference_seconds, 3)
    sps = round(len(texts) / inference_seconds, 3) if inference_seconds > 0 else 0.0

    del model
    del tokenizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    meta: dict[str, Any] = {
        "model_name": model_name,
        "device": str(device),
        "dtype": str(target_dtype).replace("torch.", ""),
        "batch_size": int(batch_size),
        "num_beams": int(num_beams),
        "num_sentences": int(len(texts)),
        "load_seconds": load_seconds,
        "inference_seconds": inference_seconds,
        "elapsed_seconds": total_elapsed,
        "sentences_per_sec": sps,
    }
    return predictions, meta


def _cache_aligned(cached_df: pd.DataFrame, sample_df: pd.DataFrame) -> bool:
    """Verify cached Parquet has exact same row_id sequence and English source texts."""
    if len(cached_df) != len(sample_df):
        return False
    required = {"row_id", "en"}
    if not required.issubset(cached_df.columns):
        return False
    return bool(
        cached_df["row_id"].tolist() == sample_df["row_id"].tolist()
        and cached_df["en"].tolist() == sample_df["en"].tolist()
    )


def run_or_load_translations(
    sample_df: pd.DataFrame,
    model1_name: str = DEFAULT_MODEL1,
    model2_name: str = DEFAULT_MODEL2,
    cache_path: str | Path = "outputs/translations.parquet",
    device_str: str = "auto",
    batch_size: int | None = None,
    num_beams: int = 4,
    force_retranslate: bool = False,
    hf_token: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run batched inference for both models with incremental disk caching."""
    resolved_token = hf_token if hf_token is not None else load_settings().hf_token
    device = detect_device(device_str)
    resolved_batch_size = (
        int(batch_size)
        if batch_size is not None
        else (32 if device.type in ("cuda", "mps") else 16)
    )

    cache_file = Path(cache_path)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    meta_file = cache_file.parent / "translation_meta.json"

    df = sample_df.copy()
    df["model1_name"] = model1_name
    df["model2_name"] = model2_name

    saved_meta: dict[str, Any] = {}
    if meta_file.exists():
        try:
            saved_meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:
            saved_meta = {}

    have_m1 = False
    have_m2 = False
    if cache_file.exists() and not force_retranslate:
        try:
            cached = pd.read_parquet(cache_file)
            if _cache_aligned(cached, sample_df):
                if (
                    "hyp_model1" in cached.columns
                    and "model1_name" in cached.columns
                    and str(cached["model1_name"].iloc[0]) == model1_name
                    and cached["hyp_model1"].notna().all()
                    and (cached["hyp_model1"].astype(str).str.strip() != "").all()
                ):
                    df["hyp_model1"] = cached["hyp_model1"].astype(str)
                    have_m1 = True

                if (
                    "hyp_model2" in cached.columns
                    and "model2_name" in cached.columns
                    and str(cached["model2_name"].iloc[0]) == model2_name
                    and cached["hyp_model2"].notna().all()
                    and (cached["hyp_model2"].astype(str).str.strip() != "").all()
                ):
                    df["hyp_model2"] = cached["hyp_model2"].astype(str)
                    have_m2 = True
            else:
                print("[translate] Existing cache misaligned with sample; regenerating.")
        except Exception as exc:
            print(f"[translate] Failed to read cache ({exc}); regenerating.")

    texts = df["en"].astype(str).tolist()

    if have_m1:
        print(f"[translate] Reusing cached Model 1 translations ({model1_name}) from {cache_file}")
        m1_meta = dict(saved_meta.get("model1", {}))
        m1_meta["from_cache"] = True
    else:
        hyps1, m1_meta = translate_texts(
            texts,
            model_name=model1_name,
            device=device,
            batch_size=resolved_batch_size,
            num_beams=num_beams,
            hf_token=resolved_token,
        )
        m1_meta["from_cache"] = False
        df["hyp_model1"] = hyps1
        df.to_parquet(cache_file, index=False)

    if have_m2:
        print(f"[translate] Reusing cached Model 2 translations ({model2_name}) from {cache_file}")
        m2_meta = dict(saved_meta.get("model2", {}))
        m2_meta["from_cache"] = True
    else:
        hyps2, m2_meta = translate_texts(
            texts,
            model_name=model2_name,
            device=device,
            batch_size=resolved_batch_size,
            num_beams=num_beams,
            hf_token=resolved_token,
        )
        m2_meta["from_cache"] = False
        df["hyp_model2"] = hyps2
        df.to_parquet(cache_file, index=False)

    runtime_meta: dict[str, Any] = {
        "device": str(device),
        "device_name": (
            torch.cuda.get_device_name(0)
            if device.type == "cuda"
            else ("Apple MPS" if device.type == "mps" else "CPU")
        ),
        "batch_size": resolved_batch_size,
        "num_beams": int(num_beams),
        "cache_path": str(cache_file),
        "model1": m1_meta,
        "model2": m2_meta,
    }
    meta_file.write_text(
        json.dumps(runtime_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return df, runtime_meta
