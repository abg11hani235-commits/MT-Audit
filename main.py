"""End-to-end Machine Translation Evaluation and Error Analysis runner."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from src.config import Settings, load_settings
from src.data_loader import (
    clean_and_filter_dataset,
    load_raw_dataset,
    sample_dataset,
)
from src.error_analysis import extract_error_candidates
from src.evaluate import evaluate_models


def parse_args(
    argv: Sequence[str] | None = None,
    settings: Settings | None = None,
) -> argparse.Namespace:
    """Parse command-line options with env-var defaults from src.config."""
    cfg = settings or load_settings()
    parser = argparse.ArgumentParser(
        description="Evaluate English-to-French NMT models on Parallel Global Voices."
    )
    parser.add_argument("--dataset", default=cfg.dataset_name)
    parser.add_argument("--sample-size", type=int, default=cfg.sample_size)
    parser.add_argument("--seed", type=int, default=cfg.seed)
    parser.add_argument("--model1", default=cfg.model1_name)
    parser.add_argument("--model2", default=cfg.model2_name)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-beams", type=int, default=cfg.num_beams)
    parser.add_argument("--device", default=cfg.device, choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--output-dir", default=str(cfg.output_dir))
    parser.add_argument(
        "--force-translate",
        action="store_true",
        help="Re-run translation inference even if cached translations.parquet exists.",
    )
    return parser.parse_args(argv)


def main() -> int:
    """Run data loading, translation, evaluation, and error candidate extraction."""
    settings = load_settings()
    args = parse_args(settings=settings)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sample_csv = out_dir / "sample_ids.csv"
    translations_pq = out_dir / "translations.parquet"
    metrics_json = out_dir / "metrics.json"
    error_csv = out_dir / "error_candidates.csv"
    error_json = out_dir / "error_candidates.json"

    print(f"[1/4] Loading dataset: {args.dataset}")
    raw_df = load_raw_dataset(args.dataset)
    filtered_df, filter_stats = clean_and_filter_dataset(raw_df)
    print(
        f"[1/4] Raw rows: {filter_stats['raw_count']:,} | "
        f"Filtered unique rows: {filter_stats['post_dedup_count']:,}"
    )

    sample_df = sample_dataset(
        filtered_df=filtered_df,
        sample_size=args.sample_size,
        seed=args.seed,
        output_csv_path=sample_csv,
    )
    print(f"[1/4] Saved N={len(sample_df)} sample rows (seed={args.seed}) to {sample_csv}")

    print(f"[2/4] Translating with Model 1 ({args.model1}) and Model 2 ({args.model2})...")
    from src.translate import run_or_load_translations

    translated_df, translation_meta = run_or_load_translations(
        sample_df=sample_df,
        model1_name=args.model1,
        model2_name=args.model2,
        cache_path=translations_pq,
        device_str=args.device,
        batch_size=args.batch_size,
        num_beams=args.num_beams,
        force_retranslate=args.force_translate,
        hf_token=settings.hf_token,
    )

    run_metadata = {
        "dataset": {
            "name": args.dataset,
            "seed": int(args.seed),
            "sample_size": int(args.sample_size),
            **filter_stats,
        },
        "translation": translation_meta,
    }

    print("[3/4] Computing corpus & sentence-level sacrebleu metrics...")
    scored_df, metrics_payload = evaluate_models(
        df=translated_df,
        run_metadata=run_metadata,
        output_metrics_path=metrics_json,
        translations_parquet_path=translations_pq,
    )

    print("[4/4] Extracting error analysis candidates...")
    candidates_df = extract_error_candidates(
        scored_df=scored_df,
        output_csv_path=error_csv,
        output_json_path=error_json,
    )

    m1 = metrics_payload["model1"]["corpus"]
    m2 = metrics_payload["model2"]["corpus"]
    comp = metrics_payload["comparison_m2_minus_m1"]

    print("\n=== Corpus Evaluation Summary ===")
    print(f"Model 1 ({args.model1}):")
    print(f"  BLEU   : {m1['bleu']['score']:.2f}  | {m1['bleu']['signature']}")
    print(f"  chrF   : {m1['chrf']['score']:.2f}  | {m1['chrf']['signature']}")
    print(f"  chrF++ : {m1['chrfpp']['score']:.2f}  | {m1['chrfpp']['signature']}")
    print(f"Model 2 ({args.model2}):")
    print(f"  BLEU   : {m2['bleu']['score']:.2f}  | {m2['bleu']['signature']}")
    print(f"  chrF   : {m2['chrf']['score']:.2f}  | {m2['chrf']['signature']}")
    print(f"  chrF++ : {m2['chrfpp']['score']:.2f}  | {m2['chrfpp']['signature']}")
    print(
        f"Delta (M2 - M1): BLEU {comp['bleu_diff_m2_minus_m1']:+.2f}, "
        f"chrF {comp['chrf_diff_m2_minus_m1']:+.2f}, "
        f"chrF++ {comp['chrfpp_diff_m2_minus_m1']:+.2f}"
    )
    print(f"Extracted {len(candidates_df)} candidate rows -> {error_csv}")
    print("Artifacts ready:")
    for path in (sample_csv, translations_pq, metrics_json, error_csv, error_json):
        print(f"  - {path} ({path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
