"""Unit tests for centralized configuration and environment-variable overrides."""

from __future__ import annotations

from pathlib import Path

import pytest

from main import parse_args
from src.config import (
    DEFAULT_DATASET_NAME,
    DEFAULT_DEVICE,
    DEFAULT_MODEL1,
    DEFAULT_MODEL2,
    DEFAULT_SAMPLE_SIZE,
    DEFAULT_SEED,
    PROJECT_ROOT,
    load_settings,
)


def test_load_settings_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "HF_TOKEN",
        "MT_SAMPLE_SIZE",
        "MT_SEED",
        "MT_DEVICE",
        "MT_OUTPUT_DIR",
        "MT_DATASET_NAME",
        "MT_MODEL1",
        "MT_MODEL2",
        "MT_NUM_BEAMS",
    ):
        monkeypatch.delenv(var, raising=False)

    settings = load_settings(env_file=tmp_path / "nonexistent.env")
    assert settings.dataset_name == DEFAULT_DATASET_NAME
    assert settings.model1_name == DEFAULT_MODEL1
    assert settings.model2_name == DEFAULT_MODEL2
    assert settings.sample_size == DEFAULT_SAMPLE_SIZE
    assert settings.seed == DEFAULT_SEED
    assert settings.device == DEFAULT_DEVICE
    assert settings.output_dir == PROJECT_ROOT / "outputs"
    assert settings.hf_token is None
    assert settings.metrics_path == settings.output_dir / "metrics.json"


def test_env_overrides_dotenv_and_cli_overrides_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "\n".join(
            [
                "# Sample config",
                "HF_TOKEN=hf_from_dotenv",
                "MT_SAMPLE_SIZE=250",
                "MT_SEED=7",
                "MT_DEVICE=cpu",
                "MT_OUTPUT_DIR=custom_out",
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("MT_SAMPLE_SIZE", "125")
    monkeypatch.setenv("HF_TOKEN", "hf_from_env")
    monkeypatch.delenv("MT_SEED", raising=False)
    monkeypatch.delenv("MT_DEVICE", raising=False)
    monkeypatch.delenv("MT_OUTPUT_DIR", raising=False)

    settings = load_settings(env_file=dotenv)
    assert settings.sample_size == 125
    assert settings.hf_token == "hf_from_env"
    assert settings.seed == 7
    assert settings.device == "cpu"
    assert settings.output_dir == PROJECT_ROOT / "custom_out"

    # CLI flags must override env defaults cleanly
    args_default = parse_args([], settings=settings)
    assert args_default.sample_size == 125
    assert args_default.seed == 7
    assert args_default.device == "cpu"

    args_override = parse_args(
        ["--sample-size", "50", "--seed", "99", "--device", "auto", "--output-dir", "outputs"],
        settings=settings,
    )
    assert args_override.sample_size == 50
    assert args_override.seed == 99
    assert args_override.device == "auto"
    assert args_override.output_dir == "outputs"
