"""Centralized configuration, model IDs, default paths, and env-var overrides."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_DATASET_NAME = "Nicolas-BZRD/Parallel_Global_Voices_English_French"
DEFAULT_MODEL1 = "Helsinki-NLP/opus-mt-en-fr"
DEFAULT_MODEL2 = "Helsinki-NLP/opus-mt-tc-big-en-fr"
DEFAULT_SAMPLE_SIZE = 500
DEFAULT_SEED = 42
DEFAULT_NUM_BEAMS = 4
DEFAULT_DEVICE = "auto"
DEFAULT_OUTPUT_DIR = "outputs"
GITHUB_REPO_URL = "https://github.com/abg11hani235-commits/MT-Audit"

_ALLOWED_DEVICES = {"auto", "cpu", "cuda", "mps"}


def _parse_dotenv(path: Path) -> dict[str, str]:
    """Parse simple KEY=VALUE pairs from a .env file using Python stdlib only."""
    if not path.is_file():
        return {}
    parsed: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
            val = val[1:-1]
        if key:
            parsed[key] = val
    return parsed


@dataclass(frozen=True)
class Settings:
    """Typed runtime configuration resolved from environment variables and defaults."""

    dataset_name: str = DEFAULT_DATASET_NAME
    model1_name: str = DEFAULT_MODEL1
    model2_name: str = DEFAULT_MODEL2
    sample_size: int = DEFAULT_SAMPLE_SIZE
    seed: int = DEFAULT_SEED
    num_beams: int = DEFAULT_NUM_BEAMS
    device: str = DEFAULT_DEVICE
    output_dir: Path = PROJECT_ROOT / DEFAULT_OUTPUT_DIR
    hf_token: str | None = None

    @property
    def sample_ids_path(self) -> Path:
        return self.output_dir / "sample_ids.csv"

    @property
    def translations_path(self) -> Path:
        return self.output_dir / "translations.parquet"

    @property
    def metrics_path(self) -> Path:
        return self.output_dir / "metrics.json"

    @property
    def error_candidates_csv_path(self) -> Path:
        return self.output_dir / "error_candidates.csv"

    @property
    def error_candidates_json_path(self) -> Path:
        return self.output_dir / "error_candidates.json"

    @property
    def translation_meta_path(self) -> Path:
        return self.output_dir / "translation_meta.json"


def _parse_int(value: str, name: str, minimum: int | None = None) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"Invalid integer for {name}: {value!r}") from exc
    if minimum is not None and parsed < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {parsed}")
    return parsed


def load_settings(env_file: Path | str | None = None) -> Settings:
    """Resolve settings with precedence: os.environ > .env file > defaults."""
    dotenv_path = Path(env_file) if env_file is not None else (PROJECT_ROOT / ".env")
    dotenv_values = _parse_dotenv(dotenv_path)

    def _get(key: str, default: str = "") -> str:
        if key in os.environ:
            return os.environ[key].strip()
        if key in dotenv_values:
            return dotenv_values[key].strip()
        return default

    hf_token_raw = _get("HF_TOKEN", "")
    hf_token = hf_token_raw if hf_token_raw else None

    sample_size = _parse_int(
        _get("MT_SAMPLE_SIZE", str(DEFAULT_SAMPLE_SIZE)),
        "MT_SAMPLE_SIZE",
        minimum=1,
    )
    seed = _parse_int(_get("MT_SEED", str(DEFAULT_SEED)), "MT_SEED")
    num_beams = _parse_int(
        _get("MT_NUM_BEAMS", str(DEFAULT_NUM_BEAMS)),
        "MT_NUM_BEAMS",
        minimum=1,
    )

    device = _get("MT_DEVICE", DEFAULT_DEVICE).lower()
    if device not in _ALLOWED_DEVICES:
        raise ValueError(
            f"Unsupported MT_DEVICE={device!r}; expected one of {sorted(_ALLOWED_DEVICES)}"
        )

    out_raw = _get("MT_OUTPUT_DIR", DEFAULT_OUTPUT_DIR) or DEFAULT_OUTPUT_DIR
    out_candidate = Path(out_raw)
    output_dir = (
        out_candidate
        if out_candidate.is_absolute()
        else (PROJECT_ROOT / out_candidate)
    )

    dataset_name = _get("MT_DATASET_NAME", DEFAULT_DATASET_NAME) or DEFAULT_DATASET_NAME
    model1_name = _get("MT_MODEL1", DEFAULT_MODEL1) or DEFAULT_MODEL1
    model2_name = _get("MT_MODEL2", DEFAULT_MODEL2) or DEFAULT_MODEL2

    return Settings(
        dataset_name=dataset_name,
        model1_name=model1_name,
        model2_name=model2_name,
        sample_size=sample_size,
        seed=seed,
        num_beams=num_beams,
        device=device,
        output_dir=output_dir,
        hf_token=hf_token,
    )
