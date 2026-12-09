"""Diagnostic error candidate extraction and categorization helpers."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

_EN_ENTITY_TOKEN_RE = re.compile(r"\b(?:[A-Z]{2,}|[A-Z][a-zA-ZÀ-ÿ'-]{2,})\b")
_EN_NEG_RE = re.compile(
    r"\b(?:not|no|never|neither|nor|without|nothing|nobody|nowhere|none)\b|"
    r"\b\w+n['’]t\b",
    re.IGNORECASE,
)
_FR_NEG_RE = re.compile(
    r"\b(?:ne|pas|jamais|aucun|aucune|sans|rien|personne|ni|plus|guère|non)\b|"
    r"\bn['’](?=[a-zà-ÿ])",
    re.IGNORECASE,
)
_EN_LONG_TERM_RE = re.compile(r"\b[a-zA-Z]{9,}(?:-[a-zA-Z]+)*\b|\b[a-zA-Z]+-[a-zA-Z]+\b")

_COMMON_EN_FUNCTION_WORDS = {
    "The", "This", "That", "These", "Those", "There", "Here", "When", "Where",
    "While", "What", "Which", "Who", "Why", "How", "In", "On", "At", "To",
    "For", "From", "With", "By", "As", "And", "But", "Or", "If", "It", "He",
    "She", "They", "We", "You", "After", "Before", "During", "Since", "Although",
    "Because", "However", "Moreover", "Meanwhile", "Also", "Many", "Some", "Most",
    "One", "Two", "Three", "First", "Second", "New", "According", "Global", "Voices",
}


def _extract_mid_sentence_entities(en_text: str) -> list[str]:
    """Extract likely named entities / acronyms skipping sentence-initial common words."""
    tokens = en_text.split()
    entities: list[str] = []
    for idx, tok in enumerate(tokens):
        clean_tok = tok.strip(".,;:!?\"'()[]{}«»“”’")
        if not clean_tok:
            continue
        if idx == 0 and clean_tok in _COMMON_EN_FUNCTION_WORDS:
            continue
        if _EN_ENTITY_TOKEN_RE.fullmatch(clean_tok):
            if clean_tok not in _COMMON_EN_FUNCTION_WORDS:
                entities.append(clean_tok)
    return list(dict.fromkeys(entities))


def _has_untranslated_en_span(en_text: str, hyp_text: str) -> bool:
    """Detect whether hypothesis copies >=4 consecutive non-trivial English words."""
    en_words = [w.lower().strip(".,;:!?\"'()") for w in en_text.split()]
    hyp_norm = " " + " ".join(w.lower().strip(".,;:!?\"'()") for w in hyp_text.split()) + " "
    if len(en_words) < 5:
        return False
    for i in range(len(en_words) - 3):
        span = " ".join(en_words[i : i + 4])
        if len(span) >= 18 and f" {span} " in hyp_norm:
            return True
    return False


def diagnose_row(row: pd.Series) -> list[str]:
    """Assign heuristic diagnostic category flags for human inspection."""
    en = str(row["en"])
    fr = str(row["fr"])
    h1 = str(row["hyp_model1"])
    h2 = str(row["hyp_model2"])

    m1_bleu = float(row["m1_bleu"])
    m1_chrf = float(row["m1_chrf"])
    delta_chrf = float(row["delta_chrf"])

    flags: list[str] = []

    # 1. Named Entities: entity token in EN & FR missing from either model output
    entities = _extract_mid_sentence_entities(en)
    if entities:
        fr_lower = fr.lower()
        h1_lower = h1.lower()
        h2_lower = h2.lower()
        for ent in entities:
            ent_l = ent.lower()
            if ent_l in fr_lower and (ent_l not in h1_lower or ent_l not in h2_lower):
                flags.append("named_entities")
                break
        else:
            # Also surface entity rows where models diverge strongly
            if abs(delta_chrf) >= 12.0 or m1_chrf < 50.0:
                flags.append("named_entities")

    # 2. Negation: presence of negation markers with polarity mismatch or score drop
    en_neg = bool(_EN_NEG_RE.search(en))
    fr_neg = bool(_FR_NEG_RE.search(fr))
    h1_neg = bool(_FR_NEG_RE.search(h1))
    h2_neg = bool(_FR_NEG_RE.search(h2))
    polarity_mismatch = (fr_neg != h1_neg) or (fr_neg != h2_neg) or (en_neg and (not h1_neg or not h2_neg))
    if polarity_mismatch or ((en_neg or fr_neg) and (m1_chrf < 65.0 or abs(delta_chrf) > 8.0)):
        flags.append("negation")

    # 3. Terminology: long/hyphenated domain vocabulary with moderate fluency or model gap
    if _EN_LONG_TERM_RE.search(en) and (
        (40.0 <= m1_chrf <= 72.0) or abs(delta_chrf) >= 10.0
    ):
        flags.append("terminology")

    # 4. Word Order: high character similarity yet large BLEU n-gram drop
    if m1_chrf >= 55.0 and (m1_chrf - m1_bleu) >= 30.0:
        flags.append("word_order")

    # 5. Meaning Preservation: low chrF, large length skew, or untranslated EN span
    len_ratio_m1 = len(h1) / max(len(fr), 1)
    if (
        m1_chrf < 40.0
        or len_ratio_m1 < 0.65
        or len_ratio_m1 > 1.45
        or _has_untranslated_en_span(en, h1)
        or _has_untranslated_en_span(en, h2)
    ):
        flags.append("meaning_preservation")

    return flags


def extract_error_candidates(
    scored_df: pd.DataFrame,
    output_csv_path: str | Path = "outputs/error_candidates.csv",
    output_json_path: str | Path | None = "outputs/error_candidates.json",
) -> pd.DataFrame:
    """Extract worst-scoring, most-divergent, and diagnostically flagged examples."""
    work = scored_df.copy()
    work["diagnostic_flags"] = work.apply(
        lambda r: ";".join(diagnose_row(r)), axis=1
    )

    reasons_by_row: dict[int, list[str]] = {}

    def _add_reason(subset: pd.DataFrame, label: str) -> None:
        for rid in subset["row_id"].tolist():
            reasons_by_row.setdefault(int(rid), [])
            if label not in reasons_by_row[int(rid)]:
                reasons_by_row[int(rid)].append(label)

    _add_reason(work.nsmallest(min(35, len(work)), "m1_chrf"), "worst_m1_chrf")
    _add_reason(work.nsmallest(min(15, len(work)), "m1_bleu"), "worst_m1_bleu")
    _add_reason(work.nlargest(min(25, len(work)), "delta_chrf"), "m2_major_improvement")
    _add_reason(work.nsmallest(min(25, len(work)), "delta_chrf"), "m2_major_regression")
    _add_reason(
        work.nsmallest(min(20, len(work)), "m1_m2_agreement_chrf"),
        "highest_model_divergence",
    )

    for category in (
        "named_entities",
        "negation",
        "terminology",
        "word_order",
        "meaning_preservation",
    ):
        cat_rows = work[
            work["diagnostic_flags"].str.contains(rf"(?:^|;){category}(?:;|$)", regex=True)
        ].copy()
        if not cat_rows.empty:
            cat_rows["abs_delta"] = cat_rows["delta_chrf"].abs()
            cat_rows = cat_rows.sort_values(
                by=["m1_chrf", "abs_delta"], ascending=[True, False]
            ).head(15)
            _add_reason(cat_rows, f"diag_{category}")

    selected_ids = list(reasons_by_row.keys())
    candidates = work[work["row_id"].isin(selected_ids)].copy()
    candidates["selection_reasons"] = candidates["row_id"].map(
        lambda rid: ";".join(reasons_by_row.get(int(rid), []))
    )

    candidates = candidates.sort_values(
        by=["m1_chrf", "delta_chrf"], ascending=[True, True]
    ).reset_index(drop=True)

    ordered_cols = [
        "sample_idx",
        "row_id",
        "selection_reasons",
        "diagnostic_flags",
        "en",
        "fr",
        "hyp_model1",
        "hyp_model2",
        "m1_bleu",
        "m1_chrf",
        "m1_chrfpp",
        "m2_bleu",
        "m2_chrf",
        "m2_chrfpp",
        "delta_bleu",
        "delta_chrf",
        "delta_chrfpp",
        "m1_m2_agreement_chrf",
        "en_word_count",
        "fr_word_count",
    ]
    existing_cols = [c for c in ordered_cols if c in candidates.columns]
    candidates = candidates[existing_cols]

    csv_path = Path(output_csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(csv_path, index=False, encoding="utf-8")

    if output_json_path is not None:
        json_path = Path(output_json_path)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        records: list[dict[str, Any]] = candidates.to_dict(orient="records")
        json_path.write_text(
            json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    return candidates
