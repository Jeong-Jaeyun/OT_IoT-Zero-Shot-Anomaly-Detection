"""Shared split diagnostics for LFSES experiment runners."""

from __future__ import annotations

import hashlib

import pandas as pd


def validation_split_id(features: pd.DataFrame) -> str:
    """Return a stable short hash for the validation windows in a feature table."""
    required = ["window_id", "label", "validation_sequence"]
    missing = [column for column in required if column not in features.columns]
    if missing:
        raise ValueError(f"Missing columns for validation split ID: {missing}")
    validation = (
        features.loc[features["experiment_split"].eq("validation"), required]
        .sort_values(required)
        .astype(str)
    )
    payload = validation.to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
