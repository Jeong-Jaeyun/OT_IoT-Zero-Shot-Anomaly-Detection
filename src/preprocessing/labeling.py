from __future__ import annotations

import re
from typing import Iterable

import pandas as pd


def normalize_label(value: object) -> str:
    label = str(value).strip().strip("'\"").lower()
    label = re.sub(r"[\t\r\n]+", " ", label)
    label = re.sub(r"\s+", " ", label)
    return label


def _normalize_tokens(values: Iterable[str] | None) -> list[str]:
    if values is None:
        return []
    return [str(value).strip().lower() for value in values if str(value).strip()]


def classify_event_label(
    value: object,
    benign_labels: Iterable[str] | None = None,
    attack_keywords: Iterable[str] | None = None,
    unknown_policy: str = "exclude",
) -> int | None:
    label = normalize_label(value)
    benign_tokens = _normalize_tokens(benign_labels)
    attack_tokens = _normalize_tokens(attack_keywords)
    policy = str(unknown_policy).strip().lower()

    if attack_tokens and any(token in label for token in attack_tokens):
        return 1
    if benign_tokens and any(token in label for token in benign_tokens):
        return 0
    if attack_tokens and not benign_tokens:
        return 0
    if benign_tokens and not attack_tokens:
        return 0 if any(token in label for token in benign_tokens) else 1
    if policy == "benign":
        return 0
    if policy == "attack":
        return 1
    if policy == "exclude":
        return None
    raise ValueError(f"Unsupported unknown_label_policy: {unknown_policy}")


def attach_binary_event_labels(
    df: pd.DataFrame,
    label_col: str,
    benign_labels: Iterable[str] | None = None,
    attack_keywords: Iterable[str] | None = None,
    unknown_policy: str = "exclude",
) -> pd.DataFrame:
    working = df.copy()
    working["event_label_binary"] = working[label_col].map(
        lambda value: classify_event_label(
            value,
            benign_labels=benign_labels,
            attack_keywords=attack_keywords,
            unknown_policy=unknown_policy,
        )
    )
    if unknown_policy == "exclude":
        working = working.dropna(subset=["event_label_binary"]).copy()
    working["event_label_binary"] = working["event_label_binary"].astype(int)
    return working.reset_index(drop=True)
