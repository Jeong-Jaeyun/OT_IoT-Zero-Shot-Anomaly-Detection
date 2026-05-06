from __future__ import annotations

from typing import Iterable

import pandas as pd

from preprocessing.labeling import normalize_label


NUMERIC_COLUMNS_BY_DATASET = {
    "flow": [
        "duration",
        "src_port",
        "dst_port",
        "packets",
        "bytes",
    ],
}

DATASET_PROFILE_ALIASES = {
    "generic": "flow",
    "generic_flow": "flow",
    "ot_iot": "flow",
    "ot_iot_flow": "flow",
}


CRITICAL_COLUMNS = ["timestamp", "src_ip", "dst_ip", "label"]

PORT_SENTINELS = {
    "icmp": -1,
    "icmp6": -2,
    "ipv6-icmp": -3,
    "arp": -4,
    "igmp": -5,
    "gre": -6,
}


def normalize_port_series(series: pd.Series) -> pd.Series:
    normalized = series.astype(str).str.strip().str.lower()
    numeric = pd.to_numeric(normalized, errors="coerce")
    result = numeric.copy()

    text_mask = numeric.isna() & normalized.ne("") & normalized.ne("nan") & normalized.ne("none")
    if not text_mask.any():
        return result.fillna(0.0).round().astype(int)

    text_values = normalized[text_mask]
    mapped = pd.Series(index=text_values.index, dtype=float)
    remaining_tokens = sorted(set(text_values.tolist()))
    next_reserved_id = min(PORT_SENTINELS.values(), default=0) - 1

    for token, sentinel in PORT_SENTINELS.items():
        token_mask = text_values == token
        if token_mask.any():
            mapped.loc[token_mask.index[token_mask]] = float(sentinel)
            if token in remaining_tokens:
                remaining_tokens.remove(token)

    dynamic_mapping: dict[str, float] = {}
    for token in remaining_tokens:
        dynamic_mapping[token] = float(next_reserved_id)
        next_reserved_id -= 1

    for token, sentinel in dynamic_mapping.items():
        token_mask = text_values == token
        mapped.loc[token_mask.index[token_mask]] = sentinel

    result.loc[text_mask] = mapped
    return result.fillna(0.0).round().astype(int)


def clean_dataframe(
    df: pd.DataFrame,
    dataset_name: str,
    time_col: str = "timestamp",
    numeric_columns: Iterable[str] | None = None,
    dayfirst: bool = False,
) -> pd.DataFrame:
    dataset_key = DATASET_PROFILE_ALIASES.get(str(dataset_name).strip().lower(), str(dataset_name).strip().lower())
    if dataset_key != "flow":
        raise ValueError(f"Unsupported dataset for this workspace: {dataset_name}")

    cleaned = df.copy()
    numeric_columns = list(numeric_columns) if numeric_columns is not None else NUMERIC_COLUMNS_BY_DATASET[dataset_key]

    timestamp_strings = cleaned[time_col].astype(str).str.strip()
    parsed = pd.to_datetime(timestamp_strings, errors="coerce", dayfirst=dayfirst)
    if parsed.isna().any():
        reparsed = timestamp_strings[parsed.isna()].map(
            lambda value: pd.to_datetime(value, errors="coerce", dayfirst=dayfirst)
        )
        parsed.loc[parsed.isna()] = reparsed
    cleaned[time_col] = parsed
    cleaned = cleaned.dropna(subset=CRITICAL_COLUMNS)

    for column in numeric_columns:
        if column in cleaned.columns and column not in {"src_port", "dst_port"}:
            cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce").fillna(0.0)

    for port_column in ["src_port", "dst_port"]:
        if port_column in cleaned.columns:
            cleaned[port_column] = normalize_port_series(cleaned[port_column])

    for string_column in ["src_ip", "dst_ip", "protocol", "direction", "state", "scenario_id", "source_file", "source_stem"]:
        if string_column in cleaned.columns:
            cleaned[string_column] = cleaned[string_column].astype(str).str.strip()

    cleaned["label"] = cleaned["label"].map(normalize_label)
    cleaned = cleaned.dropna(subset=[time_col]).reset_index(drop=True)
    return cleaned
