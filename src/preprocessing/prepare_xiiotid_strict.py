#!/usr/bin/env python3
"""Prepare a leakage-resistant X-IIoTID tabular benchmark.

The script intentionally keeps labels and feature matrices separate.  Labels,
IDS alerts, and host activity flags are excluded from the feature matrix by
default so downstream anomaly heads must learn from network/system telemetry
rather than from alert artifacts.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "data" / "raw" / "archive" / "X-IIoTID dataset.csv"
DEFAULT_OUTPUT_ROOT = ROOT / "data" / "processed" / "xiiotid_strict"

LABEL_COLUMNS = ["class1", "class2", "class3"]
ALERT_LEAK_COLUMNS = ["anomaly_alert", "OSSEC_alert", "OSSEC_alert_level"]
HOST_ACTIVITY_LEAK_COLUMNS = [
    "Login_attempt",
    "Succesful_login",
    "File_activity",
    "Process_activity",
    "read_write_physical.process",
    "is_privileged",
]
IDENTITY_TIME_COLUMNS = ["Date", "Timestamp", "Scr_IP", "Des_IP"]
MISSING_CATEGORY = "__MISSING__"
OTHER_CATEGORY = "__OTHER__"


def portable_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def safe_name(value: object) -> str:
    text = str(value).strip()
    text = re.sub(r"[^0-9A-Za-z]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "blank"


def unique_name(name: str, used: set[str]) -> str:
    candidate = name
    index = 2
    while candidate in used:
        candidate = f"{name}_{index}"
        index += 1
    used.add(candidate)
    return candidate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fit-normal-ratio", type=float, default=0.70)
    parser.add_argument("--calibration-normal-ratio", type=float, default=0.15)
    parser.add_argument(
        "--numeric-parse-threshold",
        type=float,
        default=0.50,
        help="Treat object columns as numeric when at least this fraction parses; '-' tokens are imputed.",
    )
    parser.add_argument("--max-categories", type=int, default=64)
    parser.add_argument("--sample-rows", type=int, default=0, help="Optional development-only nrows limit.")
    parser.add_argument("--profile-only", action="store_true", help="Write label/schema diagnostics only.")
    parser.add_argument("--csv-only", action="store_true", help="Skip parquet and write gzip CSV outputs.")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing manifest.")
    parser.add_argument("--keep-identity-time-columns", action="store_true")
    parser.add_argument("--keep-host-activity-columns", action="store_true")
    parser.add_argument("--include-alert-columns", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.input_csv.exists():
        raise FileNotFoundError(args.input_csv)
    if not 0.0 < args.fit_normal_ratio < 1.0:
        raise ValueError("--fit-normal-ratio must be in (0, 1).")
    if not 0.0 <= args.calibration_normal_ratio < 1.0:
        raise ValueError("--calibration-normal-ratio must be in [0, 1).")
    if args.fit_normal_ratio + args.calibration_normal_ratio >= 1.0:
        raise ValueError("fit + calibration normal ratios must leave a held-out normal test split.")
    if not 0.0 < args.numeric_parse_threshold <= 1.0:
        raise ValueError("--numeric-parse-threshold must be in (0, 1].")
    if args.max_categories < 1:
        raise ValueError("--max-categories must be positive.")
    manifest = args.output_root / "manifest.json"
    if manifest.exists() and not args.overwrite:
        raise FileExistsError(f"{manifest} exists. Use --overwrite to replace outputs.")


def count_distribution(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    counts = frame[column].fillna("<NA>").astype(str).value_counts(dropna=False)
    out = counts.rename_axis(column).reset_index(name="count")
    out["fraction"] = out["count"] / max(1, int(out["count"].sum()))
    return out


def write_frame(frame: pd.DataFrame, path_stem: Path, csv_only: bool) -> Path:
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    if not csv_only:
        try:
            parquet_path = path_stem.with_suffix(".parquet")
            frame.to_parquet(parquet_path, index=False)
            return parquet_path
        except Exception as exc:  # pragma: no cover - depends on optional parquet engines.
            print(f"[WARN] parquet write failed for {path_stem.name}: {exc}; falling back to csv.gz")
    csv_path = path_stem.with_suffix(".csv.gz")
    frame.to_csv(csv_path, index=False)
    return csv_path


def split_rows(frame: pd.DataFrame, seed: int, fit_ratio: float, calibration_ratio: float) -> pd.Series:
    class3 = frame["class3"].fillna("").astype(str).str.lower()
    normal_index = frame.index[class3.eq("normal")].to_numpy()
    rng = np.random.default_rng(seed)
    rng.shuffle(normal_index)

    n_normal = len(normal_index)
    n_fit = int(math.floor(n_normal * fit_ratio))
    n_calibration = int(math.floor(n_normal * calibration_ratio))

    split = pd.Series("test", index=frame.index, dtype="object")
    split.loc[normal_index[:n_fit]] = "fit"
    split.loc[normal_index[n_fit : n_fit + n_calibration]] = "calibration"
    return split


def dropped_columns(args: argparse.Namespace) -> list[str]:
    columns = list(LABEL_COLUMNS)
    if not args.include_alert_columns:
        columns.extend(ALERT_LEAK_COLUMNS)
    if not args.keep_host_activity_columns:
        columns.extend(HOST_ACTIVITY_LEAK_COLUMNS)
    if not args.keep_identity_time_columns:
        columns.extend(IDENTITY_TIME_COLUMNS)
    return columns


def convert_boolean_like(series: pd.Series) -> pd.Series | None:
    non_missing = series.dropna().astype(str).str.strip()
    if non_missing.empty:
        return None
    upper = non_missing.str.upper()
    allowed = {"TRUE", "FALSE", "T", "F", "YES", "NO"}
    if not set(upper.unique()).issubset(allowed):
        return None
    mapping = {"TRUE": 1.0, "T": 1.0, "YES": 1.0, "FALSE": 0.0, "F": 0.0, "NO": 0.0}
    return series.astype(str).str.strip().str.upper().map(mapping)


def infer_feature_schema(
    frame: pd.DataFrame,
    candidate_columns: list[str],
    fit_mask: pd.Series,
    numeric_parse_threshold: float,
) -> tuple[list[str], list[str], dict[str, float], dict[str, pd.Series]]:
    numeric_columns: list[str] = []
    categorical_columns: list[str] = []
    numeric_medians: dict[str, float] = {}
    parsed_numeric: dict[str, pd.Series] = {}
    numeric_parse_rates: dict[str, float] = {}

    for column in candidate_columns:
        series = frame[column]
        boolean_series = convert_boolean_like(series) if series.dtype == "object" else None
        if boolean_series is not None:
            parsed_numeric[column] = boolean_series
            numeric_parse_rates[column] = 1.0
            numeric_columns.append(column)
            continue

        numeric = pd.to_numeric(series, errors="coerce")
        non_missing = series.notna().sum()
        parse_rate = 1.0 if non_missing == 0 else float(numeric.notna().sum() / non_missing)
        if pd.api.types.is_numeric_dtype(series) or parse_rate >= numeric_parse_threshold:
            parsed_numeric[column] = numeric
            numeric_parse_rates[column] = parse_rate
            numeric_columns.append(column)
        else:
            categorical_columns.append(column)

    for column in numeric_columns:
        fit_values = parsed_numeric[column].loc[fit_mask]
        median = float(fit_values.median()) if fit_values.notna().any() else 0.0
        numeric_medians[column] = median

    return numeric_columns, categorical_columns, numeric_medians, parsed_numeric


def build_feature_matrix(
    frame: pd.DataFrame,
    split: pd.Series,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    fit_mask = split.eq("fit") & frame["class3"].fillna("").astype(str).str.lower().eq("normal")
    drop_set = set(column for column in dropped_columns(args) if column in frame.columns)
    candidate_columns = [column for column in frame.columns if column not in drop_set]
    numeric_columns, categorical_columns, numeric_medians, parsed_numeric = infer_feature_schema(
        frame, candidate_columns, fit_mask, args.numeric_parse_threshold
    )

    feature_data: dict[str, np.ndarray] = {"row_id": np.arange(len(frame), dtype=np.int64)}
    used_names = {"row_id"}
    feature_columns: list[str] = []
    feature_name_map: dict[str, str] = {}

    for column in numeric_columns:
        output_name = unique_name(safe_name(column), used_names)
        values = parsed_numeric[column].fillna(numeric_medians[column]).astype(float)
        feature_data[output_name] = values.to_numpy(dtype=np.float32)
        feature_columns.append(output_name)
        feature_name_map[output_name] = column

    categorical_levels: dict[str, list[str]] = {}
    for column in categorical_columns:
        fit_values = frame.loc[fit_mask, column].fillna(MISSING_CATEGORY).astype(str)
        level_counts = fit_values.value_counts(dropna=False)
        kept_levels = [str(value) for value in level_counts.head(args.max_categories).index]
        for required in (MISSING_CATEGORY, OTHER_CATEGORY):
            if required not in kept_levels:
                kept_levels.append(required)
        categorical_levels[column] = kept_levels

        values = frame[column].fillna(MISSING_CATEGORY).astype(str)
        values = values.where(values.isin(kept_levels), OTHER_CATEGORY)
        for level in kept_levels:
            output_name = unique_name(f"{safe_name(column)}__{safe_name(level)}", used_names)
            feature_data[output_name] = values.eq(level).astype(np.float32).to_numpy()
            feature_columns.append(output_name)
            feature_name_map[output_name] = f"{column}={level}"

    schema = {
        "candidate_columns": candidate_columns,
        "dropped_columns": sorted(drop_set),
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "numeric_medians_from_fit_normal": numeric_medians,
        "categorical_levels_from_fit_normal": categorical_levels,
        "feature_columns": feature_columns,
        "feature_name_map": feature_name_map,
    }
    features = pd.DataFrame(feature_data)
    return features, schema


def build_metadata(frame: pd.DataFrame, split: pd.Series) -> pd.DataFrame:
    metadata = pd.DataFrame({"row_id": np.arange(len(frame), dtype=np.int64), "split": split.to_numpy()})
    metadata["label"] = frame["class3"].fillna("").astype(str).str.lower().ne("normal").astype(int)
    for column in LABEL_COLUMNS:
        metadata[column] = frame[column].fillna("<NA>").astype(str)
    return metadata


def split_summary(metadata: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        metadata.groupby(["split", "label"], dropna=False)
        .size()
        .rename("count")
        .reset_index()
        .sort_values(["split", "label"])
    )
    grouped["label_name"] = np.where(grouped["label"].eq(0), "normal", "attack")
    return grouped[["split", "label", "label_name", "count"]]


def main() -> None:
    args = parse_args()
    validate_args(args)
    args.output_root.mkdir(parents=True, exist_ok=True)

    read_kwargs: dict[str, Any] = {"low_memory": False}
    if args.sample_rows > 0:
        read_kwargs["nrows"] = args.sample_rows
    frame = pd.read_csv(args.input_csv, **read_kwargs)

    missing_labels = [column for column in LABEL_COLUMNS if column not in frame.columns]
    if missing_labels:
        raise ValueError(f"Missing required label columns: {missing_labels}")

    distribution_paths: dict[str, str] = {}
    label_counts: dict[str, dict[str, int]] = {}
    for column in LABEL_COLUMNS:
        distribution = count_distribution(frame, column)
        path = args.output_root / f"label_distribution_{column}.csv"
        distribution.to_csv(path, index=False)
        distribution_paths[column] = portable_path(path)
        label_counts[column] = dict(zip(distribution[column].astype(str), distribution["count"].astype(int)))

    split = split_rows(frame, args.seed, args.fit_normal_ratio, args.calibration_normal_ratio)
    metadata = build_metadata(frame, split)
    split_summary_frame = split_summary(metadata)
    split_summary_path = args.output_root / "split_summary.csv"
    split_summary_frame.to_csv(split_summary_path, index=False)

    schema: dict[str, Any] | None = None
    output_paths: dict[str, str] = {
        "split_summary": portable_path(split_summary_path),
        **{f"label_distribution_{key}": value for key, value in distribution_paths.items()},
    }

    metadata_path = write_frame(metadata, args.output_root / "metadata", args.csv_only)
    output_paths["metadata"] = portable_path(metadata_path)

    if not args.profile_only:
        feature_matrix, schema = build_feature_matrix(frame, split, args)
        feature_path = write_frame(feature_matrix, args.output_root / "feature_matrix", args.csv_only)
        output_paths["feature_matrix"] = portable_path(feature_path)

        feature_columns_path = args.output_root / "feature_columns.json"
        feature_columns_path.write_text(json.dumps(schema["feature_columns"], indent=2), encoding="utf-8")
        output_paths["feature_columns"] = portable_path(feature_columns_path)

        schema_path = args.output_root / "feature_schema.json"
        schema_path.write_text(json.dumps(schema, indent=2, sort_keys=True), encoding="utf-8")
        output_paths["feature_schema"] = portable_path(schema_path)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_csv": portable_path(args.input_csv),
        "output_root": portable_path(args.output_root),
        "rows": int(len(frame)),
        "columns": int(len(frame.columns)),
        "sample_rows": int(args.sample_rows),
        "profile_only": bool(args.profile_only),
        "seed": int(args.seed),
        "fit_normal_ratio": float(args.fit_normal_ratio),
        "calibration_normal_ratio": float(args.calibration_normal_ratio),
        "numeric_parse_threshold": float(args.numeric_parse_threshold),
        "max_categories": int(args.max_categories),
        "test_policy": "held-out normal rows plus all attack rows",
        "label_columns": LABEL_COLUMNS,
        "alert_leak_columns_removed": not args.include_alert_columns,
        "host_activity_columns_removed": not args.keep_host_activity_columns,
        "identity_time_columns_removed": not args.keep_identity_time_columns,
        "dropped_columns_requested": dropped_columns(args),
        "label_counts": label_counts,
        "split_counts": split_summary_frame.to_dict(orient="records"),
        "feature_schema": schema,
        "outputs": output_paths,
    }
    manifest_path = args.output_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote manifest: {manifest_path}")


if __name__ == "__main__":
    main()
