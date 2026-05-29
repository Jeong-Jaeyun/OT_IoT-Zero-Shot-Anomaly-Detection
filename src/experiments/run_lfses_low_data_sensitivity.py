#!/usr/bin/env python3
"""Run LFSES low-data sensitivity checks.

This supplementary runner keeps the zero-shot detector protocol: the model is
fit only on normal windows. To make 5/10% regimes meaningful with the current
normal captures, normal training evidence is sampled as contiguous blocks
within each capture. Attack windows remain validation-only and keep their
run_id/profile/variant/seed metadata for family-wise analysis.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENTS_DIR))

import run_lfses_schedule_experiment as schedule
import run_lfses_window_smoke as smoke


DEFAULT_POLICIES = [
    "network_only_endpoint",
    "semantic_enhanced_device_phase",
    "semantic_enhanced_device_topic",
]
DEFAULT_FRACTIONS = [0.05, 0.10, 0.25, 0.50, 0.80]
DEFAULT_SEEDS = [1, 2, 3]
SUMMARY_METRICS = [
    "train_windows",
    "effective_train_fraction",
    "validation_windows",
    "validation_normal_windows",
    "validation_attack_windows",
    "auroc",
    "auprc",
    "precision",
    "recall",
    "f1",
    "fpr",
    "fnr",
    "tn",
    "fp",
    "fn",
    "tp",
]
COMPACT_METRIC_KEYS = [
    "threshold_quantile",
    "threshold",
    "train_windows",
    "validation_windows",
    "validation_normal_windows",
    "validation_attack_windows",
    "auroc",
    "auprc",
    "precision",
    "recall",
    "f1",
    "fpr",
    "fnr",
    "tnr",
    "balanced_accuracy",
    "train_normal_alarm_rate",
    "validation_normal_alarm_rate",
    "tn",
    "fp",
    "fn",
    "tp",
    "score_margin_mean",
    "score_margin_median",
    "score_margin_min",
    "normal_score_margin_mean",
    "attack_score_margin_mean",
]


def parse_float_list(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def parse_int_list(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def portable_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def normalize_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value)


def add_split_units(features: pd.DataFrame, normal_block_windows: int) -> pd.DataFrame:
    working = features.copy()
    if normal_block_windows < 1:
        raise ValueError("normal_block_windows must be >= 1")

    split_units: list[str] = []
    for row in working.itertuples(index=False):
        label = int(getattr(row, "label"))
        source = normalize_text(getattr(row, "source_stem", "unknown"))
        run_id = normalize_text(getattr(row, "run_id", ""))
        local_window_id = int(getattr(row, "local_window_id", 0))
        if label == 0:
            block_id = local_window_id // normal_block_windows
            split_units.append(f"normal:{source}:block:{block_id}")
        else:
            split_units.append(f"attack:{run_id or source}")
    working["split_unit"] = split_units
    return working


def select_training_units(features: pd.DataFrame, train_fraction: float, seed: int) -> tuple[set[str], dict[str, Any]]:
    if not 0 < train_fraction <= 1:
        raise ValueError("train_fraction must be in (0, 1].")
    normal = features.loc[features["label"].eq(0)]
    unit_counts = normal.groupby("split_unit", sort=True).size()
    if unit_counts.empty:
        raise ValueError("No normal split units available.")

    target_windows = max(2, int(math.ceil(len(normal) * train_fraction)))
    rng = np.random.default_rng(seed)
    shuffled_units = list(rng.permutation(unit_counts.index.to_numpy()))
    selected_units: list[str] = []
    selected_windows = 0
    for unit in shuffled_units:
        selected_units.append(str(unit))
        selected_windows += int(unit_counts.loc[unit])
        if selected_windows >= target_windows:
            break

    return set(selected_units), {
        "target_train_windows": target_windows,
        "train_windows_before_fit": selected_windows,
        "selected_normal_units": selected_units,
        "selected_normal_unit_count": len(selected_units),
        "available_normal_units": int(len(unit_counts)),
        "normal_windows": int(len(normal)),
    }


def assign_low_data_split(
    features: pd.DataFrame,
    train_fraction: float,
    seed: int,
    normal_block_windows: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    working = add_split_units(features, normal_block_windows=normal_block_windows)
    selected_units, split_stats = select_training_units(working, train_fraction=train_fraction, seed=seed)

    working["experiment_split"] = "validation"
    working["validation_sequence"] = -1
    train_mask = working["label"].eq(0) & working["split_unit"].isin(selected_units)
    if int(train_mask.sum()) < 2:
        raise ValueError("Low-data split selected fewer than two normal training windows.")
    working.loc[train_mask, "experiment_split"] = "train"

    validation_indices = working.index[working["experiment_split"].eq("validation")].to_numpy()
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(validation_indices)
    working.loc[shuffled, "validation_sequence"] = np.arange(len(shuffled))

    normal_windows = split_stats["normal_windows"]
    split_stats.update(
        {
            "requested_train_fraction": float(train_fraction),
            "effective_train_fraction": float(train_mask.sum() / max(1, normal_windows)),
            "train_windows": int(train_mask.sum()),
            "validation_windows": int(working["experiment_split"].eq("validation").sum()),
            "validation_normal_windows": int((working["experiment_split"].eq("validation") & working["label"].eq(0)).sum()),
            "validation_attack_windows": int((working["experiment_split"].eq("validation") & working["label"].eq(1)).sum()),
        }
    )
    return working, split_stats


def family_rows(scored: pd.DataFrame, policy: str, train_fraction: float, seed: int) -> list[dict[str, Any]]:
    validation_attack = scored.loc[
        scored["experiment_split"].eq("validation") & scored["label"].eq(1)
    ].copy()
    rows: list[dict[str, Any]] = []
    for profile, group in validation_attack.groupby("profile", dropna=False):
        tp = int(group["predicted_label"].sum())
        fn = int(len(group) - tp)
        rows.append(
            {
                "policy": policy,
                "train_fraction": train_fraction,
                "seed": seed,
                "profile": str(profile),
                "attack_windows": int(len(group)),
                "tp": tp,
                "fn": fn,
                "recall": float(tp / max(1, len(group))),
                "energy_mean": float(group["energy"].mean()) if len(group) else None,
                "energy_median": float(group["energy"].median()) if len(group) else None,
            }
        )
    return rows


def variant_rows(scored: pd.DataFrame, policy: str, train_fraction: float, seed: int) -> list[dict[str, Any]]:
    validation_attack = scored.loc[
        scored["experiment_split"].eq("validation") & scored["label"].eq(1)
    ].copy()
    rows: list[dict[str, Any]] = []
    for variant, group in validation_attack.groupby("variant", dropna=False):
        tp = int(group["predicted_label"].sum())
        fn = int(len(group) - tp)
        rows.append(
            {
                "policy": policy,
                "train_fraction": train_fraction,
                "seed": seed,
                "variant": str(variant),
                "attack_windows": int(len(group)),
                "tp": tp,
                "fn": fn,
                "recall": float(tp / max(1, len(group))),
                "energy_mean": float(group["energy"].mean()) if len(group) else None,
            }
        )
    return rows


def flatten_grouped_columns(frame: pd.DataFrame) -> pd.DataFrame:
    flattened = frame.copy()
    flattened.columns = [
        "_".join(str(part) for part in column if str(part))
        if isinstance(column, tuple)
        else str(column)
        for column in flattened.columns
    ]
    return flattened.reset_index()


def summarize_by_fraction(summary: pd.DataFrame) -> pd.DataFrame:
    grouped = summary.groupby(["policy", "train_fraction"], dropna=False)[SUMMARY_METRICS].agg(["mean", "std"])
    return flatten_grouped_columns(grouped)


def summarize_family_recall(family_recall: pd.DataFrame) -> pd.DataFrame:
    grouped = family_recall.groupby(["policy", "train_fraction", "profile"], dropna=False)[
        ["recall", "energy_mean", "attack_windows"]
    ].agg(["mean", "std"])
    return flatten_grouped_columns(grouped)


def compact_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    return {key: metrics.get(key) for key in COMPACT_METRIC_KEYS}


def compare_semantic_feature_files(phase_path: Path, topic_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    phase = pd.read_csv(phase_path)
    topic = pd.read_csv(topic_path)
    if "window_id" in phase.columns and "window_id" in topic.columns:
        phase = phase.sort_values("window_id").reset_index(drop=True)
        topic = topic.sort_values("window_id").reset_index(drop=True)

    rows: list[dict[str, Any]] = []
    common_columns = [column for column in phase.columns if column in topic.columns]
    for column in common_columns:
        left = phase[column]
        right = topic[column]
        if pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(right):
            diff = (left.fillna(np.nan) - right.fillna(np.nan)).abs()
            differing_rows = int((diff.fillna(0.0) > 0.0).sum())
            max_abs_diff = float(diff.max()) if len(diff) and not diff.isna().all() else 0.0
            rows.append(
                {
                    "column": column,
                    "kind": "numeric",
                    "differing_rows": differing_rows,
                    "max_abs_diff": max_abs_diff,
                }
            )
        else:
            neq = left.fillna("<NA>").astype(str).ne(right.fillna("<NA>").astype(str))
            rows.append(
                {
                    "column": column,
                    "kind": "text",
                    "differing_rows": int(neq.sum()),
                    "max_abs_diff": None,
                }
            )

    diff_frame = pd.DataFrame(rows)
    differing_columns = int((diff_frame["differing_rows"] > 0).sum()) if len(diff_frame) else 0
    payload = {
        "phase_path": portable_path(phase_path),
        "topic_path": portable_path(topic_path),
        "phase_shape": list(phase.shape),
        "topic_shape": list(topic.shape),
        "columns_equal": list(phase.columns) == list(topic.columns),
        "common_columns": len(common_columns),
        "differing_columns": differing_columns,
        "identical_common_values": differing_columns == 0,
    }
    return diff_frame, payload


def write_frame(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def run_experiment(args: argparse.Namespace) -> dict[str, Path]:
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, Any]] = []
    family_recall_rows: list[dict[str, Any]] = []
    variant_recall_rows: list[dict[str, Any]] = []
    split_unit_rows: list[dict[str, Any]] = []

    for policy in args.policies:
        nodes, edges = schedule.combine_inputs(policy, "full_72")
        features = smoke.aggregate_features(nodes, edges)
        for train_fraction in args.train_fractions:
            for seed in args.seeds:
                split_features, split_stats = assign_low_data_split(
                    features,
                    train_fraction=train_fraction,
                    seed=seed,
                    normal_block_windows=args.normal_block_windows,
                )
                scored, metrics = smoke.fit_and_score(
                    split_features,
                    threshold_quantile=args.threshold_quantile,
                )
                row = {
                    "policy": policy,
                    "train_fraction": train_fraction,
                    "seed": seed,
                    "normal_block_windows": args.normal_block_windows,
                    **{key: value for key, value in split_stats.items() if key != "selected_normal_units"},
                    **compact_metrics(metrics),
                }
                summary_rows.append(row)
                family_recall_rows.extend(family_rows(scored, policy, train_fraction, seed))
                variant_recall_rows.extend(variant_rows(scored, policy, train_fraction, seed))
                for unit in split_stats["selected_normal_units"]:
                    split_unit_rows.append(
                        {
                            "policy": policy,
                            "train_fraction": train_fraction,
                            "seed": seed,
                            "split_unit": unit,
                        }
                    )
                if args.write_scores:
                    scores_dir = output_root / "scores" / policy / f"train_{int(train_fraction * 100):02d}" / f"seed_{seed}"
                    scores_dir.mkdir(parents=True, exist_ok=True)
                    scored.to_csv(scores_dir / "scores.csv", index=False)

    summary = pd.DataFrame(summary_rows)
    family_recall = pd.DataFrame(family_recall_rows)
    variant_recall = pd.DataFrame(variant_recall_rows)
    split_units = pd.DataFrame(split_unit_rows)

    summary_path = output_root / "summary.csv"
    summary_by_fraction_path = output_root / "summary_by_fraction.csv"
    family_recall_path = output_root / "family_recall.csv"
    family_recall_mean_path = output_root / "family_recall_mean.csv"
    variant_recall_path = output_root / "variant_recall.csv"
    split_units_path = output_root / "selected_normal_split_units.csv"
    manifest_path = output_root / "manifest.json"

    write_frame(summary, summary_path)
    write_frame(summarize_by_fraction(summary), summary_by_fraction_path)
    write_frame(family_recall, family_recall_path)
    write_frame(summarize_family_recall(family_recall), family_recall_mean_path)
    write_frame(variant_recall, variant_recall_path)
    write_frame(split_units, split_units_path)

    feature_diff, feature_payload = compare_semantic_feature_files(args.phase_features, args.topic_features)
    feature_diff_path = output_root / "semantic_phase_topic_feature_diff.csv"
    feature_check_path = output_root / "semantic_phase_topic_feature_check.json"
    write_frame(feature_diff, feature_diff_path)
    feature_check_path.write_text(json.dumps(feature_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": "low-data zero-shot sensitivity; train on sampled normal blocks, validate on remaining normal plus all attack runs",
        "policies": args.policies,
        "train_fractions": args.train_fractions,
        "seeds": args.seeds,
        "threshold_quantile": args.threshold_quantile,
        "normal_block_windows": args.normal_block_windows,
        "outputs": {
            "summary": portable_path(summary_path),
            "summary_by_fraction": portable_path(summary_by_fraction_path),
            "family_recall": portable_path(family_recall_path),
            "family_recall_mean": portable_path(family_recall_mean_path),
            "variant_recall": portable_path(variant_recall_path),
            "selected_normal_split_units": portable_path(split_units_path),
            "semantic_phase_topic_feature_diff": portable_path(feature_diff_path),
            "semantic_phase_topic_feature_check": portable_path(feature_check_path),
        },
        "semantic_feature_check": feature_payload,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "summary": summary_path,
        "summary_by_fraction": summary_by_fraction_path,
        "family_recall_mean": family_recall_mean_path,
        "feature_check": feature_check_path,
        "manifest": manifest_path,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LFSES low-data sensitivity experiment.")
    parser.add_argument("--policies", nargs="+", default=DEFAULT_POLICIES)
    parser.add_argument("--train-fractions", type=parse_float_list, default=DEFAULT_FRACTIONS)
    parser.add_argument("--seeds", type=parse_int_list, default=DEFAULT_SEEDS)
    parser.add_argument("--threshold-quantile", type=float, default=0.95)
    parser.add_argument("--normal-block-windows", type=int, default=50)
    parser.add_argument("--output-root", type=Path, default=ROOT / "results" / "lfses_low_data_sensitivity")
    parser.add_argument(
        "--phase-features",
        type=Path,
        default=ROOT / "results" / "lfses_schedule" / "full_72" / "semantic_enhanced_device_phase" / "diagnostic_features.csv",
    )
    parser.add_argument(
        "--topic-features",
        type=Path,
        default=ROOT / "results" / "lfses_schedule" / "full_72" / "semantic_enhanced_device_topic" / "diagnostic_features.csv",
    )
    parser.add_argument("--write-scores", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    outputs = run_experiment(args)
    print(f"summary={outputs['summary']}")
    print(f"summary_by_fraction={outputs['summary_by_fraction']}")
    print(f"family_recall_mean={outputs['family_recall_mean']}")
    print(f"feature_check={outputs['feature_check']}")
    print(f"manifest={outputs['manifest']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
