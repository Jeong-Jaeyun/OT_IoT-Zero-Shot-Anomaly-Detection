#!/usr/bin/env python3
"""
Overfitting diagnostics for LFSES window experiments.

Runs:
  - threshold sweep
  - feature ablation
  - weaker-attack sensitivity by scaling attack validation features
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENTS_DIR))

import run_lfses_window_smoke as smoke


DEFAULT_NODES = ROOT / "data" / "processed" / "lfses_windows" / "network_only_endpoint" / "window_nodes.csv"
DEFAULT_EDGES = ROOT / "data" / "processed" / "lfses_windows" / "network_only_endpoint" / "window_edges.csv"
DEFAULT_OUTPUT = ROOT / "data" / "processed" / "experiments" / "lfses_diagnostics"

THRESHOLD_QUANTILES = [0.90, 0.95, 0.975, 0.99]
WEAK_ATTACK_SCALES = [1.0, 0.75, 0.5, 0.25]
PAYLOAD_FEATURES = [
    "total_payload_energy",
    "mean_payload_size",
    "max_payload_energy",
    "edge_payload_energy",
]
COUNT_FEATURES = [
    "total_publish_count",
    "total_packet_count",
    "edge_weight_sum",
    "edge_weight_log_sum",
]


def load_window_tables(nodes_path: Path, edges_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    nodes, edges = smoke.load_tables(nodes_path, edges_path)
    return nodes, edges


def prepare_features(nodes: pd.DataFrame, edges: pd.DataFrame, train_ratio: float, seed: int) -> pd.DataFrame:
    features = smoke.aggregate_features(nodes, edges)
    return smoke.assign_experiment_split(features, train_ratio=train_ratio, seed=seed)


def metric_row(name: str, metrics: dict[str, Any], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    row = {
        "experiment": name,
        "threshold_quantile": metrics["threshold_quantile"],
        "threshold": metrics["threshold"],
        "train_windows": metrics["train_windows"],
        "validation_windows": metrics["validation_windows"],
        "validation_normal_windows": metrics["validation_normal_windows"],
        "validation_attack_windows": metrics["validation_attack_windows"],
        "auroc": metrics["auroc"],
        "auprc": metrics["auprc"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "fpr": metrics["fpr"],
        "fnr": metrics["fnr"],
        "tnr": metrics["tnr"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "train_normal_alarm_rate": metrics["train_normal_alarm_rate"],
        "validation_normal_alarm_rate": metrics["validation_normal_alarm_rate"],
        "score_margin_mean": metrics["score_margin_mean"],
        "score_margin_median": metrics["score_margin_median"],
        "normal_score_margin_mean": metrics["normal_score_margin_mean"],
        "attack_score_margin_mean": metrics["attack_score_margin_mean"],
        "tn": metrics["tn"],
        "fp": metrics["fp"],
        "fn": metrics["fn"],
        "tp": metrics["tp"],
        "feature_columns": ",".join(metrics["feature_columns"]),
    }
    if extra:
        row.update(extra)
    return row


def run_threshold_sweep(features: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for quantile in tqdm(THRESHOLD_QUANTILES, desc="thresholds", unit="q", ascii=True):
        _, metrics = smoke.fit_and_score(features, threshold_quantile=quantile)
        rows.append(metric_row("threshold_sweep", metrics, {"ablation": "all", "weak_attack_scale": 1.0}))
    return rows


def run_feature_ablation(features: pd.DataFrame, threshold_quantile: float) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, columns in tqdm(smoke.FEATURE_GROUPS.items(), desc="ablations", unit="set", ascii=True):
        _, metrics = smoke.fit_and_score(features, threshold_quantile=threshold_quantile, feature_columns=columns)
        rows.append(metric_row("feature_ablation", metrics, {"ablation": name, "weak_attack_scale": 1.0}))
    return rows


def apply_existing_split(features: pd.DataFrame, split_source: pd.DataFrame) -> pd.DataFrame:
    split_columns = ["window_id", "experiment_split", "validation_sequence"]
    split_map = split_source.loc[:, split_columns].drop_duplicates("window_id")
    working = features.drop(columns=["experiment_split", "validation_sequence"], errors="ignore")
    working = working.merge(split_map, on="window_id", how="left")
    missing = working["experiment_split"].isna()
    if missing.any():
        raise ValueError(f"Missing split assignment for {int(missing.sum())} windows")
    return working


def consistency_preserving_scaled_features(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    split_source: pd.DataFrame,
    scale: float,
    scale_payload: bool,
    scale_counts: bool,
) -> pd.DataFrame:
    node_working = nodes.copy()
    edge_working = edges.copy()
    attack_validation_windows = set(
        split_source.loc[
            split_source["experiment_split"].eq("validation") & split_source["label"].eq(1),
            "window_id",
        ].astype(str)
    )
    node_mask = node_working["window_id"].astype(str).isin(attack_validation_windows)
    edge_mask = edge_working["window_id"].astype(str).isin(attack_validation_windows)

    if scale_payload:
        for column in ("payload_energy", "payload_size_mean"):
            if column in node_working.columns:
                node_working[column] = node_working[column].astype(float)
                node_working.loc[node_mask, column] = node_working.loc[node_mask, column].astype(float) * scale
        if "payload_energy" in edge_working.columns:
            edge_working["payload_energy"] = edge_working["payload_energy"].astype(float)
            edge_working.loc[edge_mask, "payload_energy"] = edge_working.loc[edge_mask, "payload_energy"].astype(float) * scale

    if scale_counts:
        for column in ("publish_count", "packet_count"):
            if column in node_working.columns:
                node_working[column] = node_working[column].astype(float)
                node_working.loc[node_mask, column] = node_working.loc[node_mask, column].astype(float) * scale
        if "weight" in edge_working.columns:
            edge_working["weight"] = edge_working["weight"].astype(float)
            edge_working.loc[edge_mask, "weight"] = edge_working.loc[edge_mask, "weight"].astype(float) * scale
        if "weight_log" in edge_working.columns:
            edge_working["weight_log"] = edge_working["weight_log"].astype(float)
            edge_working.loc[edge_mask, "weight_log"] = np.log1p(edge_working.loc[edge_mask, "weight"].astype(float))

    features = smoke.aggregate_features(node_working, edge_working)
    return apply_existing_split(features, split_source)


def run_weak_attack_sensitivity(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    base_features: pd.DataFrame,
    threshold_quantile: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    configs = [
        ("payload_scaled", True, False),
        ("count_scaled", False, True),
        ("payload_and_count_scaled", True, True),
    ]
    total = len(configs) * len(WEAK_ATTACK_SCALES)
    with tqdm(total=total, desc="weak_attack", unit="run", ascii=True) as progress:
        for name, scale_payload, scale_counts in configs:
            for scale in WEAK_ATTACK_SCALES:
                modified = consistency_preserving_scaled_features(
                    nodes,
                    edges,
                    split_source=base_features,
                    scale=scale,
                    scale_payload=scale_payload,
                    scale_counts=scale_counts,
                )
                _, metrics = smoke.fit_and_score(modified, threshold_quantile=threshold_quantile)
                rows.append(
                    metric_row(
                        "weak_attack_sensitivity",
                        metrics,
                        {
                            "ablation": name,
                            "weak_attack_scale": scale,
                        },
                    )
                )
                progress.update(1)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LFSES overfitting diagnostics.")
    parser.add_argument("--nodes", type=Path, default=DEFAULT_NODES)
    parser.add_argument("--edges", type=Path, default=DEFAULT_EDGES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--threshold-quantile", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=20260527)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    nodes, edges = load_window_tables(args.nodes, args.edges)
    features = prepare_features(nodes, edges, train_ratio=args.train_ratio, seed=args.seed)
    features_path = args.output_dir / "diagnostic_features.csv"
    features.to_csv(features_path, index=False)

    rows: list[dict[str, Any]] = []
    rows.extend(run_threshold_sweep(features))
    rows.extend(run_feature_ablation(features, threshold_quantile=args.threshold_quantile))
    rows.extend(run_weak_attack_sensitivity(nodes, edges, features, threshold_quantile=args.threshold_quantile))

    summary = pd.DataFrame(rows)
    summary_path = args.output_dir / "diagnostics_summary.csv"
    summary.to_csv(summary_path, index=False)
    manifest_path = args.output_dir / "diagnostics_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "purpose": "overfitting diagnostics: metrics expansion, threshold sweep, feature ablation, weak attack sensitivity",
                "weak_attack_scaling": "feature consistency preserving: node/edge tables are modified first, edge weight_log is recomputed from scaled edge weight, then window features are re-aggregated",
                "nodes": str(args.nodes),
                "edges": str(args.edges),
                "train_ratio": args.train_ratio,
                "threshold_quantiles": THRESHOLD_QUANTILES,
                "weak_attack_scales": WEAK_ATTACK_SCALES,
                "features": str(features_path),
                "summary": str(summary_path),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"features={features_path}")
    print(f"summary={summary_path}")
    print(f"manifest={manifest_path}")
    print(summary[["experiment", "ablation", "weak_attack_scale", "threshold_quantile", "fpr", "fnr", "balanced_accuracy", "tn", "fp", "fn", "tp"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
