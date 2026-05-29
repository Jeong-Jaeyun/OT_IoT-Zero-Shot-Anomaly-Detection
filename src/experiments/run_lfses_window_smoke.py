#!/usr/bin/env python3
"""
Smoke experiment for LFSES window features.

Protocol:
  - Train: first 70% of normal windows only.
  - Validation: remaining 30% of normal windows + all ransomware windows.
  - Model: shrinkage Mahalanobis energy on aggregated window graph features.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_NODES = ROOT / "data" / "processed" / "lfses_windows" / "network_only_endpoint" / "window_nodes.csv"
DEFAULT_EDGES = ROOT / "data" / "processed" / "lfses_windows" / "network_only_endpoint" / "window_edges.csv"
DEFAULT_OUTPUT = ROOT / "data" / "processed" / "experiments" / "lfses_window_smoke"

FEATURE_COLUMNS = [
    "num_nodes",
    "num_edges",
    "graph_density",
    "total_publish_count",
    "total_packet_count",
    "total_payload_energy",
    "mean_payload_size",
    "max_payload_energy",
    "topic_diversity_sum",
    "edge_weight_sum",
    "edge_weight_log_sum",
    "edge_payload_energy",
    "edge_topic_diversity_sum",
]

FEATURE_GROUPS = {
    "all": FEATURE_COLUMNS,
    "no_payload_energy": [
        column for column in FEATURE_COLUMNS
        if column not in {"total_payload_energy", "max_payload_energy", "edge_payload_energy"}
    ],
    "no_max_payload": [
        column for column in FEATURE_COLUMNS
        if column != "max_payload_energy"
    ],
    "no_packet_count": [
        column for column in FEATURE_COLUMNS
        if column not in {"total_packet_count", "edge_weight_sum", "edge_weight_log_sum"}
    ],
    "topology_only": [
        "num_nodes",
        "num_edges",
        "graph_density",
        "topic_diversity_sum",
        "edge_topic_diversity_sum",
    ],
    "semantic_only": [
        "topic_diversity_sum",
        "edge_topic_diversity_sum",
    ],
}


class MahalanobisEnergy:
    def __init__(self, epsilon: float = 1e-8) -> None:
        self.epsilon = float(epsilon)
        self.mean_: np.ndarray | None = None
        self.precision_: np.ndarray | None = None
        self.train_energy_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> None:
        if x.ndim != 2 or x.shape[0] < 2:
            raise ValueError("Need at least two normal training windows.")
        estimator = LedoitWolf().fit(x)
        covariance = estimator.covariance_ + self.epsilon * np.eye(x.shape[1])
        self.mean_ = estimator.location_
        self.precision_ = np.linalg.pinv(covariance)
        self.train_energy_ = self.score(x)

    def score(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.precision_ is None:
            raise RuntimeError("Model is not fitted.")
        centered = x - self.mean_
        return np.einsum("bi,ij,bj->b", centered, self.precision_, centered)


def load_tables(nodes_path: Path, edges_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    with tqdm(total=2, desc="load", unit="file", ascii=True) as progress:
        nodes = pd.read_csv(nodes_path)
        progress.update(1)
        edges = pd.read_csv(edges_path)
        progress.update(1)
    return nodes, edges


def window_metadata(nodes: pd.DataFrame) -> pd.DataFrame:
    meta_cols = ["window_id", "source_stem", "local_window_id", "window_start", "window_end", "scenario", "label", "split"]
    for optional in ("collection_id", "run_id", "profile", "variant", "seed", "scenario_family"):
        if optional in nodes.columns:
            meta_cols.append(optional)
    return (
        nodes.loc[:, meta_cols]
        .drop_duplicates("window_id")
        .sort_values(["scenario", "source_stem", "local_window_id"])
        .reset_index(drop=True)
    )


def aggregate_features(nodes: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    metadata = window_metadata(nodes)
    rows: list[dict[str, Any]] = []
    node_groups = {key: group for key, group in nodes.groupby("window_id", sort=False)}
    edge_groups = {key: group for key, group in edges.groupby("window_id", sort=False)}

    for meta in tqdm(metadata.itertuples(index=False), total=len(metadata), desc="features", unit="window", ascii=True):
        window_id = meta.window_id
        node_group = node_groups.get(window_id, pd.DataFrame())
        edge_group = edge_groups.get(window_id, pd.DataFrame())
        num_nodes = int(len(node_group))
        num_edges = int(len(edge_group))
        possible_edges = max(1.0, float(num_nodes * max(0, num_nodes - 1)))
        row = {
            "window_id": window_id,
            "source_stem": meta.source_stem,
            "local_window_id": int(meta.local_window_id),
            "window_start": meta.window_start,
            "window_end": meta.window_end,
            "scenario": meta.scenario,
            "label": int(meta.label),
            "split_source": meta.split,
            "collection_id": getattr(meta, "collection_id", ""),
            "run_id": getattr(meta, "run_id", ""),
            "profile": getattr(meta, "profile", ""),
            "variant": getattr(meta, "variant", ""),
            "seed": getattr(meta, "seed", ""),
            "scenario_family": getattr(meta, "scenario_family", ""),
            "num_nodes": num_nodes,
            "num_edges": num_edges,
            "graph_density": float(num_edges / possible_edges),
            "total_publish_count": float(node_group.get("publish_count", pd.Series(dtype=float)).sum()),
            "total_packet_count": float(node_group.get("packet_count", pd.Series(dtype=float)).sum()),
            "total_payload_energy": float(node_group.get("payload_energy", pd.Series(dtype=float)).sum()),
            "mean_payload_size": float(node_group.get("payload_size_mean", pd.Series(dtype=float)).mean()) if num_nodes else 0.0,
            "max_payload_energy": float(node_group.get("payload_energy", pd.Series(dtype=float)).max()) if num_nodes else 0.0,
            "topic_diversity_sum": float(node_group.get("topic_diversity", pd.Series(dtype=float)).sum()),
            "edge_weight_sum": float(edge_group.get("weight", pd.Series(dtype=float)).sum()),
            "edge_weight_log_sum": float(edge_group.get("weight_log", pd.Series(dtype=float)).sum()),
            "edge_payload_energy": float(edge_group.get("payload_energy", pd.Series(dtype=float)).sum()),
            "edge_topic_diversity_sum": float(edge_group.get("topic_diversity", pd.Series(dtype=float)).sum()),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def assign_experiment_split(features: pd.DataFrame, train_ratio: float, seed: int) -> pd.DataFrame:
    working = features.sort_values(["scenario", "source_stem", "local_window_id"]).reset_index(drop=True).copy()
    working["experiment_split"] = "validation"
    working["validation_sequence"] = -1
    normal_mask = working["label"].eq(0)
    normal = working.loc[normal_mask].sort_values(["source_stem", "local_window_id"])
    train_count = max(2, int(np.floor(len(normal) * train_ratio)))
    train_indices = normal.index[:train_count]
    working.loc[train_indices, "experiment_split"] = "train"
    validation_indices = working.index[working["experiment_split"].eq("validation")].to_numpy()
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(validation_indices)
    working.loc[shuffled, "validation_sequence"] = np.arange(len(shuffled))
    return working


def score_margin_stats(scored: pd.DataFrame, val_mask: pd.Series) -> dict[str, float | None]:
    validation = scored.loc[val_mask].copy()
    if validation.empty:
        return {
            "score_margin_mean": None,
            "score_margin_median": None,
            "score_margin_min": None,
            "normal_score_margin_mean": None,
            "attack_score_margin_mean": None,
        }
    margins = validation["energy"] - validation["decision_threshold"]
    normal_margins = margins[validation["label"].eq(0)]
    attack_margins = margins[validation["label"].eq(1)]
    return {
        "score_margin_mean": float(margins.mean()),
        "score_margin_median": float(margins.median()),
        "score_margin_min": float(margins.min()),
        "normal_score_margin_mean": float(normal_margins.mean()) if len(normal_margins) else None,
        "attack_score_margin_mean": float(attack_margins.mean()) if len(attack_margins) else None,
    }


def per_group_confusion(scored: pd.DataFrame, val_mask: pd.Series, group_column: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if group_column not in scored.columns:
        return rows
    validation = scored.loc[val_mask].copy()
    for value, group in validation.groupby(group_column, dropna=False):
        y_true = group["label"].to_numpy(dtype=int)
        y_pred = group["predicted_label"].to_numpy(dtype=int)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = [int(item) for item in cm.ravel()]
        rows.append(
            {
                group_column: str(value),
                "windows": int(len(group)),
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
            }
        )
    return rows


def fit_and_score(
    features: pd.DataFrame,
    threshold_quantile: float,
    feature_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if feature_columns is None:
        feature_columns = FEATURE_COLUMNS
    train_mask = features["experiment_split"].eq("train") & features["label"].eq(0)
    val_mask = features["experiment_split"].eq("validation")
    x_train_raw = features.loc[train_mask, feature_columns].to_numpy(dtype=float)
    x_all_raw = features.loc[:, feature_columns].to_numpy(dtype=float)

    with tqdm(total=3, desc="train", unit="step", ascii=True) as progress:
        scaler = StandardScaler().fit(x_train_raw)
        progress.update(1)
        x_train = scaler.transform(x_train_raw)
        x_all = scaler.transform(x_all_raw)
        progress.update(1)
        model = MahalanobisEnergy()
        model.fit(x_train)
        progress.update(1)

    with tqdm(total=3, desc="evaluate", unit="step", ascii=True) as progress:
        scored = features.copy()
        scored["energy"] = model.score(x_all)
        progress.update(1)
        threshold = float(np.quantile(model.train_energy_, threshold_quantile))
        scored["decision_threshold"] = threshold
        scored["predicted_label"] = (scored["energy"] >= threshold).astype(int)
        progress.update(1)
        y_true = scored.loc[val_mask, "label"].to_numpy(dtype=int)
        y_score = scored.loc[val_mask, "energy"].to_numpy(dtype=float)
        y_pred = scored.loc[val_mask, "predicted_label"].to_numpy(dtype=int)
        progress.update(1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(value) for value in cm.ravel()]
    fpr = float(fp / max(1, fp + tn))
    fnr = float(fn / max(1, fn + tp))
    tnr = float(tn / max(1, tn + fp))
    balanced_accuracy = float((recall + tnr) / 2.0)
    train_normal_mask = scored["experiment_split"].eq("train") & scored["label"].eq(0)
    val_normal_mask = scored["experiment_split"].eq("validation") & scored["label"].eq(0)
    train_normal_alarm_rate = float(scored.loc[train_normal_mask, "predicted_label"].mean()) if train_normal_mask.any() else None
    validation_normal_alarm_rate = float(scored.loc[val_normal_mask, "predicted_label"].mean()) if val_normal_mask.any() else None
    metrics = {
        "threshold_quantile": threshold_quantile,
        "threshold": threshold,
        "train_windows": int(train_mask.sum()),
        "validation_windows": int(val_mask.sum()),
        "validation_normal_windows": int(((scored["experiment_split"] == "validation") & (scored["label"] == 0)).sum()),
        "validation_attack_windows": int(((scored["experiment_split"] == "validation") & (scored["label"] == 1)).sum()),
        "auroc": float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else None,
        "auprc": float(average_precision_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else None,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr": fpr,
        "fnr": fnr,
        "tnr": tnr,
        "balanced_accuracy": balanced_accuracy,
        "train_normal_alarm_rate": train_normal_alarm_rate,
        "validation_normal_alarm_rate": validation_normal_alarm_rate,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(y_true, y_pred, zero_division=0, output_dict=True),
        **score_margin_stats(scored, val_mask),
        "per_scenario_confusion": per_group_confusion(scored, val_mask, "scenario"),
        "per_profile_confusion": per_group_confusion(scored, val_mask, "profile"),
        "per_variant_confusion": per_group_confusion(scored, val_mask, "variant"),
        "per_seed_confusion": per_group_confusion(scored, val_mask, "seed"),
        "per_capture_confusion": per_group_confusion(scored, val_mask, "source_stem"),
        "feature_columns": feature_columns,
    }
    return scored, metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LFSES window-feature smoke experiment.")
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
    nodes, edges = load_tables(args.nodes, args.edges)
    features = aggregate_features(nodes, edges)
    features = assign_experiment_split(features, train_ratio=args.train_ratio, seed=args.seed)
    scored, metrics = fit_and_score(features, threshold_quantile=args.threshold_quantile)

    scores_path = args.output_dir / "scores.csv"
    metrics_path = args.output_dir / "metrics.json"
    scored.to_csv(scores_path, index=False)
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": "train on first 70% normal windows; validate on remaining normal + all attack windows",
        "seed": args.seed,
        "nodes": str(args.nodes),
        "edges": str(args.edges),
        **metrics,
    }
    metrics_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"scores={scores_path}")
    print(f"metrics={metrics_path}")
    print(
        "summary="
        f"train={metrics['train_windows']} "
        f"val={metrics['validation_windows']} "
        f"normal_val={metrics['validation_normal_windows']} "
        f"attack_val={metrics['validation_attack_windows']} "
        f"auroc={metrics['auroc']} "
        f"auprc={metrics['auprc']} "
        f"f1={metrics['f1']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
