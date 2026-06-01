#!/usr/bin/env python3
"""Paper-facing Mahalanobis analysis for LFSES descriptors.

This runner focuses on explanation and validation around the Mahalanobis head:
descriptor ablation, external baselines, threshold robustness, energy
separation, covariance-whitened contributions, and computational cost.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENTS_DIR))

import run_lfses_schedule_experiment as schedule
import run_lfses_window_smoke as smoke
from split_utils import validation_split_id


EXPERIMENT_NAME = "lfses_mahalanobis_main_analysis"
DEFAULT_OUTPUT_ROOT = ROOT / "results" / EXPERIMENT_NAME
DEFAULT_FIGURES_DIR = ROOT / "results" / "figures" / "mahalanobis_main_analysis"
DEFAULT_THRESHOLD_QUANTILES = [0.95, 0.975, 0.99, 0.995]

PAYLOAD_ENERGY_COLUMNS = ["total_payload_energy", "mean_payload_size", "max_payload_energy", "edge_payload_energy"]
TOPIC_DIVERSITY_COLUMNS = ["topic_diversity_sum", "edge_topic_diversity_sum"]
TOPOLOGY_COLUMNS = ["num_nodes", "num_edges", "graph_density"]
EDGE_COLUMNS = ["num_edges", "edge_weight_sum", "edge_weight_log_sum", "edge_payload_energy", "edge_topic_diversity_sum"]
NODE_WINDOW_AGGREGATE_COLUMNS = [
    "num_nodes",
    "total_publish_count",
    "total_packet_count",
    "total_payload_energy",
    "mean_payload_size",
    "max_payload_energy",
    "topic_diversity_sum",
]

DESCRIPTOR_VARIANTS = {
    "full_lfses": {
        "label": "Full LFSES",
        "columns": smoke.FEATURE_COLUMNS,
        "meaning": "all LFSES descriptor components",
    },
    "without_payload_energy": {
        "label": "w/o payload energy",
        "columns": [column for column in smoke.FEATURE_COLUMNS if column not in PAYLOAD_ENERGY_COLUMNS],
        "meaning": "remove payload size and intensity columns",
    },
    "without_topic_diversity": {
        "label": "w/o topic diversity",
        "columns": [column for column in smoke.FEATURE_COLUMNS if column not in TOPIC_DIVERSITY_COLUMNS],
        "meaning": "remove topic diversity columns",
    },
    "topology_only": {
        "label": "topology only",
        "columns": TOPOLOGY_COLUMNS,
        "meaning": "graph topology descriptors only",
    },
    "edge_only": {
        "label": "edge-only",
        "columns": EDGE_COLUMNS,
        "meaning": "edge relation descriptors only",
    },
    "node_window_aggregate_only": {
        "label": "node/window aggregate only",
        "columns": NODE_WINDOW_AGGREGATE_COLUMNS,
        "meaning": "aggregate node/window descriptors without edge relation features",
    },
}

BASELINE_METHODS = [
    "mahalanobis",
    "euclidean_l2",
    "zscore_max",
    "isolation_forest",
    "one_class_svm",
    "lof",
]
METHOD_LABELS = {
    "mahalanobis": "Mahalanobis",
    "euclidean_l2": "Euclidean L2",
    "zscore_max": "Z-score max",
    "isolation_forest": "Isolation Forest",
    "one_class_svm": "One-Class SVM",
    "lof": "LOF",
    "aggregate_only_mahalanobis": "Aggregate-only Mahalanobis",
}


def parse_float_list(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def portable_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def numeric(frame: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    for column in columns:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def save_figure(fig: plt.Figure, figures_dir: Path, stem: str) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / f"{stem}.png", dpi=180, bbox_inches="tight")
    fig.savefig(figures_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


class MahalanobisHead:
    def __init__(self, epsilon: float = 1e-8) -> None:
        self.epsilon = float(epsilon)
        self.mean_: np.ndarray | None = None
        self.covariance_: np.ndarray | None = None
        self.precision_: np.ndarray | None = None
        self.precision_sqrt_: np.ndarray | None = None
        self.train_energy_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> None:
        estimator = LedoitWolf().fit(x)
        covariance = estimator.covariance_ + self.epsilon * np.eye(x.shape[1])
        eigvals, eigvecs = np.linalg.eigh(covariance)
        eigvals = np.clip(eigvals, self.epsilon, None)
        self.mean_ = estimator.location_
        self.covariance_ = covariance
        self.precision_ = eigvecs @ np.diag(1.0 / eigvals) @ eigvecs.T
        self.precision_sqrt_ = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
        self.train_energy_ = self.score(x)

    def score(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.precision_ is None:
            raise RuntimeError("MahalanobisHead is not fitted.")
        centered = x - self.mean_
        return np.einsum("bi,ij,bj->b", centered, self.precision_, centered)

    def whitened_contributions(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.precision_sqrt_ is None:
            raise RuntimeError("MahalanobisHead is not fitted.")
        whitened = (x - self.mean_) @ self.precision_sqrt_.T
        return np.square(whitened)


def split_features(features: pd.DataFrame, train_ratio: float, split_seed: int) -> pd.DataFrame:
    return smoke.assign_experiment_split(features, train_ratio=train_ratio, seed=split_seed)


def prepare_policy_features(policy: str, mode: str, train_ratio: float, split_seed: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    start = time.perf_counter()
    nodes, edges = schedule.combine_inputs(policy, mode)
    loaded_at = time.perf_counter()
    features = smoke.aggregate_features(nodes, edges)
    aggregated_at = time.perf_counter()
    features = split_features(features, train_ratio=train_ratio, split_seed=split_seed)
    split_at = time.perf_counter()
    timing = {
        "policy": policy,
        "mode": mode,
        "load_input_seconds": loaded_at - start,
        "aggregate_feature_seconds": aggregated_at - loaded_at,
        "split_seconds": split_at - aggregated_at,
        "feature_preparation_seconds": split_at - start,
        "windows": int(len(features)),
        "train_windows": int(features["experiment_split"].eq("train").sum()),
        "validation_windows": int(features["experiment_split"].eq("validation").sum()),
        "validation_split_id": validation_split_id(features),
    }
    return features, timing


def scaled_matrices(features: pd.DataFrame, columns: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.Series, pd.Series]:
    train_mask = features["experiment_split"].eq("train") & features["label"].eq(0)
    val_mask = features["experiment_split"].eq("validation")
    scaler = StandardScaler().fit(features.loc[train_mask, columns].to_numpy(dtype=float))
    x_train = scaler.transform(features.loc[train_mask, columns].to_numpy(dtype=float))
    x_all = scaler.transform(features.loc[:, columns].to_numpy(dtype=float))
    x_val = scaler.transform(features.loc[val_mask, columns].to_numpy(dtype=float))
    return x_train, x_all, x_val, train_mask, val_mask


def metrics_at_threshold(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> dict[str, Any]:
    y_pred = (y_score >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    tn, fp, fn, tp = [int(value) for value in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()]
    fpr = float(fp / max(1, fp + tn))
    fnr = float(fn / max(1, fn + tp))
    tnr = float(tn / max(1, tn + fp))
    return {
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr": fpr,
        "fnr": fnr,
        "balanced_accuracy": float((recall + tnr) / 2.0),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def score_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> dict[str, Any]:
    metrics = metrics_at_threshold(y_true, y_score, threshold)
    metrics["auroc"] = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else None
    metrics["auprc"] = float(average_precision_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else None
    metrics["score_unique_count"] = int(np.unique(np.round(y_score, decimals=12)).size)
    return metrics


def fit_score_mahalanobis(features: pd.DataFrame, columns: list[str], threshold_quantile: float) -> tuple[pd.DataFrame, dict[str, Any], MahalanobisHead, np.ndarray, np.ndarray]:
    x_train, x_all, x_val, train_mask, val_mask = scaled_matrices(features, columns)
    fit_start = time.perf_counter()
    model = MahalanobisHead()
    model.fit(x_train)
    fit_seconds = time.perf_counter() - fit_start
    score_start = time.perf_counter()
    energy = model.score(x_all)
    score_seconds = time.perf_counter() - score_start
    threshold = float(np.quantile(model.train_energy_, threshold_quantile))
    scored = features.copy()
    scored["energy"] = energy
    scored["decision_threshold"] = threshold
    scored["predicted_label"] = (scored["energy"] >= threshold).astype(int)
    y_true = scored.loc[val_mask, "label"].to_numpy(dtype=int)
    y_score = scored.loc[val_mask, "energy"].to_numpy(dtype=float)
    metrics = {
        **score_metrics(y_true, y_score, threshold),
        "threshold_quantile": threshold_quantile,
        "train_windows": int(train_mask.sum()),
        "validation_windows": int(val_mask.sum()),
        "validation_normal_windows": int((val_mask & scored["label"].eq(0)).sum()),
        "validation_attack_windows": int((val_mask & scored["label"].eq(1)).sum()),
        "fit_time_seconds": fit_seconds,
        "score_time_seconds": score_seconds,
        "score_time_per_window_ms": 1000.0 * score_seconds / max(1, len(scored)),
    }
    return scored, metrics, model, x_all, x_train


def baseline_energy(method: str, x_train: np.ndarray, x_all: np.ndarray, random_state: int) -> tuple[np.ndarray, np.ndarray, float, float]:
    fit_start = time.perf_counter()
    if method == "mahalanobis":
        model = MahalanobisHead()
        model.fit(x_train)
        fit_seconds = time.perf_counter() - fit_start
        score_start = time.perf_counter()
        all_energy = model.score(x_all)
        train_energy = model.score(x_train)
        score_seconds = time.perf_counter() - score_start
        return train_energy, all_energy, fit_seconds, score_seconds
    if method == "euclidean_l2":
        center = x_train.mean(axis=0)
        fit_seconds = time.perf_counter() - fit_start
        score_start = time.perf_counter()
        all_energy = np.sum(np.square(x_all - center), axis=1)
        train_energy = np.sum(np.square(x_train - center), axis=1)
        score_seconds = time.perf_counter() - score_start
        return train_energy, all_energy, fit_seconds, score_seconds
    if method == "zscore_max":
        center = x_train.mean(axis=0)
        scale = np.clip(x_train.std(axis=0), 1e-8, None)
        fit_seconds = time.perf_counter() - fit_start
        score_start = time.perf_counter()
        all_energy = np.max(np.abs((x_all - center) / scale), axis=1)
        train_energy = np.max(np.abs((x_train - center) / scale), axis=1)
        score_seconds = time.perf_counter() - score_start
        return train_energy, all_energy, fit_seconds, score_seconds
    if method == "isolation_forest":
        model = IsolationForest(n_estimators=200, contamination="auto", random_state=random_state, n_jobs=-1)
        model.fit(x_train)
        fit_seconds = time.perf_counter() - fit_start
        score_start = time.perf_counter()
        all_energy = -model.decision_function(x_all)
        train_energy = -model.decision_function(x_train)
        score_seconds = time.perf_counter() - score_start
        return train_energy, all_energy, fit_seconds, score_seconds
    if method == "one_class_svm":
        model = OneClassSVM(kernel="rbf", gamma="scale", nu=0.01)
        model.fit(x_train)
        fit_seconds = time.perf_counter() - fit_start
        score_start = time.perf_counter()
        all_energy = -model.decision_function(x_all).ravel()
        train_energy = -model.decision_function(x_train).ravel()
        score_seconds = time.perf_counter() - score_start
        return train_energy, all_energy, fit_seconds, score_seconds
    if method == "lof":
        model = LocalOutlierFactor(n_neighbors=35, novelty=True, contamination=0.01, n_jobs=-1)
        model.fit(x_train)
        fit_seconds = time.perf_counter() - fit_start
        score_start = time.perf_counter()
        all_energy = -model.decision_function(x_all)
        train_energy = -model.decision_function(x_train)
        score_seconds = time.perf_counter() - score_start
        return train_energy, all_energy, fit_seconds, score_seconds
    raise ValueError(f"Unsupported baseline method: {method}")


def run_descriptor_ablation(args: argparse.Namespace, feature_by_policy: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for policy, features in feature_by_policy.items():
        for variant, spec in DESCRIPTOR_VARIANTS.items():
            columns = list(spec["columns"])
            for quantile in args.threshold_quantiles:
                scored, metrics, _, _, _ = fit_score_mahalanobis(features, columns, quantile)
                rows.append(
                    {
                        "policy": policy,
                        "descriptor_variant": variant,
                        "descriptor_label": spec["label"],
                        "descriptor_meaning": spec["meaning"],
                        "feature_count": len(columns),
                        "feature_columns": "|".join(columns),
                        **metrics,
                    }
                )
    return pd.DataFrame(rows)


def run_baselines(args: argparse.Namespace, feature_by_policy: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    cost_rows: list[dict[str, Any]] = []
    for policy, features in feature_by_policy.items():
        val_mask = features["experiment_split"].eq("validation")
        y_true = features.loc[val_mask, "label"].to_numpy(dtype=int)
        for method in BASELINE_METHODS:
            columns = list(DESCRIPTOR_VARIANTS["full_lfses"]["columns"])
            x_train, x_all, _, train_mask, _ = scaled_matrices(features, columns)
            train_energy, all_energy, fit_seconds, score_seconds = baseline_energy(method, x_train, x_all, args.split_seed)
            threshold = float(np.quantile(train_energy, args.main_threshold_quantile))
            y_score = all_energy[val_mask.to_numpy(dtype=bool)]
            rows.append(
                {
                    "policy": policy,
                    "method": method,
                    "method_label": METHOD_LABELS[method],
                    "feature_space": "full_lfses",
                    "feature_count": len(columns),
                    "threshold_quantile": args.main_threshold_quantile,
                    **score_metrics(y_true, y_score, threshold),
                }
            )
            cost_rows.append(
                {
                    "policy": policy,
                    "method": method,
                    "method_label": METHOD_LABELS[method],
                    "feature_space": "full_lfses",
                    "feature_count": len(columns),
                    "train_windows": int(train_mask.sum()),
                    "score_windows": int(len(features)),
                    "fit_time_seconds": fit_seconds,
                    "score_time_seconds": score_seconds,
                    "score_time_per_window_ms": 1000.0 * score_seconds / max(1, len(features)),
                }
            )
        columns = list(DESCRIPTOR_VARIANTS["node_window_aggregate_only"]["columns"])
        x_train, x_all, _, train_mask, _ = scaled_matrices(features, columns)
        train_energy, all_energy, fit_seconds, score_seconds = baseline_energy("mahalanobis", x_train, x_all, args.split_seed)
        threshold = float(np.quantile(train_energy, args.main_threshold_quantile))
        y_score = all_energy[val_mask.to_numpy(dtype=bool)]
        rows.append(
            {
                "policy": policy,
                "method": "aggregate_only_mahalanobis",
                "method_label": METHOD_LABELS["aggregate_only_mahalanobis"],
                "feature_space": "node_window_aggregate_only",
                "feature_count": len(columns),
                "threshold_quantile": args.main_threshold_quantile,
                **score_metrics(y_true, y_score, threshold),
            }
        )
        cost_rows.append(
            {
                "policy": policy,
                "method": "aggregate_only_mahalanobis",
                "method_label": METHOD_LABELS["aggregate_only_mahalanobis"],
                "feature_space": "node_window_aggregate_only",
                "feature_count": len(columns),
                "train_windows": int(train_mask.sum()),
                "score_windows": int(len(features)),
                "fit_time_seconds": fit_seconds,
                "score_time_seconds": score_seconds,
                "score_time_per_window_ms": 1000.0 * score_seconds / max(1, len(features)),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(cost_rows)


def run_explanation(args: argparse.Namespace, feature_by_policy: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    score_frames: list[pd.DataFrame] = []
    family_rows: list[dict[str, Any]] = []
    contribution_rows: list[dict[str, Any]] = []
    contribution_family_rows: list[dict[str, Any]] = []
    columns = list(DESCRIPTOR_VARIANTS["full_lfses"]["columns"])
    for policy, features in feature_by_policy.items():
        scored, _, model, x_all, _ = fit_score_mahalanobis(features, columns, args.main_threshold_quantile)
        scored.insert(0, "policy", policy)
        score_frames.append(scored)
        threshold = float(scored["decision_threshold"].iloc[0])
        validation = scored.loc[scored["experiment_split"].eq("validation")].copy()
        attacks = validation.loc[validation["label"].eq(1)].copy()
        for family, group in attacks.groupby("profile", dropna=False):
            energy = group["energy"].to_numpy(dtype=float)
            predicted = group["predicted_label"].to_numpy(dtype=int)
            family_rows.append(
                {
                    "policy": policy,
                    "family": str(family),
                    "attack_windows": int(len(group)),
                    "tp": int(predicted.sum()),
                    "fn": int(len(group) - predicted.sum()),
                    "recall": float(predicted.mean()) if len(group) else None,
                    "energy_q25": float(np.quantile(energy, 0.25)),
                    "energy_q50": float(np.quantile(energy, 0.50)),
                    "energy_q75": float(np.quantile(energy, 0.75)),
                    "threshold": threshold,
                    "median_margin": float(np.quantile(energy, 0.50) - threshold),
                    "above_threshold_rate": float((energy >= threshold).mean()),
                }
            )
        contributions = model.whitened_contributions(x_all)
        contribution_frame = pd.DataFrame(contributions, columns=columns)
        contribution_frame["label"] = scored["label"].to_numpy(dtype=int)
        contribution_frame["experiment_split"] = scored["experiment_split"].to_numpy()
        contribution_frame["profile"] = scored["profile"].astype(str).to_numpy()
        normal = contribution_frame.loc[
            contribution_frame["experiment_split"].eq("validation") & contribution_frame["label"].eq(0),
            columns,
        ]
        attack = contribution_frame.loc[
            contribution_frame["experiment_split"].eq("validation") & contribution_frame["label"].eq(1),
            columns,
        ]
        for feature in columns:
            normal_mean = float(normal[feature].mean())
            attack_mean = float(attack[feature].mean())
            contribution_rows.append(
                {
                    "policy": policy,
                    "feature": feature,
                    "normal_mean_contribution": normal_mean,
                    "attack_mean_contribution": attack_mean,
                    "attack_minus_normal": attack_mean - normal_mean,
                    "attack_over_normal": attack_mean / max(1e-12, normal_mean),
                }
            )
        attack_contrib = contribution_frame.loc[
            contribution_frame["experiment_split"].eq("validation") & contribution_frame["label"].eq(1),
            ["profile", *columns],
        ]
        for family, group in attack_contrib.groupby("profile", dropna=False):
            for feature in columns:
                contribution_family_rows.append(
                    {
                        "policy": policy,
                        "family": str(family),
                        "feature": feature,
                        "mean_contribution": float(group[feature].mean()),
                        "median_contribution": float(group[feature].median()),
                    }
                )
    return (
        pd.concat(score_frames, ignore_index=True),
        pd.DataFrame(family_rows),
        pd.DataFrame(contribution_rows),
        pd.DataFrame(contribution_family_rows),
    )


def aggregate_mean_std(frame: pd.DataFrame, group_cols: list[str], metrics: list[str]) -> pd.DataFrame:
    summary = frame.groupby(group_cols, dropna=False)[metrics].agg(["mean", "std"]).reset_index()
    summary.columns = [
        "_".join(part for part in column if part) if isinstance(column, tuple) else column
        for column in summary.columns
    ]
    return summary


def plot_metric_panels(frame: pd.DataFrame, group_col: str, label_col: str, figures_dir: Path, stem: str, title: str) -> None:
    metrics = [
        ("f1", "F1", (0.0, 1.02)),
        ("fpr", "Validation FPR", None),
        ("recall", "Recall", (0.0, 1.02)),
        ("precision", "Precision", (0.0, 1.02)),
        ("auroc", "AUROC", (0.0, 1.02)),
        ("auprc", "AUPRC", (0.0, 1.02)),
    ]
    labels = frame[[group_col, label_col]].drop_duplicates().set_index(group_col)[label_col].to_dict()
    groups = frame[group_col].drop_duplicates().tolist()
    x = np.arange(len(groups))
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), sharex=True)
    for axis, (metric, ylabel, ylim) in zip(axes.ravel(), metrics):
        mean_col = f"{metric}_mean"
        std_col = f"{metric}_std"
        y = frame.set_index(group_col).reindex(groups)[mean_col].to_numpy(dtype=float)
        yerr = frame.set_index(group_col).reindex(groups)[std_col].fillna(0.0).to_numpy(dtype=float)
        axis.bar(x, y, yerr=yerr, capsize=3, color="#4C78A8", alpha=0.82)
        axis.set_title(ylabel)
        axis.set_ylabel(ylabel)
        if ylim is not None:
            axis.set_ylim(*ylim)
        elif metric == "fpr":
            axis.set_ylim(0.0, max(0.05, float(np.nanmax(y + yerr)) * 1.25))
        axis.grid(axis="y", alpha=0.25)
    for axis in axes[1]:
        axis.set_xticks(x)
        axis.set_xticklabels([labels.get(group, group) for group in groups], rotation=25, ha="right")
    fig.suptitle(title)
    fig.tight_layout()
    save_figure(fig, figures_dir, stem)


def plot_threshold_robustness(threshold_rows: pd.DataFrame, figures_dir: Path) -> None:
    full = threshold_rows.loc[threshold_rows["descriptor_variant"].eq("full_lfses")].copy()
    summary = aggregate_mean_std(full, ["threshold_quantile"], ["f1", "fpr", "recall", "precision", "auroc", "auprc"])
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
    metrics = [
        ("f1", "F1"),
        ("fpr", "Validation FPR"),
        ("recall", "Recall"),
        ("precision", "Precision"),
        ("auroc", "AUROC"),
        ("auprc", "AUPRC"),
    ]
    x = summary["threshold_quantile"].to_numpy(dtype=float)
    for axis, (metric, ylabel) in zip(axes.ravel(), metrics):
        axis.errorbar(
            x,
            summary[f"{metric}_mean"].to_numpy(dtype=float),
            yerr=summary[f"{metric}_std"].fillna(0.0).to_numpy(dtype=float),
            marker="o",
            linewidth=2,
            capsize=3,
        )
        axis.set_title(ylabel)
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.25)
        if metric != "fpr":
            axis.set_ylim(0.0, 1.02)
    for axis in axes[1]:
        axis.set_xlabel("Train-normal threshold quantile")
    fig.suptitle("Mahalanobis Threshold Calibration Robustness")
    fig.tight_layout()
    save_figure(fig, figures_dir, "threshold_calibration_robustness")


def plot_energy_separation(scores: pd.DataFrame, figures_dir: Path) -> None:
    validation = scores.loc[scores["experiment_split"].eq("validation")].copy()
    validation["group"] = np.where(validation["label"].astype(int).eq(0), "normal", "attack")
    groups = ["normal", "attack"]
    data = [
        np.log10(np.clip(validation.loc[validation["group"].eq(group), "energy"].to_numpy(dtype=float), 0.0, None) + 1e-9)
        for group in groups
    ]
    fig, axis = plt.subplots(figsize=(7, 5))
    box = axis.boxplot(data, labels=groups, showfliers=False, patch_artist=True, medianprops={"color": "#111111"})
    for patch, color in zip(box["boxes"], ["#72B7B2", "#E45756"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    axis.set_ylabel("log10 Mahalanobis energy")
    axis.set_title("Normal vs Attack Energy Separation")
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save_figure(fig, figures_dir, "mahalanobis_energy_separation")


def plot_family_energy(family_summary: pd.DataFrame, figures_dir: Path) -> None:
    summary = (
        family_summary.groupby("family", dropna=False)
        .agg(median_margin=("median_margin", "mean"), recall=("recall", "mean"))
        .reset_index()
        .sort_values("median_margin")
    )
    fig, axis = plt.subplots(figsize=(10, 5.5))
    colors = ["#E45756" if value < 0 else "#4C78A8" for value in summary["median_margin"]]
    axis.barh(summary["family"], summary["median_margin"], color=colors, alpha=0.82)
    axis.axvline(0, color="#111111", linewidth=1)
    axis.set_xlabel("Mean family median margin: median energy - threshold")
    axis.set_title("Mahalanobis Family Energy Margin")
    axis.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    save_figure(fig, figures_dir, "family_energy_margin")


def plot_contributions(contrib: pd.DataFrame, figures_dir: Path) -> None:
    summary = (
        contrib.groupby("feature", dropna=False)
        .agg(attack_minus_normal=("attack_minus_normal", "mean"), attack_over_normal=("attack_over_normal", "mean"))
        .reset_index()
        .sort_values("attack_minus_normal", ascending=False)
        .head(10)
    )
    fig, axis = plt.subplots(figsize=(10, 5.5))
    axis.barh(summary["feature"][::-1], summary["attack_minus_normal"][::-1], color="#F58518", alpha=0.85)
    axis.set_xlabel("Mean attack - normal whitened squared contribution")
    axis.set_title("Top Covariance-Whitened Feature Contributions")
    axis.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    save_figure(fig, figures_dir, "whitened_feature_contribution")


def plot_cost(cost: pd.DataFrame, feature_timing: pd.DataFrame, figures_dir: Path) -> None:
    summary = aggregate_mean_std(cost, ["method", "method_label"], ["fit_time_seconds", "score_time_per_window_ms"])
    methods = summary["method"].tolist()
    labels = summary["method_label"].tolist()
    x = np.arange(len(methods))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for axis, metric, ylabel in [
        (axes[0], "fit_time_seconds", "Fit time (s)"),
        (axes[1], "score_time_per_window_ms", "Score time / window (ms)"),
    ]:
        axis.bar(
            x,
            summary[f"{metric}_mean"].to_numpy(dtype=float),
            yerr=summary[f"{metric}_std"].fillna(0.0).to_numpy(dtype=float),
            capsize=3,
            color="#54A24B",
            alpha=0.82,
        )
        axis.set_ylabel(ylabel)
        axis.set_xticks(x)
        axis.set_xticklabels(labels, rotation=25, ha="right")
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle("Energy-Head Computational Cost")
    fig.tight_layout()
    save_figure(fig, figures_dir, "computational_cost")

    prep = feature_timing["feature_preparation_seconds"].to_numpy(dtype=float)
    fig, axis = plt.subplots(figsize=(7, 4))
    axis.bar(feature_timing["policy"], prep, color="#B279A2", alpha=0.82)
    axis.set_ylabel("Feature preparation time (s)")
    axis.set_title("LFSES Feature Preparation Cost")
    axis.tick_params(axis="x", rotation=20)
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save_figure(fig, figures_dir, "feature_preparation_cost")


def write_readme(args: argparse.Namespace, paths: dict[str, Path]) -> None:
    lines = [
        "# LFSES Mahalanobis Main Analysis",
        "",
        "Paper-facing analysis for using the Mahalanobis energy head as the main detector.",
        "",
        "Included axes:",
        "",
        "- descriptor ablation",
        "- external baseline comparison",
        "- threshold calibration robustness",
        "- normal/attack and family energy explanation",
        "- covariance-whitened contribution analysis",
        "- computational cost",
        "",
        "Primary CSV outputs:",
        "",
    ]
    for key, path in paths.items():
        lines.append(f"- `{path.name}`: `{key}`")
    lines.extend(
        [
            "",
            "Figures are written to:",
            "",
            "```text",
            portable_path(args.figures_dir),
            "```",
        ]
    )
    (args.output_root / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, Path]:
    args.output_root.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    feature_by_policy: dict[str, pd.DataFrame] = {}
    timing_rows: list[dict[str, Any]] = []
    for policy in args.policies:
        features, timing = prepare_policy_features(policy, args.mode, args.train_ratio, args.split_seed)
        feature_by_policy[policy] = features
        timing_rows.append(timing)

    feature_timing = pd.DataFrame(timing_rows)
    descriptor_ablation = run_descriptor_ablation(args, feature_by_policy)
    baseline_comparison, cost = run_baselines(args, feature_by_policy)
    scores, family_energy, contribution, contribution_family = run_explanation(args, feature_by_policy)

    descriptor_q99 = descriptor_ablation.loc[
        np.isclose(descriptor_ablation["threshold_quantile"].astype(float), args.main_threshold_quantile)
    ].copy()
    descriptor_summary = aggregate_mean_std(
        descriptor_q99,
        ["descriptor_variant", "descriptor_label"],
        ["f1", "fpr", "recall", "precision", "auroc", "auprc", "balanced_accuracy"],
    )
    baseline_summary = aggregate_mean_std(
        baseline_comparison,
        ["method", "method_label", "feature_space"],
        ["f1", "fpr", "recall", "precision", "auroc", "auprc", "balanced_accuracy"],
    )
    cost_summary = aggregate_mean_std(
        cost,
        ["method", "method_label", "feature_space"],
        ["fit_time_seconds", "score_time_seconds", "score_time_per_window_ms"],
    )

    paths = {
        "feature_preparation_cost": args.output_root / "feature_preparation_cost.csv",
        "descriptor_ablation": args.output_root / "descriptor_ablation.csv",
        "descriptor_ablation_summary": args.output_root / "descriptor_ablation_summary.csv",
        "baseline_comparison": args.output_root / "baseline_comparison.csv",
        "baseline_comparison_summary": args.output_root / "baseline_comparison_summary.csv",
        "computational_cost": args.output_root / "computational_cost.csv",
        "computational_cost_summary": args.output_root / "computational_cost_summary.csv",
        "mahalanobis_full_lfses_scores": args.output_root / "mahalanobis_full_lfses_scores.csv",
        "family_energy_summary": args.output_root / "family_energy_summary.csv",
        "whitened_contribution_summary": args.output_root / "whitened_contribution_summary.csv",
        "whitened_contribution_by_family": args.output_root / "whitened_contribution_by_family.csv",
    }
    feature_timing.to_csv(paths["feature_preparation_cost"], index=False)
    descriptor_ablation.to_csv(paths["descriptor_ablation"], index=False)
    descriptor_summary.to_csv(paths["descriptor_ablation_summary"], index=False)
    baseline_comparison.to_csv(paths["baseline_comparison"], index=False)
    baseline_summary.to_csv(paths["baseline_comparison_summary"], index=False)
    cost.to_csv(paths["computational_cost"], index=False)
    cost_summary.to_csv(paths["computational_cost_summary"], index=False)
    scores.to_csv(paths["mahalanobis_full_lfses_scores"], index=False)
    family_energy.to_csv(paths["family_energy_summary"], index=False)
    contribution.to_csv(paths["whitened_contribution_summary"], index=False)
    contribution_family.to_csv(paths["whitened_contribution_by_family"], index=False)

    plot_metric_panels(descriptor_summary, "descriptor_variant", "descriptor_label", args.figures_dir, "descriptor_ablation_metrics", "Mahalanobis Descriptor Ablation")
    plot_metric_panels(baseline_summary, "method", "method_label", args.figures_dir, "baseline_comparison_metrics", "External Baseline Comparison")
    plot_threshold_robustness(descriptor_ablation, args.figures_dir)
    plot_energy_separation(scores, args.figures_dir)
    plot_family_energy(family_energy, args.figures_dir)
    plot_contributions(contribution, args.figures_dir)
    plot_cost(cost, feature_timing, args.figures_dir)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "experiment": EXPERIMENT_NAME,
        "mode": args.mode,
        "policies": args.policies,
        "train_ratio": args.train_ratio,
        "split_seed": args.split_seed,
        "main_threshold_quantile": args.main_threshold_quantile,
        "threshold_quantiles": args.threshold_quantiles,
        "descriptor_variants": DESCRIPTOR_VARIANTS,
        "baseline_methods": BASELINE_METHODS,
        "validation_split_ids": feature_timing[["policy", "validation_split_id"]].to_dict(orient="records"),
        "outputs": {key: portable_path(path) for key, path in paths.items()},
        "figures": portable_path(args.figures_dir),
    }
    manifest_path = args.output_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    paths["manifest"] = manifest_path
    write_readme(args, paths)
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run paper-facing Mahalanobis LFSES analysis.")
    parser.add_argument("--mode", choices=("sanity", "family_coverage", "full_72"), default="full_72")
    parser.add_argument("--policies", nargs="+", default=schedule.DEFAULT_POLICIES if hasattr(schedule, "DEFAULT_POLICIES") else [
        "network_only_endpoint",
        "semantic_enhanced_device_phase",
        "semantic_enhanced_device_topic",
    ])
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--split-seed", type=int, default=20260529)
    parser.add_argument("--main-threshold-quantile", type=float, default=0.99)
    parser.add_argument("--threshold-quantiles", type=parse_float_list, default=DEFAULT_THRESHOLD_QUANTILES)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    paths = run(args)
    print(f"summary={paths['descriptor_ablation_summary']}")
    print(f"baselines={paths['baseline_comparison_summary']}")
    print(f"cost={paths['computational_cost_summary']}")
    print(f"figures={args.figures_dir}")
    print(f"manifest={paths['manifest']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
