from __future__ import annotations

from typing import Any

import numpy as np


def _binary_curve(y_true: np.ndarray, y_score: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(-y_score, kind="mergesort")
    y_true = y_true[order]
    y_score = y_score[order]

    distinct = np.where(np.diff(y_score))[0]
    threshold_indices = np.r_[distinct, y_true.size - 1]

    tps = np.cumsum(y_true)[threshold_indices]
    fps = 1 + threshold_indices - tps
    thresholds = y_score[threshold_indices]
    return fps.astype(float), tps.astype(float), thresholds.astype(float)


def roc_curve_data(y_true: np.ndarray, y_score: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    fps, tps, thresholds = _binary_curve(y_true, y_score)
    positives = max(1, int(np.sum(y_true == 1)))
    negatives = max(1, int(np.sum(y_true == 0)))
    fpr = np.r_[0.0, fps / negatives, 1.0]
    tpr = np.r_[0.0, tps / positives, 1.0]
    thresholds = np.r_[np.inf, thresholds, -np.inf]
    return fpr, tpr, thresholds


def precision_recall_curve_data(y_true: np.ndarray, y_score: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    fps, tps, thresholds = _binary_curve(y_true, y_score)
    positives = max(1, int(np.sum(y_true == 1)))
    precision = tps / np.clip(tps + fps, 1.0, None)
    recall = tps / positives
    precision = np.r_[1.0, precision]
    recall = np.r_[0.0, recall]
    thresholds = np.r_[np.inf, thresholds]
    return precision, recall, thresholds


def roc_auc_score_manual(y_true: np.ndarray, y_score: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve_data(y_true, y_score)
    return float(np.trapz(tpr, fpr))


def average_precision_score_manual(y_true: np.ndarray, y_score: np.ndarray) -> float:
    precision, recall, _ = precision_recall_curve_data(y_true, y_score)
    return float(np.sum((recall[1:] - recall[:-1]) * precision[1:]))


def binary_precision_recall_f1(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    tp = float(np.sum((y_true == 1) & (y_pred == 1)))
    fp = float(np.sum((y_true == 0) & (y_pred == 1)))
    fn = float(np.sum((y_true == 1) & (y_pred == 0)))
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return precision, recall, f1


def select_threshold_by_f1(y_true: np.ndarray, y_score: np.ndarray, default_quantile: float = 0.95) -> float:
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    if y_true.size == 0:
        return 0.0
    if len(np.unique(y_true)) < 2:
        return float(np.quantile(y_score, default_quantile))

    precision, recall, thresholds = precision_recall_curve_data(y_true, y_score)
    if thresholds.size == 0:
        return float(np.quantile(y_score, default_quantile))

    precision = precision[1:]
    recall = recall[1:]
    thresholds = thresholds[1:]
    f1 = 2.0 * precision * recall / np.clip(precision + recall, 1e-8, None)
    best_index = int(np.argmax(f1))
    return float(thresholds[best_index])


def select_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    strategy: str = "f1",
    default_quantile: float = 0.95,
    precision_floor: float = 0.2,
    fpr_limit: float = 0.2,
) -> float:
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    strategy = str(strategy).strip().lower()

    if y_true.size == 0:
        return 0.0
    if len(np.unique(y_true)) < 2:
        return float(np.quantile(y_score, default_quantile))

    if strategy == "f1":
        return select_threshold_by_f1(y_true, y_score, default_quantile=default_quantile)
    if strategy == "quantile":
        return float(np.quantile(y_score, default_quantile))
    if strategy == "precision_floor":
        precision, recall, thresholds = precision_recall_curve_data(y_true, y_score)
        precision = precision[1:]
        recall = recall[1:]
        thresholds = thresholds[1:]
        valid = np.where(precision >= float(precision_floor))[0]
        if valid.size == 0:
            return select_threshold_by_f1(y_true, y_score, default_quantile=default_quantile)
        f1 = 2.0 * precision * recall / np.clip(precision + recall, 1e-8, None)
        best_valid = valid[int(np.argmax(f1[valid]))]
        return float(thresholds[best_valid])
    if strategy == "fpr_limit":
        fpr, tpr, thresholds = roc_curve_data(y_true, y_score)
        valid = np.where((fpr <= float(fpr_limit)) & np.isfinite(thresholds))[0]
        if valid.size == 0:
            return select_threshold_by_f1(y_true, y_score, default_quantile=default_quantile)
        best_valid = valid[int(np.argmax(tpr[valid]))]
        return float(thresholds[best_valid])

    raise ValueError(f"Unsupported threshold selection strategy: {strategy}")


def compute_fpr_at_tpr(y_true: np.ndarray, y_score: np.ndarray, target_tpr: float = 0.95) -> float:
    y_true = np.asarray(y_true, dtype=int)
    if y_true.size == 0 or len(np.unique(y_true)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve_data(y_true, y_score)
    valid = np.where(tpr >= target_tpr)[0]
    if valid.size == 0:
        return float("nan")
    return float(fpr[valid[0]])


def compute_detection_delay(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    attack_indices = np.where(y_true == 1)[0]
    if attack_indices.size == 0:
        return float("nan")
    first_attack = int(attack_indices[0])
    detected = np.where(y_pred[first_attack:] == 1)[0]
    if detected.size == 0:
        return float("inf")
    return float(detected[0])


def compute_classification_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    if y_true.size == 0:
        return {
            "threshold": float(threshold),
            "f1": float("nan"),
            "precision": float("nan"),
            "recall": float("nan"),
            "detection_delay_windows": float("nan"),
            "auroc": float("nan"),
            "auprc": float("nan"),
            "fpr_at_tpr95": float("nan"),
        }
    y_pred = (y_score >= threshold).astype(int)
    precision, recall, f1 = binary_precision_recall_f1(y_true, y_pred)

    metrics: dict[str, Any] = {
        "threshold": float(threshold),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "detection_delay_windows": compute_detection_delay(y_true, y_pred),
    }

    if y_true.size == 0 or len(np.unique(y_true)) < 2:
        metrics["auroc"] = float("nan")
        metrics["auprc"] = float("nan")
        metrics["fpr_at_tpr95"] = float("nan")
        return metrics

    metrics["auroc"] = roc_auc_score_manual(y_true, y_score)
    metrics["auprc"] = average_precision_score_manual(y_true, y_score)
    metrics["fpr_at_tpr95"] = compute_fpr_at_tpr(y_true, y_score, target_tpr=0.95)
    return metrics
