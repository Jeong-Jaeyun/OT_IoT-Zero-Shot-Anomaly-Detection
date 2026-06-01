#!/usr/bin/env python3
"""Evaluate strict X-IIoTID anomaly heads on prepared tabular features."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PREPARED_ROOT = ROOT / "data" / "processed" / "xiiotid_strict"
DEFAULT_OUTPUT_ROOT = ROOT / "results" / "xiiotid_strict_baselines"
DEFAULT_METHODS = ["mahalanobis", "isolation_forest", "one_class_svm", "lof"]


class MahalanobisHead:
    def __init__(self, epsilon: float = 1e-8) -> None:
        self.epsilon = float(epsilon)
        self.mean_: np.ndarray | None = None
        self.precision_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> None:
        estimator = LedoitWolf().fit(x)
        covariance = estimator.covariance_ + self.epsilon * np.eye(x.shape[1])
        eigvals, eigvecs = np.linalg.eigh(covariance)
        eigvals = np.clip(eigvals, self.epsilon, None)
        self.mean_ = estimator.location_
        self.precision_ = eigvecs @ np.diag(1.0 / eigvals) @ eigvecs.T

    def score(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.precision_ is None:
            raise RuntimeError("MahalanobisHead is not fitted.")
        centered = x - self.mean_
        return np.einsum("bi,ij,bj->b", centered, self.precision_, centered)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-root", type=Path, default=DEFAULT_PREPARED_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    parser.add_argument("--threshold-quantile", type=float, default=0.99)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-baseline-fit-rows",
        type=int,
        default=50000,
        help="Cap for kernel/neighborhood/tree baselines; Mahalanobis always uses all fit-normal rows.",
    )
    parser.add_argument("--isolation-forest-estimators", type=int, default=300)
    parser.add_argument("--ocsvm-nu", type=float, default=0.01)
    parser.add_argument("--ocsvm-kernel", default="rbf")
    parser.add_argument("--ocsvm-gamma", default="scale")
    parser.add_argument("--lof-neighbors", type=int, default=35)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--write-scores", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def portable_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def resolve_manifest_path(path_text: str) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return ROOT / path


def load_frame(path: Path) -> pd.DataFrame:
    suffixes = "".join(path.suffixes)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if suffixes.endswith(".csv.gz") or path.suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported table format: {path}")


def validate_args(args: argparse.Namespace) -> list[str]:
    if not args.prepared_root.exists():
        raise FileNotFoundError(args.prepared_root)
    if not 0.0 < args.threshold_quantile < 1.0:
        raise ValueError("--threshold-quantile must be in (0, 1).")
    methods = [method.strip() for method in args.methods.split(",") if method.strip()]
    allowed = set(DEFAULT_METHODS)
    unknown = [method for method in methods if method not in allowed]
    if unknown:
        raise ValueError(f"Unknown methods {unknown}; allowed={sorted(allowed)}")
    manifest = args.output_root / "manifest.json"
    if manifest.exists() and not args.overwrite:
        raise FileExistsError(f"{manifest} exists. Use --overwrite to replace outputs.")
    return methods


def fit_sample(x: np.ndarray, max_rows: int, seed: int) -> tuple[np.ndarray, int]:
    if max_rows <= 0 or len(x) <= max_rows:
        return x, int(len(x))
    rng = np.random.default_rng(seed)
    index = rng.choice(len(x), size=max_rows, replace=False)
    return x[index], int(max_rows)


def metrics_at_threshold(y_true: np.ndarray, score: np.ndarray, threshold: float) -> dict[str, Any]:
    pred = (score >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, pred, average="binary", zero_division=0)
    tn, fp, fn, tp = [int(value) for value in confusion_matrix(y_true, pred, labels=[0, 1]).ravel()]
    fpr = float(fp / max(1, fp + tn))
    return {
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr": fpr,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def score_distribution_summary(method: str, calibration_normal: np.ndarray, test_normal: np.ndarray, test_attack: np.ndarray, threshold: float) -> dict[str, Any]:
    def q(values: np.ndarray, quantile: float) -> float:
        return float(np.quantile(values, quantile)) if len(values) else float("nan")

    attack_median = q(test_attack, 0.50)
    return {
        "method": method,
        "calibration_normal_score_q50": q(calibration_normal, 0.50),
        "calibration_normal_score_q95": q(calibration_normal, 0.95),
        "calibration_normal_score_q99": q(calibration_normal, 0.99),
        "test_normal_score_q50": q(test_normal, 0.50),
        "test_normal_score_q95": q(test_normal, 0.95),
        "test_normal_score_q99": q(test_normal, 0.99),
        "test_attack_score_q50": attack_median,
        "test_attack_score_q95": q(test_attack, 0.95),
        "test_attack_score_q99": q(test_attack, 0.99),
        "active_threshold": float(threshold),
        "threshold_minus_attack_median": float(threshold - attack_median),
        "attack_median_margin": float(attack_median - threshold),
    }


def family_metrics(metadata: pd.DataFrame, score: np.ndarray, threshold: float, column: str, method: str) -> list[dict[str, Any]]:
    attack = metadata["label"].eq(1).to_numpy()
    rows: list[dict[str, Any]] = []
    for family, group in metadata.loc[attack].groupby(column, dropna=False):
        index = group.index.to_numpy()
        group_score = score[index]
        detected = group_score >= threshold
        rows.append(
            {
                "method": method,
                "label_column": column,
                "family": family,
                "count": int(len(group)),
                "recall": float(detected.mean()) if len(group) else float("nan"),
                "score_q50": float(np.quantile(group_score, 0.50)),
                "score_q95": float(np.quantile(group_score, 0.95)),
                "score_q99": float(np.quantile(group_score, 0.99)),
                "median_margin": float(np.quantile(group_score, 0.50) - threshold),
            }
        )
    return sorted(rows, key=lambda row: (row["recall"], -row["count"], str(row["family"])))


def fit_and_score(
    method: str,
    x_fit: np.ndarray,
    x_calibration: np.ndarray,
    x_test: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    start = time.perf_counter()
    report: dict[str, Any] = {"method": method}

    if method == "mahalanobis":
        model = MahalanobisHead()
        model.fit(x_fit)
        fit_rows = len(x_fit)
        fit_time = time.perf_counter() - start
        score_start = time.perf_counter()
        calibration_score = model.score(x_calibration)
        test_score = model.score(x_test)
    elif method == "isolation_forest":
        fit_x, fit_rows = fit_sample(x_fit, args.max_baseline_fit_rows, args.seed)
        model = IsolationForest(
            n_estimators=args.isolation_forest_estimators,
            random_state=args.seed,
            n_jobs=args.n_jobs,
            contamination="auto",
        )
        model.fit(fit_x)
        fit_time = time.perf_counter() - start
        score_start = time.perf_counter()
        calibration_score = -model.decision_function(x_calibration)
        test_score = -model.decision_function(x_test)
    elif method == "one_class_svm":
        fit_x, fit_rows = fit_sample(x_fit, args.max_baseline_fit_rows, args.seed)
        model = OneClassSVM(nu=args.ocsvm_nu, kernel=args.ocsvm_kernel, gamma=args.ocsvm_gamma)
        model.fit(fit_x)
        fit_time = time.perf_counter() - start
        score_start = time.perf_counter()
        calibration_score = -model.decision_function(x_calibration)
        test_score = -model.decision_function(x_test)
    elif method == "lof":
        fit_x, fit_rows = fit_sample(x_fit, args.max_baseline_fit_rows, args.seed)
        model = LocalOutlierFactor(n_neighbors=args.lof_neighbors, novelty=True, n_jobs=args.n_jobs)
        model.fit(fit_x)
        fit_time = time.perf_counter() - start
        score_start = time.perf_counter()
        calibration_score = -model.decision_function(x_calibration)
        test_score = -model.decision_function(x_test)
    else:  # pragma: no cover - guarded by validate_args.
        raise ValueError(method)

    score_time = time.perf_counter() - score_start
    report.update(
        {
            "fit_rows": int(fit_rows),
            "fit_seconds": float(fit_time),
            "score_seconds": float(score_time),
            "score_rows": int(len(x_calibration) + len(x_test)),
            "score_seconds_per_row": float(score_time / max(1, len(x_calibration) + len(x_test))),
        }
    )
    return calibration_score, test_score, report


def main() -> None:
    args = parse_args()
    methods = validate_args(args)
    args.output_root.mkdir(parents=True, exist_ok=True)

    manifest_path = args.prepared_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    feature_path = resolve_manifest_path(manifest["outputs"]["feature_matrix"])
    metadata_path = resolve_manifest_path(manifest["outputs"]["metadata"])
    feature_matrix = load_frame(feature_path)
    metadata_all = load_frame(metadata_path)

    data = metadata_all.merge(feature_matrix, on="row_id", how="inner", validate="one_to_one")
    feature_columns = [column for column in feature_matrix.columns if column != "row_id"]
    fit_mask = data["split"].eq("fit") & data["label"].eq(0)
    calibration_mask = data["split"].eq("calibration") & data["label"].eq(0)
    test_mask = data["split"].eq("test")
    if not fit_mask.any() or not calibration_mask.any() or not test_mask.any():
        raise ValueError("Prepared data must contain fit normal, calibration normal, and test rows.")

    scaler = StandardScaler().fit(data.loc[fit_mask, feature_columns].to_numpy(dtype=float))
    x_fit = scaler.transform(data.loc[fit_mask, feature_columns].to_numpy(dtype=float))
    x_calibration = scaler.transform(data.loc[calibration_mask, feature_columns].to_numpy(dtype=float))
    x_test = scaler.transform(data.loc[test_mask, feature_columns].to_numpy(dtype=float))
    test_metadata = data.loc[test_mask, ["row_id", "split", "label", "class1", "class2", "class3"]].reset_index(drop=True)
    y_test = test_metadata["label"].to_numpy(dtype=int)

    metrics_rows: list[dict[str, Any]] = []
    distribution_rows: list[dict[str, Any]] = []
    threshold_rows: list[dict[str, Any]] = []
    family_class1_rows: list[dict[str, Any]] = []
    family_class2_rows: list[dict[str, Any]] = []
    report_rows: list[dict[str, Any]] = []
    score_output = test_metadata.copy() if args.write_scores else None

    for method in methods:
        calibration_score, test_score, report = fit_and_score(method, x_fit, x_calibration, x_test, args)
        threshold = float(np.quantile(calibration_score, args.threshold_quantile))
        row = metrics_at_threshold(y_test, test_score, threshold)
        row.update(
            {
                "method": method,
                "threshold_source": "calibration_normal",
                "threshold_quantile": float(args.threshold_quantile),
                "train_fit_normal_rows": int(len(x_fit)),
                "calibration_normal_rows": int(len(x_calibration)),
                "test_rows": int(len(x_test)),
                "test_normal_rows": int((y_test == 0).sum()),
                "test_attack_rows": int((y_test == 1).sum()),
            }
        )
        if len(np.unique(y_test)) == 2:
            row["auroc"] = float(roc_auc_score(y_test, test_score))
            row["auprc"] = float(average_precision_score(y_test, test_score))
        else:
            row["auroc"] = float("nan")
            row["auprc"] = float("nan")

        report["threshold"] = threshold
        report_rows.append(report)
        metrics_rows.append(row)
        threshold_rows.append(
            {
                "method": method,
                "threshold_source": "calibration_normal",
                "threshold_quantile": float(args.threshold_quantile),
                "threshold": threshold,
            }
        )
        distribution_rows.append(
            score_distribution_summary(
                method,
                calibration_score,
                test_score[y_test == 0],
                test_score[y_test == 1],
                threshold,
            )
        )
        family_class1_rows.extend(family_metrics(test_metadata, test_score, threshold, "class1", method))
        family_class2_rows.extend(family_metrics(test_metadata, test_score, threshold, "class2", method))
        if score_output is not None:
            score_output[f"{method}_score"] = test_score
            score_output[f"{method}_pred"] = (test_score >= threshold).astype(int)

    paths: dict[str, str] = {}
    outputs = {
        "main_metrics": pd.DataFrame(metrics_rows),
        "score_distribution_summary": pd.DataFrame(distribution_rows),
        "thresholds": pd.DataFrame(threshold_rows),
        "class1_metrics": pd.DataFrame(family_class1_rows),
        "class2_metrics": pd.DataFrame(family_class2_rows),
        "fit_score_report": pd.DataFrame(report_rows),
    }
    for name, frame in outputs.items():
        path = args.output_root / f"{name}.csv"
        frame.to_csv(path, index=False)
        paths[name] = portable_path(path)

    if score_output is not None:
        path = args.output_root / "test_scores.csv.gz"
        score_output.to_csv(path, index=False)
        paths["test_scores"] = portable_path(path)

    run_manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "prepared_manifest": portable_path(manifest_path),
        "prepared_feature_matrix": portable_path(feature_path),
        "prepared_metadata": portable_path(metadata_path),
        "output_root": portable_path(args.output_root),
        "methods": methods,
        "threshold_source": "calibration_normal",
        "threshold_quantile": float(args.threshold_quantile),
        "seed": int(args.seed),
        "max_baseline_fit_rows": int(args.max_baseline_fit_rows),
        "feature_count": int(len(feature_columns)),
        "fit_normal_rows": int(len(x_fit)),
        "calibration_normal_rows": int(len(x_calibration)),
        "test_rows": int(len(x_test)),
        "outputs": paths,
    }
    run_manifest_path = args.output_root / "manifest.json"
    run_manifest_path.write_text(json.dumps(run_manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote manifest: {run_manifest_path}")


if __name__ == "__main__":
    main()
