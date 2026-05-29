#!/usr/bin/env python3
"""
Run the full LFSES window experiment suite.

This script evaluates multiple window graph policies using the same protocol:
  - train on the first 70% of normal windows only
  - validate on remaining normal windows + all attack windows
  - fit Mahalanobis energy on normal training windows
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENTS_DIR))

import run_lfses_window_smoke as smoke


POLICIES = [
    {
        "name": "network_only_endpoint",
        "nodes": ROOT / "data" / "processed" / "lfses_windows" / "network_only_endpoint" / "window_nodes.csv",
        "edges": ROOT / "data" / "processed" / "lfses_windows" / "network_only_endpoint" / "window_edges.csv",
        "role": "main",
    },
    {
        "name": "semantic_enhanced_device_phase",
        "nodes": ROOT / "data" / "processed" / "lfses_windows" / "semantic_enhanced_device_phase" / "window_nodes.csv",
        "edges": ROOT / "data" / "processed" / "lfses_windows" / "semantic_enhanced_device_phase" / "window_edges.csv",
        "role": "semantic_ablation",
    },
    {
        "name": "semantic_enhanced_device_topic",
        "nodes": ROOT / "data" / "processed" / "lfses_windows" / "semantic_enhanced_device_topic" / "window_nodes.csv",
        "edges": ROOT / "data" / "processed" / "lfses_windows" / "semantic_enhanced_device_topic" / "window_edges.csv",
        "role": "semantic_ablation",
    },
]


def run_one_policy(policy: dict, output_root: Path, train_ratio: float, threshold_quantile: float, seed: int) -> dict:
    nodes, edges = smoke.load_tables(Path(policy["nodes"]), Path(policy["edges"]))
    features = smoke.aggregate_features(nodes, edges)
    features = smoke.assign_experiment_split(features, train_ratio=train_ratio, seed=seed)
    scored, metrics = smoke.fit_and_score(features, threshold_quantile=threshold_quantile)

    policy_dir = output_root / policy["name"]
    policy_dir.mkdir(parents=True, exist_ok=True)
    scores_path = policy_dir / "scores.csv"
    metrics_path = policy_dir / "metrics.json"
    scored.to_csv(scores_path, index=False)
    serializable_policy = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in policy.items()
    }
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "policy": serializable_policy,
        "train_ratio": train_ratio,
        "threshold_quantile": threshold_quantile,
        "seed": seed,
        **metrics,
    }
    metrics_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "policy": policy["name"],
        "role": policy["role"],
        "scores": str(scores_path),
        "metrics": str(metrics_path),
        "train_windows": metrics["train_windows"],
        "validation_windows": metrics["validation_windows"],
        "validation_normal_windows": metrics["validation_normal_windows"],
        "validation_attack_windows": metrics["validation_attack_windows"],
        "threshold": metrics["threshold"],
        "auroc": metrics["auroc"],
        "auprc": metrics["auprc"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "tn": metrics["tn"],
        "fp": metrics["fp"],
        "fn": metrics["fn"],
        "tp": metrics["tp"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full LFSES window experiment suite.")
    parser.add_argument("--output-root", type=Path, default=ROOT / "data" / "processed" / "experiments" / "lfses_full")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--threshold-quantile", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=20260527)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for policy in tqdm(POLICIES, desc="policies", unit="policy", ascii=True):
        missing = [key for key in ("nodes", "edges") if not Path(policy[key]).exists()]
        if missing:
            raise FileNotFoundError(f"Missing inputs for {policy['name']}: {missing}")
        rows.append(
            run_one_policy(
                policy,
                output_root=args.output_root,
                train_ratio=args.train_ratio,
                threshold_quantile=args.threshold_quantile,
                seed=args.seed,
            )
        )

    summary = pd.DataFrame(rows)
    summary_path = args.output_root / "summary.csv"
    manifest_path = args.output_root / "full_experiment_manifest.json"
    summary.to_csv(summary_path, index=False)
    manifest_path.write_text(
        json.dumps(
            {
                "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "protocol": "train on first 70% normal windows; validate on remaining normal + all attack windows",
                "train_ratio": args.train_ratio,
                "threshold_quantile": args.threshold_quantile,
                "seed": args.seed,
                "policies": [
                    {key: str(value) if isinstance(value, Path) else value for key, value in policy.items()}
                    for policy in POLICIES
                ],
                "summary": str(summary_path),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"summary={summary_path}")
    print(f"manifest={manifest_path}")
    print(summary[["policy", "role", "auroc", "auprc", "precision", "recall", "f1", "tn", "fp", "fn", "tp"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
