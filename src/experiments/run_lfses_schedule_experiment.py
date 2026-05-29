#!/usr/bin/env python3
"""Run scheduled LFSES experiments from docs/schedule.md."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENTS_DIR))

import run_lfses_window_smoke as smoke


POLICY_INPUTS = {
    "network_only_endpoint": {
        "normal_nodes": ROOT / "data" / "processed" / "lfses_windows" / "normal_20260528_29" / "network_only_endpoint" / "window_nodes.csv",
        "normal_edges": ROOT / "data" / "processed" / "lfses_windows" / "normal_20260528_29" / "network_only_endpoint" / "window_edges.csv",
        "attack_nodes": ROOT / "data" / "processed" / "lfses_windows" / "attack_collection_20260528T202958Z" / "network_only_endpoint" / "window_nodes.csv",
        "attack_edges": ROOT / "data" / "processed" / "lfses_windows" / "attack_collection_20260528T202958Z" / "network_only_endpoint" / "window_edges.csv",
    },
    "semantic_enhanced_device_phase": {
        "normal_nodes": ROOT / "data" / "processed" / "lfses_windows" / "normal_20260528_29" / "semantic_enhanced_device_phase" / "window_nodes.csv",
        "normal_edges": ROOT / "data" / "processed" / "lfses_windows" / "normal_20260528_29" / "semantic_enhanced_device_phase" / "window_edges.csv",
        "attack_nodes": ROOT / "data" / "processed" / "lfses_windows" / "attack_collection_20260528T202958Z" / "semantic_enhanced_device_phase" / "window_nodes.csv",
        "attack_edges": ROOT / "data" / "processed" / "lfses_windows" / "attack_collection_20260528T202958Z" / "semantic_enhanced_device_phase" / "window_edges.csv",
    },
    "semantic_enhanced_device_topic": {
        "normal_nodes": ROOT / "data" / "processed" / "lfses_windows" / "normal_20260528_29" / "semantic_enhanced_device_topic" / "window_nodes.csv",
        "normal_edges": ROOT / "data" / "processed" / "lfses_windows" / "normal_20260528_29" / "semantic_enhanced_device_topic" / "window_edges.csv",
        "attack_nodes": ROOT / "data" / "processed" / "lfses_windows" / "attack_collection_20260528T202958Z" / "semantic_enhanced_device_topic" / "window_nodes.csv",
        "attack_edges": ROOT / "data" / "processed" / "lfses_windows" / "attack_collection_20260528T202958Z" / "semantic_enhanced_device_topic" / "window_edges.csv",
    },
}


def read_pair(nodes_path: Path, edges_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not nodes_path.exists() or not edges_path.exists():
        raise FileNotFoundError(f"Missing window inputs: {nodes_path} / {edges_path}")
    return pd.read_csv(nodes_path), pd.read_csv(edges_path)


def filter_attack(nodes: pd.DataFrame, edges: pd.DataFrame, mode: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    working = nodes.copy()
    for column in ("profile", "variant", "seed"):
        if column not in working.columns:
            working[column] = ""
    if mode == "sanity":
        mask = working["variant"].astype(str).eq("medium") & working["seed"].astype(str).eq("1")
    elif mode == "family_coverage":
        mask = working["seed"].astype(str).eq("1")
    elif mode == "full_72":
        mask = working["label"].eq(1)
    else:
        raise ValueError(f"unknown mode: {mode}")
    selected_windows = set(working.loc[mask, "window_id"].astype(str))
    return (
        nodes.loc[nodes["window_id"].astype(str).isin(selected_windows)].copy(),
        edges.loc[edges["window_id"].astype(str).isin(selected_windows)].copy(),
    )


def combine_inputs(policy: str, mode: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    paths = POLICY_INPUTS[policy]
    normal_nodes, normal_edges = read_pair(paths["normal_nodes"], paths["normal_edges"])
    attack_nodes, attack_edges = read_pair(paths["attack_nodes"], paths["attack_edges"])
    attack_nodes, attack_edges = filter_attack(attack_nodes, attack_edges, mode)
    return (
        pd.concat([normal_nodes, attack_nodes], ignore_index=True, sort=False),
        pd.concat([normal_edges, attack_edges], ignore_index=True, sort=False),
    )


def group_summary(scored: pd.DataFrame, group_column: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    validation = scored.loc[scored["experiment_split"].eq("validation")].copy()
    if group_column not in validation.columns:
        return pd.DataFrame(rows)
    for key, group in validation.groupby(group_column, dropna=False):
        attack = group[group["label"].eq(1)]
        rows.append(
            {
                group_column: str(key),
                "windows": int(len(group)),
                "attack_windows": int(len(attack)),
                "alarm_rate": float(group["predicted_label"].mean()) if len(group) else None,
                "attack_recall": float(attack["predicted_label"].mean()) if len(attack) else None,
                "energy_mean": float(group["energy"].mean()) if len(group) else None,
                "energy_median": float(group["energy"].median()) if len(group) else None,
            }
        )
    return pd.DataFrame(rows)


def run_policy(policy: str, mode: str, output_root: Path, train_ratio: float, threshold_quantile: float, seed: int) -> dict[str, Any]:
    nodes, edges = combine_inputs(policy, mode)
    policy_dir = output_root / policy
    policy_dir.mkdir(parents=True, exist_ok=True)
    nodes.to_csv(policy_dir / "combined_window_nodes.csv", index=False)
    edges.to_csv(policy_dir / "combined_window_edges.csv", index=False)

    features = smoke.aggregate_features(nodes, edges)
    features = smoke.assign_experiment_split(features, train_ratio=train_ratio, seed=seed)
    scored, metrics = smoke.fit_and_score(features, threshold_quantile=threshold_quantile)

    features.to_csv(policy_dir / "diagnostic_features.csv", index=False)
    scored.to_csv(policy_dir / "scores.csv", index=False)
    group_summary(scored, "profile").to_csv(policy_dir / "family_summary.csv", index=False)
    group_summary(scored, "variant").to_csv(policy_dir / "variant_summary.csv", index=False)
    group_summary(scored, "seed").to_csv(policy_dir / "seed_summary.csv", index=False)

    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": mode,
        "policy": policy,
        "train_ratio": train_ratio,
        "threshold_quantile": threshold_quantile,
        "seed": seed,
        **metrics,
    }
    (policy_dir / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "mode": mode,
        "policy": policy,
        "train_windows": metrics["train_windows"],
        "validation_windows": metrics["validation_windows"],
        "validation_normal_windows": metrics["validation_normal_windows"],
        "validation_attack_windows": metrics["validation_attack_windows"],
        "auroc": metrics["auroc"],
        "auprc": metrics["auprc"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "tn": metrics["tn"],
        "fp": metrics["fp"],
        "fn": metrics["fn"],
        "tp": metrics["tp"],
        "output": str(policy_dir),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run scheduled LFSES experiments.")
    parser.add_argument("--mode", choices=("sanity", "family_coverage", "full_72"), default="sanity")
    parser.add_argument("--policies", nargs="+", default=["network_only_endpoint"])
    parser.add_argument("--output-root", type=Path, default=ROOT / "data" / "processed" / "experiments" / "lfses_schedule")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--threshold-quantile", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=20260529)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_root = args.output_root / args.mode
    output_root.mkdir(parents=True, exist_ok=True)
    rows = [
        run_policy(policy, args.mode, output_root, args.train_ratio, args.threshold_quantile, args.seed)
        for policy in args.policies
    ]
    summary = pd.DataFrame(rows)
    summary_path = output_root / "summary.csv"
    summary.to_csv(summary_path, index=False)
    (output_root / "manifest.json").write_text(
        json.dumps(
            {
                "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "mode": args.mode,
                "policies": args.policies,
                "summary": str(summary_path),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"summary={summary_path}")
    print(summary[["policy", "train_windows", "validation_windows", "validation_normal_windows", "validation_attack_windows", "auroc", "auprc", "f1", "tn", "fp", "fn", "tp"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
