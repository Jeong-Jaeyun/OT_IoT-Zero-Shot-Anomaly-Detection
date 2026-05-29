#!/usr/bin/env python3
"""
Build LFSES-ready temporal window node features and adjacency edges.

Input:
  data/processed/lfses_flows/all_flows.parquet or all_flows.csv

Outputs:
  window_nodes.csv/parquet
  window_edges.csv/parquet
  window_manifest.json
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "data" / "processed" / "lfses_flows" / "all_flows.parquet"
DEFAULT_OUTPUT_ROOT = ROOT / "data" / "processed" / "lfses_windows"

NODE_COLUMNS = [
    "window_id",
    "source_stem",
    "local_window_id",
    "window_start",
    "window_end",
    "scenario",
    "label",
    "split",
    "collection_id",
    "run_id",
    "profile",
    "variant",
    "seed",
    "scenario_family",
    "node_id",
    "publish_count",
    "packet_count",
    "payload_energy",
    "payload_size_mean",
    "topic_diversity",
    "command_ratio",
    "phase_entropy",
    "phase_transition_rate",
]

EDGE_COLUMNS = [
    "window_id",
    "source_stem",
    "local_window_id",
    "window_start",
    "window_end",
    "scenario",
    "label",
    "split",
    "collection_id",
    "run_id",
    "profile",
    "variant",
    "seed",
    "scenario_family",
    "src_node",
    "dst_node",
    "weight",
    "weight_log",
    "payload_energy",
    "topic_diversity",
]


def load_flows(path: Path):
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("pandas is required: python -m pip install pandas pyarrow") from exc
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def phase_entropy(values: list[str]) -> float:
    clean = [value for value in values if value]
    if not clean:
        return 0.0
    total = len(clean)
    entropy = 0.0
    for count in Counter(clean).values():
        p = count / total
        entropy -= p * math.log2(p)
    return round(entropy, 6)


def transition_rate(values: list[str]) -> float:
    clean = [value for value in values if value]
    if len(clean) < 2:
        return 0.0
    transitions = sum(1 for left, right in zip(clean, clean[1:]) if left != right)
    return round(transitions / (len(clean) - 1), 6)


def node_value(row: Any, column: str) -> str:
    value = str(getattr(row, column, "") or "")
    return "" if value.lower() == "nan" else value


def graph_source(row: Any, graph_mode: str) -> str:
    if graph_mode == "endpoint":
        src_ip = node_value(row, "src_ip")
        return f"ip:{src_ip}" if src_ip else "unknown:source"

    device_id = str(getattr(row, "device_id", "") or "")
    if device_id and device_id.lower() != "nan":
        return f"device:{device_id}"
    src_ip = str(getattr(row, "src_ip", "") or "")
    return f"ip:{src_ip}" if src_ip else "unknown:source"


def graph_target(row: Any, graph_mode: str) -> str:
    if graph_mode == "endpoint":
        dst_ip = node_value(row, "dst_ip")
        return f"ip:{dst_ip}" if dst_ip else "unknown:target"

    if graph_mode == "device_phase":
        phase = node_value(row, "mqtt_phase")
        if phase:
            return f"phase:{phase}"

    topic_root = str(getattr(row, "topic_root", "") or "")
    if topic_root and topic_root.lower() != "nan":
        return f"topic_root:{topic_root}"
    dst_ip = str(getattr(row, "dst_ip", "") or "")
    return f"ip:{dst_ip}" if dst_ip else "unknown:target"


def assign_source_file_windows(df, window_seconds: float):
    import pandas as pd

    if "source_file" not in df.columns:
        df["source_file"] = "unknown"
    if "source_stem" not in df.columns:
        df["source_stem"] = df["source_file"].astype(str).map(lambda value: Path(value).stem or "unknown")

    chunks = []
    for source_file, group in df.groupby("source_file", dropna=False):
        group = group.sort_values("timestamp_dt").copy()
        start = group["timestamp_dt"].min()
        elapsed = (group["timestamp_dt"] - start).dt.total_seconds()
        group["local_window_id"] = (elapsed // window_seconds).astype(int)
        group["window_start_dt"] = start + pd.to_timedelta(group["local_window_id"] * window_seconds, unit="s")
        group["window_end_dt"] = group["window_start_dt"] + pd.to_timedelta(window_seconds, unit="s")
        group["window_id"] = group["source_stem"].astype(str) + ":" + group["local_window_id"].astype(str)
        chunks.append(group)
    return pd.concat(chunks, ignore_index=True) if chunks else df


def build_windows(
    frame,
    window_seconds: float,
    graph_mode: str = "endpoint",
    feature_set: str = "network_only",
    group_by_source_file: bool = True,
):
    import pandas as pd

    df = frame.copy()
    for column in ("collection_id", "run_id", "profile", "variant", "seed", "scenario_family"):
        if column not in df.columns:
            df[column] = ""
        df[column] = df[column].fillna("").astype(str)
    df["timestamp_dt"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp_dt"]).sort_values("timestamp_dt").reset_index(drop=True)
    if df.empty:
        return pd.DataFrame(columns=NODE_COLUMNS), pd.DataFrame(columns=EDGE_COLUMNS)

    if group_by_source_file:
        df = assign_source_file_windows(df, window_seconds=window_seconds)
    else:
        start = df["timestamp_dt"].min()
        elapsed = (df["timestamp_dt"] - start).dt.total_seconds()
        df["local_window_id"] = (elapsed // window_seconds).astype(int)
        df["window_start_dt"] = start + pd.to_timedelta(df["local_window_id"] * window_seconds, unit="s")
        df["window_end_dt"] = df["window_start_dt"] + pd.to_timedelta(window_seconds, unit="s")
        df["source_stem"] = df.get("source_stem", "combined")
        df["window_id"] = "combined:" + df["local_window_id"].astype(str)

    df["src_node"] = [graph_source(row, graph_mode) for row in df.itertuples(index=False)]
    df["dst_node"] = [graph_target(row, graph_mode) for row in df.itertuples(index=False)]
    df["is_publish"] = df["message_type"].fillna("").astype(str).str.startswith("PUBLISH")
    df["is_command"] = df["message_type"].fillna("").astype(str).str.contains("command", regex=False)
    if "payload_size_normalized" not in df.columns:
        df["payload_size_normalized"] = df["payload_size"].fillna(0).clip(upper=512)

    node_rows: list[dict[str, Any]] = []
    meta_cols = ["collection_id", "run_id", "profile", "variant", "seed", "scenario_family"]
    group_cols = ["window_id", "source_stem", "local_window_id", "scenario", "label", "split", *meta_cols, "src_node"]
    for keys, group in df.groupby(group_cols, dropna=False):
        window_id, source_stem, local_window_id, scenario, label, split, collection_id, run_id, profile, variant, seed, scenario_family, node_id = keys
        publish_count = int(group["is_publish"].sum())
        packet_count = int(len(group))
        payload_values = group["payload_size_normalized"].fillna(0).astype(float)
        topics = group["topic"].fillna("").astype(str)
        phases = group["mqtt_phase"].fillna("").astype(str).tolist()
        command_count = int(group["is_command"].sum())
        use_semantic = feature_set == "semantic_enhanced"
        node_rows.append(
            {
                "window_id": str(window_id),
                "source_stem": source_stem,
                "local_window_id": int(local_window_id),
                "window_start": group["window_start_dt"].iloc[0].isoformat(),
                "window_end": group["window_end_dt"].iloc[0].isoformat(),
                "scenario": scenario,
                "label": int(label),
                "split": split,
                "collection_id": collection_id,
                "run_id": run_id,
                "profile": profile,
                "variant": variant,
                "seed": seed,
                "scenario_family": scenario_family,
                "node_id": node_id,
                "publish_count": publish_count,
                "packet_count": packet_count,
                "payload_energy": round(float((payload_values * payload_values).sum()), 6),
                "payload_size_mean": round(float(payload_values.mean()), 6) if packet_count else 0.0,
                "topic_diversity": int(topics[topics != ""].nunique()),
                "command_ratio": round(command_count / publish_count, 6) if use_semantic and publish_count else 0.0,
                "phase_entropy": phase_entropy(phases) if use_semantic else 0.0,
                "phase_transition_rate": transition_rate(phases) if use_semantic else 0.0,
            }
        )

    edge_rows: list[dict[str, Any]] = []
    edge_cols = ["window_id", "source_stem", "local_window_id", "scenario", "label", "split", *meta_cols, "src_node", "dst_node"]
    for keys, group in df.groupby(edge_cols, dropna=False):
        window_id, source_stem, local_window_id, scenario, label, split, collection_id, run_id, profile, variant, seed, scenario_family, src_node, dst_node = keys
        payload_values = group["payload_size_normalized"].fillna(0).astype(float)
        topics = group["topic"].fillna("").astype(str)
        weight = int(len(group))
        edge_rows.append(
            {
                "window_id": str(window_id),
                "source_stem": source_stem,
                "local_window_id": int(local_window_id),
                "window_start": group["window_start_dt"].iloc[0].isoformat(),
                "window_end": group["window_end_dt"].iloc[0].isoformat(),
                "scenario": scenario,
                "label": int(label),
                "split": split,
                "collection_id": collection_id,
                "run_id": run_id,
                "profile": profile,
                "variant": variant,
                "seed": seed,
                "scenario_family": scenario_family,
                "src_node": src_node,
                "dst_node": dst_node,
                "weight": weight,
                "weight_log": round(math.log1p(weight), 6),
                "payload_energy": round(float((payload_values * payload_values).sum()), 6),
                "topic_diversity": int(topics[topics != ""].nunique()),
            }
        )

    return pd.DataFrame(node_rows, columns=NODE_COLUMNS), pd.DataFrame(edge_rows, columns=EDGE_COLUMNS)


def write_table(frame, csv_path: Path, parquet_path: Path, no_parquet: bool) -> bool:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_path, index=False)
    if no_parquet:
        return False
    frame.to_parquet(parquet_path, index=False)
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build LFSES window node features and adjacency edges.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="all_flows parquet or csv")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT, help="window output directory")
    parser.add_argument("--window-seconds", type=float, default=1.0, help="temporal window size")
    parser.add_argument(
        "--graph-mode",
        choices=("endpoint", "device_topic", "device_phase"),
        default="endpoint",
        help="adjacency policy: endpoint, device->topic_root, or device->phase",
    )
    parser.add_argument(
        "--feature-set",
        choices=("network_only", "semantic_enhanced"),
        default="network_only",
        help="network_only is the main no-semantic-leakage setting; semantic_enhanced is for ablation",
    )
    parser.add_argument(
        "--global-windowing",
        action="store_true",
        help="use one global clock across all files; default windows each source_file independently",
    )
    parser.add_argument("--no-parquet", action="store_true", help="write CSV only")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    frame = load_flows(args.input)
    nodes, edges = build_windows(
        frame,
        window_seconds=args.window_seconds,
        graph_mode=args.graph_mode,
        feature_set=args.feature_set,
        group_by_source_file=not args.global_windowing,
    )
    policy_name = f"{args.feature_set}_{args.graph_mode}"
    output_root = args.output_root / policy_name
    node_csv = output_root / "window_nodes.csv"
    node_parquet = output_root / "window_nodes.parquet"
    edge_csv = output_root / "window_edges.csv"
    edge_parquet = output_root / "window_edges.parquet"
    node_parquet_written = write_table(nodes, node_csv, node_parquet, args.no_parquet)
    edge_parquet_written = write_table(edges, edge_csv, edge_parquet, args.no_parquet)
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input": str(args.input),
        "window_seconds": args.window_seconds,
        "graph_policy": {
            "name": "MQTT semantic interaction graph" if args.graph_mode != "endpoint" else "endpoint communication graph",
            "graph_mode": args.graph_mode,
            "feature_set": args.feature_set,
            "group_by_source_file": not args.global_windowing,
            "edge_weight": "packet/message count",
            "edge_weight_log": "log(1 + packet/message count)",
        },
        "node_features": NODE_COLUMNS,
        "edge_features": EDGE_COLUMNS,
        "node_rows": int(len(nodes)),
        "edge_rows": int(len(edges)),
        "csv": {"nodes": str(node_csv), "edges": str(edge_csv)},
        "parquet": {
            "nodes": str(node_parquet) if node_parquet_written else "",
            "edges": str(edge_parquet) if edge_parquet_written else "",
        },
        "notes": {
            "payload_energy": "sum(min(payload_size, 512)^2) per window group",
            "network_only": "command_ratio, phase_entropy, and phase_transition_rate are zeroed in the main V1 feature set",
            "semantic_policy": "device/topic/phase semantics are only used when graph_mode is device_topic or device_phase",
        },
    }
    manifest_path = output_root / "window_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"node_csv={node_csv}")
    print(f"edge_csv={edge_csv}")
    print(f"manifest={manifest_path}")
    print(f"node_rows={len(nodes)} edge_rows={len(edges)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
