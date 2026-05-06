from __future__ import annotations

import numpy as np
import pandas as pd

from graph.graph_builder import canonical_5tuple

LF_NODE_FEATURES = [
    "packet_count",
    "byte_rate",
    "connection_count",
    "protocol_entropy",
    "latency",
    "error_rate",
]

DEFAULT_NODE_FEATURES = LF_NODE_FEATURES

ERROR_STATE_TOKENS = {
    "rej",
    "rst",
    "rsto",
    "rstos0",
    "rstr",
    "s0",
    "sh",
    "shr",
    "oth",
}


def _compute_entropy(counts: np.ndarray, eps: float) -> float:
    if counts.size == 0:
        return 0.0
    probabilities = counts.astype(float)
    probabilities /= probabilities.sum()
    return float(-np.sum(probabilities * np.log(probabilities + eps)))


def _finalize_feature_matrix(
    feature_names: list[str],
    node_to_idx: dict[str, int],
    values_by_node: dict[str, dict[str, float]],
    log_transform: bool,
    log_feature_names: set[str],
    zscore: bool,
    eps: float,
) -> np.ndarray:
    num_nodes = len(node_to_idx)
    features = np.zeros((num_nodes, len(feature_names)), dtype=float)
    for node, idx in node_to_idx.items():
        node_values = values_by_node.get(node, {})
        for feature_index, feature_name in enumerate(feature_names):
            features[idx, feature_index] = float(node_values.get(feature_name, 0.0))

    if log_transform and feature_names:
        log_indices = [index for index, name in enumerate(feature_names) if name in log_feature_names]
        if log_indices:
            features[:, log_indices] = np.log1p(np.clip(features[:, log_indices], a_min=0.0, a_max=None))

    if zscore and num_nodes > 1 and features.shape[1] > 0:
        mean = features.mean(axis=0)
        std = features.std(axis=0)
        features = (features - mean) / (std + eps)

    return features


def _window_duration_seconds(window_df: pd.DataFrame) -> float:
    window_start = window_df.attrs.get("window_start")
    window_end = window_df.attrs.get("window_end")
    if window_start is not None and window_end is not None:
        seconds = (pd.Timestamp(window_end) - pd.Timestamp(window_start)).total_seconds()
        return float(max(seconds, 1e-8))
    if "timestamp" in window_df.columns and not window_df.empty:
        timestamps = pd.to_datetime(window_df["timestamp"], errors="coerce").dropna()
        if not timestamps.empty:
            seconds = (timestamps.max() - timestamps.min()).total_seconds()
            return float(max(seconds, 1.0))
    return 1.0


def _is_error_state(value: object) -> bool:
    normalized = str(value).strip().lower()
    if not normalized:
        return False
    if normalized in ERROR_STATE_TOKENS:
        return True
    return any(token in normalized for token in ("rej", "rst", "fail", "error", "denied", "timeout"))


def _deduplicated_connection_counts(window_df: pd.DataFrame) -> dict[str, int]:
    if window_df.empty:
        return {}
    required = {"src_ip", "dst_ip", "src_port", "dst_port", "protocol"}
    if not required.issubset(window_df.columns):
        return {}

    seen: set[tuple[str, str, int, int, str]] = set()
    node_keys: dict[str, set[tuple[str, str, int, int, str]]] = {}
    working = window_df.copy()
    working["src_port"] = pd.to_numeric(working["src_port"], errors="coerce").fillna(0).round().astype(int)
    working["dst_port"] = pd.to_numeric(working["dst_port"], errors="coerce").fillna(0).round().astype(int)

    for row in working.itertuples(index=False):
        key = canonical_5tuple(
            getattr(row, "src_ip"),
            getattr(row, "dst_ip"),
            getattr(row, "src_port"),
            getattr(row, "dst_port"),
            getattr(row, "protocol"),
        )
        if key in seen:
            continue
        seen.add(key)
        src_node, dst_node = key[0], key[1]
        node_keys.setdefault(src_node, set()).add(key)
        node_keys.setdefault(dst_node, set()).add(key)
    return {node: len(keys) for node, keys in node_keys.items()}


DATASET_PROFILE_ALIASES = {
    "generic": "flow",
    "generic_flow": "flow",
    "ot_iot": "flow",
    "ot_iot_flow": "flow",
}


def _compute_flow_node_feature_values(window_df: pd.DataFrame, eps: float) -> dict[str, dict[str, float]]:
    if window_df.empty:
        return {}

    working = window_df.copy()
    duration_sec = _window_duration_seconds(working)
    for numeric_column in ["packets", "bytes", "duration"]:
        if numeric_column not in working.columns:
            working[numeric_column] = 0.0
        working[numeric_column] = pd.to_numeric(working[numeric_column], errors="coerce").fillna(0.0)
    if "state" not in working.columns:
        working["state"] = ""
    if "protocol" not in working.columns:
        working["protocol"] = ""

    involvement = pd.concat(
        [
            working[["src_ip", "packets", "bytes", "duration", "protocol", "state"]].rename(columns={"src_ip": "node"}),
            working[["dst_ip", "packets", "bytes", "duration", "protocol", "state"]].rename(columns={"dst_ip": "node"}),
        ],
        ignore_index=True,
    )

    involvement_agg = involvement.groupby("node").agg(
        packet_count=("packets", "sum"),
        total_bytes=("bytes", "sum"),
        latency=("duration", "mean"),
        total_events=("node", "size"),
    )
    protocol_counts = involvement.groupby(["node", "protocol"]).size().rename("count").reset_index()
    error_counts = involvement.assign(is_error=involvement["state"].map(_is_error_state)).groupby("node")["is_error"].sum()
    connection_counts = _deduplicated_connection_counts(working)

    entropy_by_node: dict[str, float] = {}
    for node, group in protocol_counts.groupby("node"):
        entropy_by_node[str(node)] = _compute_entropy(group["count"].to_numpy(dtype=float), eps=eps)

    nodes = (
        set(involvement_agg.index.astype(str))
        | set(entropy_by_node)
        | set(connection_counts)
    )

    values_by_node: dict[str, dict[str, float]] = {}
    for node in nodes:
        total_events = float(involvement_agg.loc[node, "total_events"]) if node in involvement_agg.index else 0.0
        total_bytes = float(involvement_agg.loc[node, "total_bytes"]) if node in involvement_agg.index else 0.0
        error_count = float(error_counts.get(node, 0.0))
        values_by_node[str(node)] = {
            "packet_count": float(involvement_agg.loc[node, "packet_count"]) if node in involvement_agg.index else 0.0,
            "byte_rate": total_bytes / max(duration_sec, eps),
            "connection_count": float(connection_counts.get(node, 0)),
            "protocol_entropy": entropy_by_node.get(node, 0.0),
            "latency": float(involvement_agg.loc[node, "latency"]) if node in involvement_agg.index else 0.0,
            "error_rate": error_count / max(total_events, 1.0),
        }
    return values_by_node


def compute_node_features(
    window_df: pd.DataFrame,
    node_to_idx: dict[str, int],
    feature_names: list[str] | None = None,
    dataset_name: str = "flow",
    log_transform: bool = True,
    zscore: bool = True,
    eps: float = 1e-8,
) -> np.ndarray:
    dataset_key = DATASET_PROFILE_ALIASES.get(str(dataset_name).strip().lower(), str(dataset_name).strip().lower())
    if dataset_key != "flow":
        raise ValueError(f"Unsupported dataset for this workspace: {dataset_name}")

    resolved_feature_names = list(feature_names or DEFAULT_NODE_FEATURES)
    values_by_node = _compute_flow_node_feature_values(window_df, eps=eps)
    log_feature_names = {"packet_count", "byte_rate", "connection_count", "latency"}
    return _finalize_feature_matrix(
        resolved_feature_names,
        node_to_idx,
        values_by_node,
        log_transform=log_transform,
        log_feature_names=log_feature_names,
        zscore=zscore,
        eps=eps,
    )
