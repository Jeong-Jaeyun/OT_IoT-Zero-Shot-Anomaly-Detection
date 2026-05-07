from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from experiments.config_utils import load_config_files
from fusion.cross_coupling import compute_cross_terms
from fusion.lf_descriptor import build_lf_descriptor
from graph.feature_extractor import compute_node_features
from graph.graph_builder import build_adjacency, count_deduplicated_connections
from graph.node_indexer import build_node_index, count_active_nodes
from models.baseline import DiagonalGaussianEnergyModel, IsolationForestEnergyModel, ShrinkageMahalanobisEnergyModel
from models.mahalanobis import SpectralMahalanobisEnergy
from models.qbm import EnergyModelBase, QuantumBoltzmannModel, RBMFreeEnergyModel
from preprocessing.cleaner import clean_dataframe
from preprocessing.labeling import attach_binary_event_labels, normalize_label
from preprocessing.loader import discover_input_paths, load_csv, sort_by_time, standardize_schema
from preprocessing.windowing import generate_windows
from spectral.chebyshev import build_spectral_transformer
from spectral.descriptor import build_spectral_descriptor
from temporal.fft import compute_node_feature_bins, compute_temporal_energy_spectrum
from temporal.temporal_descriptor import build_temporal_descriptor
from utils.io import ensure_dir, load_json, save_dataframe, save_json, save_numpy, resolve_path
from utils.metrics import compute_classification_metrics, select_threshold
from utils.scoring import adjust_free_energy_for_size, compose_score, normalize_free_energy
from utils.visualization import generate_all_figures


def assign_window_label(window_df: pd.DataFrame) -> int:
    if window_df.empty:
        return 0
    if "event_label_binary" not in window_df.columns:
        raise KeyError("window_df must include event_label_binary for window labeling")
    has_attack = (window_df["event_label_binary"].to_numpy(dtype=int) == 1).any()
    return int(has_attack)


def _label_cfg(config: dict[str, Any]) -> dict[str, Any]:
    return config.get("labels", {}) or {}


def label_definition_manifest(config: dict[str, Any]) -> dict[str, Any]:
    return {"window_label": "primary_label_any_attack"}


def _window_label_columns(metadata: pd.DataFrame) -> list[str]:
    columns = [column for column in metadata.columns if column.startswith("primary_label_")]
    return sorted(columns)


def build_window_label_record(config: dict[str, Any], attack_flow_count: int, attack_ratio: float) -> dict[str, int]:
    return {
        "primary_label_any_attack": int(attack_flow_count > 0),
    }


def resolve_active_label_column(config: dict[str, Any], metadata: pd.DataFrame | None = None) -> str:
    label_cfg = _label_cfg(config)
    requested = str(label_cfg.get("active_window_label", "primary_label_any_attack")).strip()
    aliases = {
        "label": "primary_label_any_attack",
        "primary": "primary_label_any_attack",
        "primary_any_attack": "primary_label_any_attack",
        "primary_label_any_attack": "primary_label_any_attack",
    }
    resolved = aliases.get(requested, requested)
    if metadata is not None and resolved not in metadata.columns:
        available = _window_label_columns(metadata)
        raise KeyError(f"Active window label column not found: {resolved}. Available label columns: {available}")
    return resolved


def apply_active_window_labels(metadata: pd.DataFrame, config: dict[str, Any]) -> tuple[pd.DataFrame, np.ndarray, str]:
    working = metadata.copy()
    if "attack_flow_count" not in working.columns or "attack_ratio" not in working.columns:
        raise KeyError("metadata must include attack_flow_count and attack_ratio to derive window labels")

    # Recompute all configured label columns from stored attack statistics so active label selection
    # stays consistent even when loading an old descriptor bundle.
    attack_flow_count = working["attack_flow_count"].to_numpy(dtype=int)
    working["primary_label_any_attack"] = (attack_flow_count > 0).astype(int)

    active_label_column = resolve_active_label_column(config, working)
    working["active_label_column"] = active_label_column
    working["label"] = working[active_label_column].astype(int)
    return working, working["label"].to_numpy(dtype=int), active_label_column


def _compute_window_total_bytes(window_df: pd.DataFrame) -> float:
    if "bytes" in window_df.columns:
        return float(pd.to_numeric(window_df["bytes"], errors="coerce").fillna(0.0).sum())
    if "fwd_bytes" in window_df.columns and "bwd_bytes" in window_df.columns:
        fwd = pd.to_numeric(window_df["fwd_bytes"], errors="coerce").fillna(0.0)
        bwd = pd.to_numeric(window_df["bwd_bytes"], errors="coerce").fillna(0.0)
        return float((fwd + bwd).sum())
    return 0.0


def _append_exclusion_reason(existing: np.ndarray, mask: np.ndarray, reason: str) -> None:
    for index in np.where(mask)[0]:
        existing_reason = str(existing[index]).strip()
        existing[index] = reason if not existing_reason else f"{existing_reason};{reason}"


def _apply_evaluation_filter(
    metadata: pd.DataFrame,
    score_cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    filter_cfg = score_cfg.get("evaluation_filter", {}) or {}
    enabled = bool(filter_cfg.get("enabled", False))
    included = np.ones(len(metadata), dtype=bool)
    reasons = np.full(len(metadata), "", dtype=object)

    if not enabled or metadata.empty:
        return included, reasons, {"enabled": enabled}

    split_scope = [str(value).strip().lower() for value in filter_cfg.get("splits", ["val", "test"])]
    split_mask = metadata["split"].astype(str).str.lower().isin(split_scope).to_numpy(dtype=bool)

    thresholds = {
        "min_nodes": ("num_nodes", filter_cfg.get("min_nodes")),
        "min_edges": ("num_edges", filter_cfg.get("min_edges")),
        "min_total_flows": ("total_flows", filter_cfg.get("min_total_flows")),
        "min_total_bytes": ("total_bytes", filter_cfg.get("min_total_bytes")),
    }

    applied_rules: dict[str, float] = {}
    for rule_name, (column_name, raw_threshold) in thresholds.items():
        if raw_threshold is None or column_name not in metadata.columns:
            continue
        threshold = float(raw_threshold)
        failing = split_mask & (metadata[column_name].to_numpy(dtype=float) < threshold)
        included[failing] = False
        _append_exclusion_reason(reasons, failing, f"{column_name}<{threshold:g}")
        applied_rules[rule_name] = threshold

    included_counts = {
        str(split): int(count)
        for split, count in metadata.loc[included].groupby("split").size().items()
    }
    excluded_counts = {
        str(split): int(count)
        for split, count in metadata.loc[~included].groupby("split").size().items()
    }
    return included, reasons, {
        "enabled": True,
        "splits": split_scope,
        "rules": applied_rules,
        "included_counts": included_counts,
        "excluded_counts": excluded_counts,
    }


def make_output_paths(config: dict[str, Any]) -> dict[str, Path]:
    output_root = ensure_dir(resolve_path(config["project"].get("output_root", "outputs")))
    processed_dir = ensure_dir(resolve_path(config["data"]["output_dir"]))
    descriptor_dir = ensure_dir(output_root / "descriptors")
    report_dir = ensure_dir(output_root / "reports")
    figure_dir = ensure_dir(output_root / "figures")
    checkpoint_dir = ensure_dir(output_root / "checkpoints")
    log_dir = ensure_dir(output_root / "logs")
    window_dir = ensure_dir(descriptor_dir / "windows")
    return {
        "output_root": output_root,
        "processed_dir": processed_dir,
        "descriptor_dir": descriptor_dir,
        "report_dir": report_dir,
        "figure_dir": figure_dir,
        "checkpoint_dir": checkpoint_dir,
        "log_dir": log_dir,
        "window_dir": window_dir,
    }


def make_artifact_paths(config: dict[str, Any]) -> dict[str, Path]:
    artifact_root = ensure_dir(resolve_path(config["project"].get("artifact_root", "artifacts")))
    precheck_dir = ensure_dir(artifact_root / "ingestion_precheck")
    labels_dir = ensure_dir(artifact_root / "labels")
    windows_dir = ensure_dir(artifact_root / "windows")
    splits_dir = ensure_dir(artifact_root / "splits")
    cases_dir = ensure_dir(artifact_root / "cases")
    return {
        "artifact_root": artifact_root,
        "precheck_dir": precheck_dir,
        "labels_dir": labels_dir,
        "windows_dir": windows_dir,
        "splits_dir": splits_dir,
        "cases_dir": cases_dir,
    }


def _safe_numeric_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(np.zeros(len(df), dtype=float), index=df.index, dtype=float)
    return pd.to_numeric(df[column], errors="coerce").fillna(0.0)


def _compute_window_total_packets(window_df: pd.DataFrame) -> float:
    if "packets" in window_df.columns:
        return float(pd.to_numeric(window_df["packets"], errors="coerce").fillna(0.0).sum())
    return 0.0


def _compute_window_attack_stats(window_df: pd.DataFrame) -> tuple[int, int, float]:
    if "event_label_binary" not in window_df.columns or window_df.empty:
        return 0, 0, 0.0
    labels = window_df["event_label_binary"].to_numpy(dtype=int)
    attack_flow_count = int(np.sum(labels == 1))
    benign_flow_count = int(np.sum(labels == 0))
    attack_ratio = float(attack_flow_count / max(1, len(labels)))
    return benign_flow_count, attack_flow_count, attack_ratio


def _compute_graph_density(num_nodes: int, num_edges: int) -> float:
    if num_nodes <= 1:
        return 0.0
    possible_edges = num_nodes * (num_nodes - 1) / 2.0
    return float(num_edges / max(1.0, possible_edges))


def _count_undirected_edges(adjacency: np.ndarray) -> int:
    return int(np.count_nonzero(np.triu(np.asarray(adjacency), k=1)))


def _compute_file_level_stats(raw_df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    if raw_df.empty:
        return pd.DataFrame()

    time_col = str(config["data"]["time_column"])
    dayfirst = bool(config["data"].get("datetime_dayfirst", False))
    working = raw_df.copy()
    working["_timestamp_parsed"] = pd.to_datetime(
        working[time_col].astype(str).str.strip(),
        errors="coerce",
        dayfirst=dayfirst,
    )
    working["_bytes"] = _safe_numeric_series(working, "bytes")
    working["_packets"] = _safe_numeric_series(working, "packets")
    working["_src_missing"] = working["src_ip"].isna() | working["src_ip"].astype(str).str.strip().eq("")
    working["_dst_missing"] = working["dst_ip"].isna() | working["dst_ip"].astype(str).str.strip().eq("")
    working["_label_missing"] = working["label"].isna() | working["label"].astype(str).str.strip().eq("")

    rows: list[dict[str, Any]] = []
    for (scenario_id, source_file), group in working.groupby(["scenario_id", "source_file"], dropna=False):
        src_values = group["src_ip"].dropna().astype(str).str.strip()
        dst_values = group["dst_ip"].dropna().astype(str).str.strip()
        src_values = src_values[src_values.ne("")]
        dst_values = dst_values[dst_values.ne("")]
        parsed = group["_timestamp_parsed"].dropna()
        min_timestamp = parsed.min() if not parsed.empty else pd.NaT
        max_timestamp = parsed.max() if not parsed.empty else pd.NaT
        duration_seconds = float((max_timestamp - min_timestamp).total_seconds()) if pd.notna(min_timestamp) and pd.notna(max_timestamp) else float("nan")

        rows.append(
            {
                "scenario_id": str(scenario_id),
                "source_file": str(source_file),
                "total_rows": int(len(group)),
                "min_timestamp": pd.Timestamp(min_timestamp).isoformat() if pd.notna(min_timestamp) else "",
                "max_timestamp": pd.Timestamp(max_timestamp).isoformat() if pd.notna(max_timestamp) else "",
                "duration_seconds": duration_seconds,
                "num_unique_src_ip": int(src_values.nunique()),
                "num_unique_dst_ip": int(dst_values.nunique()),
                "num_unique_nodes": int(pd.Index(src_values).union(pd.Index(dst_values)).nunique()),
                "total_bytes": float(group["_bytes"].sum()),
                "total_packets": float(group["_packets"].sum()),
                "num_missing_timestamp": int(group["_timestamp_parsed"].isna().sum()),
                "num_missing_ip": int((group["_src_missing"] | group["_dst_missing"]).sum()),
                "num_missing_label": int(group["_label_missing"].sum()),
            }
        )
    return pd.DataFrame.from_records(rows)


def save_precheck_artifacts(raw_df: pd.DataFrame, config: dict[str, Any]) -> None:
    if raw_df.empty:
        return

    artifact_paths = make_artifact_paths(config)
    file_level_stats = _compute_file_level_stats(raw_df, config)
    if not file_level_stats.empty:
        save_dataframe(artifact_paths["precheck_dir"] / "file_level_stats.csv", file_level_stats)

    raw_label_vocab = (
        pd.DataFrame(
            {
                "raw_label": raw_df["label"].astype(str),
                "normalized_label": raw_df["label"].map(normalize_label),
            }
        )
        .groupby(["raw_label", "normalized_label"], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values(["count", "raw_label"], ascending=[False, True])
    )
    save_dataframe(artifact_paths["labels_dir"] / "raw_label_vocab.csv", raw_label_vocab)


def save_window_stats_artifact(metadata: pd.DataFrame, config: dict[str, Any]) -> None:
    if metadata.empty:
        return
    artifact_paths = make_artifact_paths(config)
    preferred_columns = [
        "scenario_id",
        "source_file",
        "window_id",
        "split",
        "timestamp_start",
        "timestamp_end",
        "label",
        "active_label_column",
        "benign_flow_count",
        "attack_flow_count",
        "attack_ratio",
        "raw_row_count",
        "deduplicated_connection_count",
        "total_flows",
        "total_packets",
        "total_bytes",
        "num_nodes",
        "global_num_nodes",
        "num_edges",
        "avg_degree",
        "density",
        "graph_density",
        "zero_eigenvalue_count",
        "active_node_ratio",
        "spectral_entropy",
        "spectral_entropy_active_support",
        "spectral_support_size",
        "spectral_support_ratio",
        "temporal_band_ratio",
        "temporal_entropy",
        "temporal_entropy_active_support",
        "temporal_support_size",
        "temporal_band_energy_low",
        "temporal_band_energy_high",
        "cross_ratio",
        "cross_entropy",
        "cross_energy",
        "lf_descriptor_dim",
        "lf_components",
        "lf_descriptor_mode",
        "lf_groups",
        "lf_group_dimensions",
        "selected_mode_indices",
        "evaluation_included",
        "evaluation_excluded_reason",
        "free_energy",
        "free_energy_norm",
        "collapse_score",
        "predicted_label",
    ]
    available_columns = [column for column in preferred_columns if column in metadata.columns]
    available_columns.extend([column for column in _window_label_columns(metadata) if column not in available_columns])
    save_dataframe(artifact_paths["windows_dir"] / "window_stats.csv", metadata.loc[:, available_columns])


def save_split_distribution_artifact(scores_df: pd.DataFrame, config: dict[str, Any]) -> None:
    if scores_df.empty:
        return
    artifact_paths = make_artifact_paths(config)
    working = scores_df.copy()
    if "evaluation_included" not in working.columns:
        working["evaluation_included"] = True

    rows: list[dict[str, Any]] = []
    group_columns = [column for column in ["scenario_id", "source_file", "split"] if column in working.columns]
    for group_key, group in working.groupby(group_columns, dropna=False):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        key_map = {column: value for column, value in zip(group_columns, group_key)}
        rows.append(
            {
                "scenario_id": str(key_map.get("scenario_id", "")),
                "source_file": str(key_map.get("source_file", "")),
                "split": str(key_map.get("split", "")),
                "benign_windows": int((group["label"] == 0).sum()),
                "attack_windows": int((group["label"] == 1).sum()),
                "excluded_windows": int((~group["evaluation_included"].astype(bool)).sum()),
                "avg_nodes": float(group["num_nodes"].mean()) if "num_nodes" in group.columns else float("nan"),
                "avg_edges": float(group["num_edges"].mean()) if "num_edges" in group.columns else float("nan"),
                "avg_raw_rows": float(group["raw_row_count"].mean()) if "raw_row_count" in group.columns else float("nan"),
                "avg_deduplicated_connections": float(group["deduplicated_connection_count"].mean()) if "deduplicated_connection_count" in group.columns else float("nan"),
                "avg_total_flows": float(group["total_flows"].mean()) if "total_flows" in group.columns else float("nan"),
                "avg_total_bytes": float(group["total_bytes"].mean()) if "total_bytes" in group.columns else float("nan"),
            }
        )
    save_dataframe(artifact_paths["splits_dir"] / "split_distribution.csv", pd.DataFrame.from_records(rows))


def save_case_artifacts(scores_df: pd.DataFrame, config: dict[str, Any], top_k: int) -> None:
    if scores_df.empty:
        return
    artifact_paths = make_artifact_paths(config)
    preferred_columns = [
        "scenario_id",
        "source_file",
        "split",
        "window_id",
        "timestamp_start",
        "timestamp_end",
        "label",
        "evaluation_included",
        "evaluation_excluded_reason",
        "collapse_score",
        "free_energy",
        "band_ratio",
        "temporal_band_ratio",
        "spectral_entropy",
        "spectral_entropy_active_support",
        "cross_energy",
        "temporal_entropy",
        "temporal_entropy_active_support",
        "num_nodes",
        "global_num_nodes",
        "num_edges",
        "graph_density",
        "zero_eigenvalue_count",
        "active_node_ratio",
        "raw_row_count",
        "deduplicated_connection_count",
        "total_flows",
        "total_packets",
        "total_bytes",
        "attack_ratio",
        "predicted_label",
        "lf_groups",
    ]
    available_columns = [column for column in preferred_columns if column in scores_df.columns]
    available_columns.extend([column for column in _window_label_columns(scores_df) if column not in available_columns])
    evaluation_mask = scores_df["evaluation_included"].to_numpy(dtype=bool) if "evaluation_included" in scores_df.columns else np.ones(len(scores_df), dtype=bool)
    false_positives = scores_df[
        (scores_df["split"] == "test")
        & evaluation_mask
        & (scores_df["label"] == 0)
        & (scores_df["predicted_label"] == 1)
    ].sort_values("collapse_score", ascending=False)
    false_negatives = scores_df[
        (scores_df["split"] == "test")
        & evaluation_mask
        & (scores_df["label"] == 1)
        & (scores_df["predicted_label"] == 0)
    ].sort_values("collapse_score", ascending=True)
    save_dataframe(artifact_paths["cases_dir"] / "top_false_positives.csv", false_positives.loc[:, available_columns].head(max(0, top_k)))
    save_dataframe(artifact_paths["cases_dir"] / "top_false_negatives.csv", false_negatives.loc[:, available_columns].head(max(0, top_k)))


def save_ingestion_reports(df: pd.DataFrame, config: dict[str, Any]) -> None:
    paths = make_output_paths(config)
    group_columns = [column for column in ["scenario_id", "source_file"] if column in df.columns]
    if group_columns:
        scenario_stats = (
            df.groupby(group_columns, dropna=False)
            .agg(
                num_events=("label", "size"),
                benign_events=("event_label_binary", lambda values: int((values == 0).sum())),
                attack_events=("event_label_binary", lambda values: int((values == 1).sum())),
                timestamp_start=("timestamp", "min"),
                timestamp_end=("timestamp", "max"),
            )
            .reset_index()
        )
        save_dataframe(paths["report_dir"] / "scenario_stats.csv", scenario_stats)

    label_columns = group_columns + ["label", "event_label_binary"]
    label_distribution = df.groupby(label_columns, dropna=False).size().reset_index(name="count")
    save_dataframe(paths["report_dir"] / "label_distribution.csv", label_distribution)


def descriptor_manifest(config: dict[str, Any]) -> dict[str, Any]:
    return {
        "data": config["data"],
        "window": config["window"],
        "graph": config["graph"],
        "features": config["features"],
        "labels": label_definition_manifest(config),
        "laplacian": config["laplacian"],
        "spectral": config["spectral"],
        "temporal": config.get("temporal", {}),
        "fusion": config.get("fusion", {}),
        "split": config["split"],
    }


def _compute_time_order_split_labels(n_windows: int, split_cfg: dict[str, Any]) -> np.ndarray:
    if n_windows <= 0:
        return np.asarray([], dtype="<U5")

    train_ratio = float(split_cfg["train_ratio"])
    val_ratio = float(split_cfg["val_ratio"])
    train_end = max(1, int(round(n_windows * train_ratio)))
    val_end = train_end + int(round(n_windows * val_ratio))

    if n_windows >= 3:
        train_end = min(train_end, n_windows - 2)
        val_end = min(max(train_end + 1, val_end), n_windows - 1)
    else:
        train_end = min(train_end, n_windows)
        val_end = min(val_end, n_windows)

    splits = np.full(n_windows, "test", dtype="<U5")
    splits[:train_end] = "train"
    splits[train_end:val_end] = "val"
    return splits


def _sample_indices(indices: np.ndarray, rng: np.random.Generator, shuffle: bool) -> np.ndarray:
    sampled = np.asarray(indices, dtype=int).copy()
    if shuffle and sampled.size > 1:
        rng.shuffle(sampled)
    return sampled


def _assign_holdout_splits(
    metadata: pd.DataFrame,
    holdout_indices: np.ndarray,
    val_share: float,
    shuffle: bool,
    seed: int,
    group_columns: list[str] | None = None,
) -> np.ndarray:
    splits = np.full(len(metadata), "test", dtype="<U5")
    if holdout_indices.size == 0:
        return splits

    rng = np.random.default_rng(seed)
    holdout = metadata.loc[holdout_indices]
    if group_columns is None:
        group_columns = []
    group_columns = [column for column in group_columns if column in holdout.columns]
    if not group_columns:
        group_columns = ["label"]

    val_indices: list[int] = []
    for _, group in holdout.groupby(group_columns, dropna=False):
        group_indices = _sample_indices(group.index.to_numpy(dtype=int), rng, shuffle)
        if group_indices.size == 1:
            n_val = 1 if val_share >= 0.5 else 0
        else:
            n_val = int(round(group_indices.size * val_share))
            n_val = min(max(n_val, 1), group_indices.size - 1)
        val_indices.extend(group_indices[:n_val].tolist())

    splits[np.asarray(val_indices, dtype=int)] = "val"
    return splits


def _sample_train_normal_indices(metadata: pd.DataFrame, split_cfg: dict[str, Any], seed: int) -> np.ndarray:
    if metadata.empty:
        return np.asarray([], dtype=int)

    normal_windows = metadata[metadata["label"] == 0].copy()
    if normal_windows.empty:
        raise ValueError("phase1_mixed split requires at least one normal window")

    train_ratio = float(split_cfg["train_ratio"])
    shuffle = bool(split_cfg.get("shuffle", True))
    source_mode = str(split_cfg.get("train_normal_sources", "earliest_only")).strip().lower()
    rng = np.random.default_rng(seed)

    ordered_sources = []
    if "source_file" in metadata.columns:
        ordered_sources = (
            metadata.groupby("source_file")["timestamp_start"]
            .min()
            .sort_values()
            .index.tolist()
        )

    if source_mode == "earliest_only":
        if not ordered_sources:
            selected = normal_windows.sort_values(["timestamp_start", "window_id"])
        else:
            selected = normal_windows[normal_windows["source_file"] == ordered_sources[0]].sort_values(["timestamp_start", "window_id"])
        if selected.empty:
            raise ValueError("phase1_mixed split requires normal windows from the earliest source file")
        n_train = int(round(len(selected) * train_ratio))
        n_train = min(max(n_train, 1), len(selected))
        return selected.index[:n_train].to_numpy(dtype=int)

    if source_mode != "all_sources":
        raise ValueError(f"Unsupported train_normal_sources mode: {split_cfg.get('train_normal_sources')}")

    train_indices: list[int] = []
    group_fields = ["source_file"] if "source_file" in normal_windows.columns else []
    grouped = normal_windows.groupby(group_fields, dropna=False) if group_fields else [("all", normal_windows)]

    for _, group in grouped:
        group_indices = group.sort_values(["timestamp_start", "window_id"]).index.to_numpy(dtype=int)
        if shuffle and group_indices.size > 1:
            rng.shuffle(group_indices)
        n_train = int(round(group_indices.size * train_ratio))
        n_train = min(max(n_train, 1), group_indices.size)
        train_indices.extend(group_indices[:n_train].tolist())

    return np.asarray(sorted(set(train_indices)), dtype=int)


def _compute_phase1_mixed_split_labels(
    metadata: pd.DataFrame,
    split_cfg: dict[str, Any],
    seed: int,
) -> np.ndarray:
    if metadata.empty:
        return np.asarray([], dtype="<U5")
    if "source_file" not in metadata.columns:
        raise ValueError("phase1_mixed split requires source_file metadata")

    val_ratio = float(split_cfg["val_ratio"])
    test_ratio = float(split_cfg["test_ratio"])
    shuffle = bool(split_cfg.get("shuffle", True))

    train_indices = _sample_train_normal_indices(metadata, split_cfg, seed)
    if train_indices.size == 0:
        raise ValueError("phase1_mixed split produced no normal training windows")

    splits = np.full(len(metadata), "test", dtype="<U5")
    splits[train_indices] = "train"

    holdout_indices = metadata.index.difference(train_indices).to_numpy(dtype=int)
    holdout_share = val_ratio + test_ratio
    val_share = 0.5 if holdout_share <= 0 else val_ratio / holdout_share
    holdout_splits = _assign_holdout_splits(
        metadata,
        holdout_indices,
        val_share,
        shuffle,
        seed,
        group_columns=[column for column in ["label", "source_file"] if column in metadata.columns],
    )

    holdout_mask = splits != "train"
    splits[holdout_mask] = holdout_splits[holdout_mask]
    return splits


def _compute_scenario_temporal_split_labels(metadata: pd.DataFrame, split_cfg: dict[str, Any]) -> np.ndarray:
    if metadata.empty:
        return np.asarray([], dtype="<U5")
    if "source_file" not in metadata.columns:
        raise ValueError("scenario_temporal split requires source_file metadata")

    train_ratio = float(split_cfg["train_ratio"])
    val_ratio = float(split_cfg["val_ratio"])
    test_ratio = float(split_cfg["test_ratio"])
    holdout_share = val_ratio + test_ratio
    val_share = 0.5 if holdout_share <= 0 else val_ratio / holdout_share

    splits = np.full(len(metadata), "test", dtype="<U5")
    ordered = metadata.sort_values(["source_file", "timestamp_start", "window_id"])

    for _, group in ordered.groupby("source_file", sort=False):
        benign_group = group[group["label"] == 0]
        if benign_group.empty:
            continue
        n_train = int(round(len(benign_group) * train_ratio))
        n_train = min(max(n_train, 1), len(benign_group))
        train_indices = benign_group.index[:n_train].to_numpy(dtype=int)
        splits[train_indices] = "train"

        remaining = group.index.difference(train_indices)
        if remaining.size == 0:
            continue
        remaining_group = metadata.loc[remaining].sort_values(["timestamp_start", "window_id"])
        if remaining_group.shape[0] == 1:
            n_val = 1 if val_share >= 0.5 else 0
        else:
            n_val = int(round(len(remaining_group) * val_share))
            n_val = min(max(n_val, 1), len(remaining_group) - 1)
        val_indices = remaining_group.index[:n_val].to_numpy(dtype=int)
        splits[val_indices] = "val"

    return splits


def compute_split_labels(metadata: pd.DataFrame, split_cfg: dict[str, Any], seed: int) -> np.ndarray:
    strategy = str(split_cfg.get("strategy", "time_order")).strip().lower()
    if strategy == "time_order":
        return _compute_time_order_split_labels(len(metadata), split_cfg)
    if strategy == "phase1_mixed":
        return _compute_phase1_mixed_split_labels(metadata, split_cfg, seed)
    if strategy == "scenario_temporal":
        return _compute_scenario_temporal_split_labels(metadata, split_cfg)
    raise ValueError(f"Unsupported split strategy: {split_cfg.get('strategy')}")


def compute_descriptor_scaler(descriptors: np.ndarray, labels: np.ndarray, splits: np.ndarray, eps: float) -> tuple[np.ndarray, np.ndarray]:
    train_mask = (splits == "train") & (labels == 0)
    if not np.any(train_mask):
        raise ValueError("No normal training windows found. Adjust the split or dataset ordering.")
    train_descriptors = descriptors[train_mask]
    mean = np.mean(train_descriptors, axis=0)
    std = np.std(train_descriptors, axis=0)
    std = np.where(std < eps, 1.0, std)
    return mean, std


def instantiate_model(config: dict[str, Any]) -> EnergyModelBase:
    model_cfg = config["model"]
    model_type = model_cfg["type"].lower()
    if model_type == "rbm_free_energy":
        return RBMFreeEnergyModel(
            hidden_dim=model_cfg["hidden_dim"],
            learning_rate=model_cfg["learning_rate"],
            epochs=model_cfg["epochs"],
            batch_size=model_cfg["batch_size"],
            cd_k=model_cfg.get("cd_k", 1),
            weight_decay=model_cfg.get("weight_decay", 1e-4),
            gaussian_noise_std=model_cfg.get("gaussian_noise_std", 0.05),
            epsilon=model_cfg.get("epsilon", 1e-8),
            random_state=config["project"]["seed"],
        )
    if model_type in {"qiskit_qbm", "quantum_boltzmann", "qbm"}:
        return QuantumBoltzmannModel(
            n_qubits=model_cfg.get("n_qubits", 6),
            entanglement_layers=model_cfg.get("entanglement_layers", 2),
            angle_scale=model_cfg.get("angle_scale", np.pi),
            encoding=model_cfg.get("encoding", "pca"),
            include_pair_observables=model_cfg.get("include_pair_observables", True),
            epsilon=model_cfg.get("epsilon", 1e-8),
            random_state=config["project"]["seed"],
        )
    if model_type in {"spectral_mahalanobis", "mahalanobis"}:
        return SpectralMahalanobisEnergy(epsilon=model_cfg.get("epsilon", 1e-8))
    if model_type == "diag_gaussian":
        return DiagonalGaussianEnergyModel(epsilon=model_cfg.get("epsilon", 1e-8))
    if model_type == "shrinkage_mahalanobis":
        return ShrinkageMahalanobisEnergyModel(
            shrinkage=model_cfg.get("shrinkage", 0.15),
            epsilon=model_cfg.get("epsilon", 1e-8),
        )
    if model_type == "isolation_forest":
        return IsolationForestEnergyModel(
            n_estimators=model_cfg.get("n_estimators", 200),
            max_samples=model_cfg.get("max_samples", "auto"),
            contamination=model_cfg.get("contamination", "auto"),
            random_state=config["project"]["seed"],
        )
    raise ValueError(f"Unsupported model type: {model_cfg['type']}")


def descriptor_matrix_for_model(config: dict[str, Any], dataset: dict[str, Any]) -> np.ndarray:
    model_type = str(config["model"]["type"]).strip().lower()
    if model_type in {"spectral_mahalanobis", "mahalanobis"}:
        return dataset["descriptors_raw"]
    return dataset["descriptors_scaled"]


def _save_window_artifact(
    output_dir: Path,
    window_id: int,
    A: np.ndarray,
    X: np.ndarray,
    spectral_result: dict[str, Any],
    descriptor_result: dict[str, Any],
    metadata: dict[str, Any],
) -> None:
    np.savez_compressed(
        output_dir / f"window_{window_id:06d}.npz",
        adjacency=A,
        node_features=X,
        laplacian=spectral_result["laplacian"],
        selected_lambda=descriptor_result.get("selected_lambda"),
        selected_mode_energy=descriptor_result.get("selected_mode_energy"),
        selected_mode_indices=descriptor_result.get("selected_mode_indices"),
        eigenvalues=descriptor_result["lambda_k"],
        mode_energy=descriptor_result["signal_energy_per_band"],
        descriptor=descriptor_result["descriptor"],
        spatial_descriptor=descriptor_result.get("spatial_descriptor"),
        temporal_descriptor=descriptor_result.get("temporal_descriptor"),
        cross_descriptor=descriptor_result.get("cross_descriptor"),
        temporal_energy=descriptor_result.get("temporal_energy"),
        ordered_frequency_energy=descriptor_result.get("ordered_frequency_energy"),
        top_frequency_energy=descriptor_result.get("top_frequency_energy"),
        feature_signal_energy_per_mode=descriptor_result.get("feature_signal_energy_per_mode"),
        feature_band_energy_low=descriptor_result.get("feature_band_energy_low"),
        feature_band_energy_high=descriptor_result.get("feature_band_energy_high"),
        feature_band_ratio=descriptor_result.get("feature_band_ratio"),
        metadata=np.asarray([metadata], dtype=object),
    )


def generate_descriptor_dataset(config: dict[str, Any], logger) -> dict[str, Any]:
    dataset_name = str(config["data"].get("dataset_name", "flow")).strip().lower()
    input_paths = [resolve_path(path) for path in discover_input_paths(config["data"])]
    missing = [str(path) for path in input_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Input paths not found: {', '.join(missing)}")

    paths = make_output_paths(config)
    raw_df = load_csv(input_paths, file_pattern=str(config["data"].get("file_pattern", "*.csv")))
    raw_df = standardize_schema(raw_df, dataset_name=dataset_name)
    save_precheck_artifacts(raw_df, config)

    df = clean_dataframe(
        raw_df,
        dataset_name=dataset_name,
        time_col=config["data"]["time_column"],
        dayfirst=bool(config["data"].get("datetime_dayfirst", False)),
    )
    benign_labels = config["data"].get("benign_labels")
    if benign_labels is None and config["data"].get("benign_label") is not None:
        benign_labels = [config["data"].get("benign_label")]
    df = attach_binary_event_labels(
        df,
        label_col=config["data"]["label_column"],
        benign_labels=benign_labels,
        attack_keywords=config["data"].get("attack_keywords"),
        unknown_policy=str(config["data"].get("unknown_label_policy", "exclude")),
    )
    df = sort_by_time(df, config["data"]["time_column"], group_columns=["scenario_id", "source_file"])
    save_ingestion_reports(df, config)

    windows = generate_windows(
        df,
        time_col=config["data"]["time_column"],
        window_size_sec=config["window"]["size_sec"],
        stride_sec=config["window"]["stride_sec"],
        group_columns=["scenario_id", "source_file"],
    )
    logger.info("generated %s time windows", len(windows))

    node_to_idx = build_node_index(df)
    if len(node_to_idx) < 2:
        raise RuntimeError("Global node index contains fewer than two nodes.")
    logger.info("global node index size=%s", len(node_to_idx))

    transformer = build_spectral_transformer(config)
    if str(config["spectral"].get("mode", "exact")).strip().lower() == "chebyshev":
        logger.warning(
            "spectral.mode=chebyshev is a polynomial energy approximation for scalability studies; "
            "use spectral.mode=exact for main eigenbasis/GFT results."
        )
    eps = float(config["spectral"]["epsilon"])
    temporal_cfg = config.get("temporal", {}) or {}
    fusion_cfg = config.get("fusion", {}) or {}

    records: list[dict[str, Any]] = []
    raw_descriptors: list[np.ndarray] = []
    skip_counts = {
        "min_events": 0,
        "min_nodes": 0,
        "empty_adjacency": 0,
    }

    for window_id, window_df in enumerate(windows):
        window_start = window_df.attrs.get("window_start")
        window_end = window_df.attrs.get("window_end")

        if len(window_df) < int(config["window"]["min_events"]):
            skip_counts["min_events"] += 1
            continue

        active_node_count = count_active_nodes(window_df)
        if active_node_count < 2:
            skip_counts["min_nodes"] += 1
            continue

        adjacency = build_adjacency(
            window_df,
            node_to_idx=node_to_idx,
            symmetrize=(config["graph"]["mode"].lower() == "symmetrized"),
            weight_type=str(config["graph"].get("weight_type", "canonical_flow_count")),
        )
        if not np.any(adjacency):
            skip_counts["empty_adjacency"] += 1
            continue

        node_features = compute_node_features(
            window_df,
            node_to_idx=node_to_idx,
            feature_names=config["features"].get("node_signal"),
            dataset_name=dataset_name,
            log_transform=bool(config["features"].get("log_transform", True)),
            zscore=bool(config["features"].get("zscore", True)),
            eps=eps,
        )

        spectral_result = transformer.fit_transform(adjacency, node_features)
        descriptor_result = build_spectral_descriptor(
            eigenvalues=spectral_result["eigenvalues"],
            X_hat=spectral_result.get("x_hat"),
            mode_energy=spectral_result.get("mode_energy"),
            k=config["spectral"]["k_modes"],
            eps=eps,
            selection_strategy=config["spectral"].get("selection", "low_high"),
            band_scope=config["spectral"].get("band_scope", "selected"),
            band_cut=float(config["spectral"].get("band_cut", 1.0)),
            band_cut_strategy=str(config["spectral"].get("band_cut_strategy", "eigenvalue")),
            feature_names=config["features"].get("node_signal"),
        )
        spatial_descriptor = descriptor_result["descriptor"]

        tau = int(temporal_cfg.get("tau", 8))
        X_bins = compute_node_feature_bins(
            window_df,
            node_to_idx=node_to_idx,
            tau=tau,
            feature_names=config["features"].get("node_signal"),
            dataset_name=dataset_name,
            log_transform=bool(temporal_cfg.get("log_transform", config["features"].get("log_transform", True))),
            zscore=bool(temporal_cfg.get("zscore", False)),
            eps=eps,
            time_col=config["data"]["time_column"],
        )
        temporal_energy_result = compute_temporal_energy_spectrum(
            X_bins,
            fft_window=str(temporal_cfg.get("fft_window", "hann")),
            normalize_window_power=bool(temporal_cfg.get("normalize_window_power", True)),
            eps=eps,
        )
        temporal_descriptor_result = build_temporal_descriptor(
            temporal_energy_result["temporal_energy"],
            tau=tau,
            eps=eps,
        )
        cross_descriptor_result = compute_cross_terms(
            descriptor_result,
            temporal_descriptor_result,
            eps=eps,
        )
        lf_descriptor_result = build_lf_descriptor(
            spatial_descriptor=spatial_descriptor,
            temporal_descriptor=temporal_descriptor_result["descriptor"],
            cross_descriptor=cross_descriptor_result["descriptor"],
            components=fusion_cfg.get("components"),
            descriptor_groups=fusion_cfg.get("descriptor_groups"),
            descriptor_mode=fusion_cfg.get("descriptor_mode"),
        )
        descriptor_result["spatial_descriptor"] = spatial_descriptor
        descriptor_result["temporal_descriptor"] = temporal_descriptor_result["descriptor"]
        descriptor_result["cross_descriptor"] = cross_descriptor_result["descriptor"]
        descriptor_result["temporal_energy"] = temporal_descriptor_result["temporal_energy"]
        descriptor_result["ordered_frequency_energy"] = temporal_descriptor_result["ordered_frequency_energy"]
        descriptor_result["top_frequency_energy"] = temporal_descriptor_result["top_frequency_energy"]
        descriptor_result["descriptor"] = lf_descriptor_result["descriptor"]
        descriptor_result["lf_components"] = lf_descriptor_result["components"]
        descriptor_result["lf_component_dimensions"] = lf_descriptor_result["component_dimensions"]
        descriptor_result["lf_groups"] = lf_descriptor_result["groups"]
        descriptor_result["lf_group_dimensions"] = lf_descriptor_result["group_dimensions"]
        descriptor_result["lf_descriptor_mode"] = lf_descriptor_result["descriptor_mode"]
        descriptor_result["lf_dimension"] = lf_descriptor_result["dimension"]

        benign_flow_count, attack_flow_count, attack_ratio = _compute_window_attack_stats(window_df)
        label_values = build_window_label_record(config, attack_flow_count=attack_flow_count, attack_ratio=attack_ratio)
        source_files = sorted(set(window_df["source_file"].astype(str))) if "source_file" in window_df.columns else []
        num_edges = _count_undirected_edges(adjacency)
        graph_density = _compute_graph_density(active_node_count, num_edges)
        zero_eigenvalue_count = int(np.count_nonzero(np.abs(spectral_result["eigenvalues"]) <= eps))
        active_node_ratio = float(active_node_count / max(1, len(node_to_idx)))
        raw_row_count = int(len(window_df))
        deduplicated_connection_count = count_deduplicated_connections(window_df)
        total_packets = _compute_window_total_packets(window_df)
        record = {
            "window_id": window_id,
            "timestamp_start": pd.Timestamp(window_start).isoformat() if window_start is not None else "",
            "timestamp_end": pd.Timestamp(window_end).isoformat() if window_end is not None else "",
            "band_ratio": descriptor_result["band_ratio"],
            "band_energy_low": descriptor_result["band_energy_low"],
            "band_energy_high": descriptor_result["band_energy_high"],
            "spectral_entropy": descriptor_result["spectral_entropy"],
            "temporal_band_ratio": temporal_descriptor_result["band_ratio"],
            "temporal_entropy": temporal_descriptor_result["temporal_entropy"],
            "temporal_band_energy_low": temporal_descriptor_result["band_energy_low"],
            "temporal_band_energy_high": temporal_descriptor_result["band_energy_high"],
            "cross_ratio": cross_descriptor_result["cross_ratio"],
            "cross_entropy": cross_descriptor_result["cross_entropy"],
            "cross_energy": cross_descriptor_result["cross_energy"],
            "lf_descriptor_dim": descriptor_result["lf_dimension"],
            "lf_components": ",".join(descriptor_result["lf_components"]),
            "lf_descriptor_mode": descriptor_result["lf_descriptor_mode"],
            "effective_k": descriptor_result["effective_k"],
            "num_nodes": active_node_count,
            "global_num_nodes": len(node_to_idx),
            "num_edges": num_edges,
            "avg_degree": float((2.0 * num_edges) / max(1, active_node_count)),
            "density": graph_density,
            "graph_density": graph_density,
            "zero_eigenvalue_count": zero_eigenvalue_count,
            "active_node_ratio": active_node_ratio,
            "raw_row_count": raw_row_count,
            "deduplicated_connection_count": deduplicated_connection_count,
            "total_flows": deduplicated_connection_count,
            "benign_flow_count": benign_flow_count,
            "attack_flow_count": attack_flow_count,
            "attack_ratio": attack_ratio,
            "total_packets": total_packets,
            "total_bytes": _compute_window_total_bytes(window_df),
            "spectral_mode": config["spectral"]["mode"],
            "spectral_selection": config["spectral"].get("selection", "low_high"),
            "spectral_decomposition": str(spectral_result.get("decomposition", "eigh")),
            "selected_mode_indices": ",".join(str(int(index)) for index in descriptor_result["selected_mode_indices"]),
            "spectral_entropy_active_support": descriptor_result["spectral_entropy_active_support"],
            "spectral_support_size": descriptor_result["spectral_support_size"],
            "spectral_support_ratio": descriptor_result["spectral_support_ratio"],
            "temporal_entropy_active_support": temporal_descriptor_result["temporal_entropy_active_support"],
            "temporal_support_size": temporal_descriptor_result["temporal_support_size"],
            "source_file": source_files[0] if len(source_files) == 1 else ";".join(source_files),
            "source_stem": str(window_df["source_stem"].iloc[0]) if "source_stem" in window_df.columns and not window_df.empty else "",
            "scenario_id": str(window_df["scenario_id"].iloc[0]) if "scenario_id" in window_df.columns and not window_df.empty else "",
            "dataset_name": dataset_name,
            "lf_groups": ",".join(descriptor_result["lf_groups"]),
            "lf_group_dimensions": ";".join(
                f"{name}:{dimension}" for name, dimension in descriptor_result["lf_group_dimensions"].items()
            ),
        }
        record.update(label_values)
        for index, value in enumerate(temporal_descriptor_result["ordered_frequency_energy"], start=1):
            record[f"temporal_frequency_energy_{index}"] = float(value)
        for index, value in enumerate(temporal_descriptor_result["top_frequency_energy"], start=1):
            record[f"top_temporal_frequency_energy_{index}"] = float(value)
        for feature_name, low_value, high_value, ratio_value in zip(
            descriptor_result.get("feature_names", []),
            descriptor_result.get("feature_band_energy_low", []),
            descriptor_result.get("feature_band_energy_high", []),
            descriptor_result.get("feature_band_ratio", []),
        ):
            safe_name = str(feature_name)
            record[f"feature_band_energy_low__{safe_name}"] = float(low_value)
            record[f"feature_band_energy_high__{safe_name}"] = float(high_value)
            record[f"feature_band_ratio__{safe_name}"] = float(ratio_value)
        records.append(record)
        raw_descriptors.append(descriptor_result["descriptor"])

        if config["output"].get("save_window_artifacts", True):
            _save_window_artifact(
                paths["window_dir"],
                window_id=window_id,
                A=adjacency,
                X=node_features,
                spectral_result=spectral_result,
                descriptor_result=descriptor_result,
                metadata=record,
            )

    if not records:
        raise RuntimeError("No valid windows were converted into descriptors.")

    logger.info(
        "valid windows=%s | skipped min_events=%s min_nodes=%s empty_adjacency=%s",
        len(records),
        skip_counts["min_events"],
        skip_counts["min_nodes"],
        skip_counts["empty_adjacency"],
    )

    metadata = pd.DataFrame.from_records(records)
    metadata, labels, active_label_column = apply_active_window_labels(metadata, config)
    descriptors_raw = np.vstack(raw_descriptors)
    band_ratio = metadata["band_ratio"].to_numpy(dtype=float)
    splits = compute_split_labels(metadata, config["split"], seed=int(config["project"]["seed"]))
    metadata["split"] = splits
    metadata["active_label_column"] = active_label_column
    split_summary = metadata.groupby(["split", "label"]).size().unstack(fill_value=0)
    logger.info("active label column=%s", active_label_column)
    logger.info("split summary:\n%s", split_summary.to_string())
    save_window_stats_artifact(metadata, config)

    scaler_mean, scaler_std = compute_descriptor_scaler(descriptors_raw, labels, splits, eps=eps)
    descriptors_scaled = (descriptors_raw - scaler_mean) / (scaler_std + eps)

    bundle = {
        "metadata": metadata,
        "descriptors_raw": descriptors_raw,
        "descriptors_scaled": descriptors_scaled,
        "labels": labels,
        "band_ratio": band_ratio,
        "splits": splits,
        "scaler_mean": scaler_mean,
        "scaler_std": scaler_std,
        "active_label_column": active_label_column,
    }

    if config["output"].get("save_descriptors", True):
        save_descriptor_dataset(bundle, config)
    return bundle


def save_descriptor_dataset(bundle: dict[str, Any], config: dict[str, Any]) -> None:
    paths = make_output_paths(config)
    metadata = bundle["metadata"]
    descriptors_raw = bundle["descriptors_raw"]
    descriptors_scaled = bundle["descriptors_scaled"]

    processed_file = paths["processed_dir"] / "descriptor_dataset.npz"
    np.savez_compressed(
        processed_file,
        descriptors_raw=descriptors_raw,
        descriptors_scaled=descriptors_scaled,
        labels=bundle["labels"],
        band_ratio=bundle["band_ratio"],
        splits=bundle["splits"].astype(str),
        scaler_mean=bundle["scaler_mean"],
        scaler_std=bundle["scaler_std"],
        active_label_column=np.asarray([bundle.get("active_label_column", "primary_label_any_attack")], dtype=object),
    )

    save_dataframe(paths["descriptor_dir"] / "descriptor_metadata.csv", metadata)
    save_numpy(paths["descriptor_dir"] / "descriptors_raw.npy", descriptors_raw)
    save_numpy(paths["descriptor_dir"] / "descriptors_scaled.npy", descriptors_scaled)
    save_json(paths["descriptor_dir"] / "descriptor_manifest.json", descriptor_manifest(config))


def load_descriptor_dataset(config: dict[str, Any]) -> dict[str, Any]:
    paths = make_output_paths(config)
    metadata_path = paths["descriptor_dir"] / "descriptor_metadata.csv"
    bundle_path = paths["processed_dir"] / "descriptor_dataset.npz"
    manifest_path = paths["descriptor_dir"] / "descriptor_manifest.json"
    if not metadata_path.exists() or not bundle_path.exists() or not manifest_path.exists():
        raise FileNotFoundError("Saved descriptor dataset not found. Generate descriptors first.")
    saved_manifest = load_json(manifest_path)
    current_manifest = descriptor_manifest(config)
    if saved_manifest != current_manifest:
        raise FileNotFoundError("Saved descriptor dataset does not match the current config. Regenerate descriptors.")

    metadata = pd.read_csv(metadata_path)
    with np.load(bundle_path, allow_pickle=True) as data:
        descriptors_raw = data["descriptors_raw"]
        metadata, labels, active_label_column = apply_active_window_labels(metadata, config)
        splits = compute_split_labels(metadata, config["split"], seed=int(config["project"]["seed"]))
        metadata["split"] = splits
        metadata["active_label_column"] = active_label_column
        eps = float(config["spectral"].get("epsilon", config["model"].get("epsilon", 1e-8)))
        scaler_mean, scaler_std = compute_descriptor_scaler(descriptors_raw, labels, splits, eps=eps)
        descriptors_scaled = (descriptors_raw - scaler_mean) / (scaler_std + eps)
        bundle = {
            "metadata": metadata,
            "descriptors_raw": descriptors_raw,
            "descriptors_scaled": descriptors_scaled,
            "labels": labels.astype(int),
            "band_ratio": metadata["band_ratio"].to_numpy(dtype=float),
            "splits": splits.astype(str),
            "scaler_mean": scaler_mean,
            "scaler_std": scaler_std,
            "active_label_column": active_label_column,
        }
    return bundle


def load_or_generate_descriptor_dataset(config: dict[str, Any], logger, force: bool = False) -> dict[str, Any]:
    if not force:
        try:
            return load_descriptor_dataset(config)
        except FileNotFoundError:
            pass
    return generate_descriptor_dataset(config, logger)


def train_energy_model(config: dict[str, Any], dataset: dict[str, Any], logger) -> EnergyModelBase:
    model = instantiate_model(config)
    train_mask = (dataset["splits"] == "train") & (dataset["labels"] == 0)
    descriptors_for_model = descriptor_matrix_for_model(config, dataset)
    X_train = descriptors_for_model[train_mask]
    logger.info(
        "training %s on %s normal windows using %s",
        config["model"]["type"],
        X_train.shape[0],
        dataset.get("active_label_column", "primary_label_any_attack"),
    )
    model.fit(X_train)

    if config["output"].get("save_model", True):
        checkpoint_path = make_output_paths(config)["checkpoint_dir"] / f"{config['model']['type']}.pkl"
        model.save(str(checkpoint_path))
    return model


def load_trained_model(config: dict[str, Any]) -> EnergyModelBase:
    checkpoint_path = make_output_paths(config)["checkpoint_dir"] / f"{config['model']['type']}.pkl"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    return EnergyModelBase.load(str(checkpoint_path))


def _save_error_reports(report_dir: Path, scores_df: pd.DataFrame, top_k: int) -> None:
    columns = [
        "window_id",
        "timestamp_start",
        "timestamp_end",
        "source_file",
        "label",
        "active_label_column",
        "evaluation_included",
        "evaluation_excluded_reason",
        "collapse_score",
        "free_energy",
        "free_energy_norm",
        "free_energy_size_adjusted",
        "size_baseline_component",
        "spectral_score_component",
        "band_ratio",
        "band_energy_high",
        "band_energy_low",
        "spectral_entropy",
        "spectral_entropy_active_support",
        "temporal_band_ratio",
        "temporal_entropy",
        "temporal_entropy_active_support",
        "cross_energy",
        "num_nodes",
        "global_num_nodes",
        "num_edges",
        "graph_density",
        "zero_eigenvalue_count",
        "active_node_ratio",
        "raw_row_count",
        "deduplicated_connection_count",
        "total_flows",
        "total_bytes",
        "spectral_decomposition",
        "lf_descriptor_mode",
        "lf_groups",
        "selected_mode_indices",
    ]
    available_columns = [column for column in columns if column in scores_df.columns]
    available_columns.extend([column for column in _window_label_columns(scores_df) if column not in available_columns])
    evaluation_mask = np.ones(len(scores_df), dtype=bool)
    if "evaluation_included" in scores_df.columns:
        evaluation_mask = scores_df["evaluation_included"].to_numpy(dtype=bool)
    false_positives = scores_df[
        (scores_df["split"] == "test")
        & evaluation_mask
        & (scores_df["label"] == 0)
        & (scores_df["predicted_label"] == 1)
    ].sort_values("collapse_score", ascending=False)
    false_negatives = scores_df[
        (scores_df["split"] == "test")
        & evaluation_mask
        & (scores_df["label"] == 1)
        & (scores_df["predicted_label"] == 0)
    ].sort_values("collapse_score", ascending=True)
    save_dataframe(report_dir / "top_false_positives.csv", false_positives.loc[:, available_columns].head(max(0, top_k)))
    save_dataframe(report_dir / "top_false_negatives.csv", false_negatives.loc[:, available_columns].head(max(0, top_k)))


def _is_mahalanobis_threshold_strategy(strategy: str) -> bool:
    return strategy in {"chi2", "theoretical", "empirical", "mahalanobis_chi2", "mahalanobis_empirical"}


def _validate_mahalanobis_threshold_contract(score_cfg: dict[str, Any], threshold_strategy: str) -> None:
    if not _is_mahalanobis_threshold_strategy(threshold_strategy):
        return
    composition = str(score_cfg.get("composition", "free_energy_plus_band_ratio")).strip().lower()
    normalization = str(score_cfg.get("free_energy_normalization", "zscore")).strip().lower()
    size_adjustment = str(score_cfg.get("size_adjustment", "none")).strip().lower()
    if composition != "free_energy_only" or normalization != "none" or size_adjustment != "none":
        raise ValueError(
            "Mahalanobis chi2/empirical thresholds require score.composition=free_energy_only, "
            "score.free_energy_normalization=none, and score.size_adjustment=none."
        )


def compute_descriptor_direction_summary(scores_df: pd.DataFrame) -> pd.DataFrame:
    metric_columns = ["spectral_entropy", "temporal_entropy", "cross_energy", "free_energy"]
    evaluation_mask = np.ones(len(scores_df), dtype=bool)
    if "evaluation_included" in scores_df.columns:
        evaluation_mask = scores_df["evaluation_included"].to_numpy(dtype=bool)
    working = scores_df.loc[evaluation_mask].copy()
    rows: list[dict[str, Any]] = []
    for metric in metric_columns:
        if metric not in working.columns:
            continue
        normal_values = working.loc[working["label"].astype(int) == 0, metric].to_numpy(dtype=float)
        attack_values = working.loc[working["label"].astype(int) == 1, metric].to_numpy(dtype=float)
        normal_mean = float(np.mean(normal_values)) if normal_values.size else float("nan")
        attack_mean = float(np.mean(attack_values)) if attack_values.size else float("nan")
        delta = attack_mean - normal_mean if np.isfinite(normal_mean) and np.isfinite(attack_mean) else float("nan")
        if not np.isfinite(delta):
            direction = "unknown"
        elif delta > 0.0:
            direction = "attack_higher"
        elif delta < 0.0:
            direction = "attack_lower"
        else:
            direction = "flat"
        rows.append(
            {
                "metric": metric,
                "normal_mean": normal_mean,
                "attack_mean": attack_mean,
                "attack_minus_normal": delta,
                "direction": direction,
                "expected_direction": "attack_higher",
            }
        )
    return pd.DataFrame.from_records(rows)


DESCRIPTOR_CORRELATION_COLUMNS = [
    "band_ratio",
    "temporal_band_ratio",
    "cross_ratio",
    "spectral_entropy",
    "temporal_entropy",
    "cross_entropy",
    "band_energy_low",
    "band_energy_high",
    "temporal_band_energy_low",
    "temporal_band_energy_high",
    "cross_energy",
    "spectral_entropy_active_support",
    "temporal_entropy_active_support",
]


def compute_descriptor_correlation_matrix(scores_df: pd.DataFrame) -> pd.DataFrame:
    available_columns = [column for column in DESCRIPTOR_CORRELATION_COLUMNS if column in scores_df.columns]
    if len(available_columns) < 2:
        return pd.DataFrame()
    numeric = scores_df.loc[:, available_columns].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.dropna(axis=1, how="all")
    if numeric.shape[1] < 2:
        return pd.DataFrame()
    return numeric.corr(method="pearson").fillna(0.0)


def score_dataset(
    config: dict[str, Any],
    dataset: dict[str, Any],
    model: EnergyModelBase,
    logger,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    metadata = dataset["metadata"].copy()
    descriptors_for_model = descriptor_matrix_for_model(config, dataset)
    score_cfg = config.get("score", {})
    eps = float(config["model"].get("epsilon", 1e-8))

    train_mask = (metadata["split"] == "train") & (metadata["label"] == 0)
    train_mask_array = train_mask.to_numpy(dtype=bool)
    if not np.any(train_mask_array):
        raise ValueError("No normal training windows found for score normalization.")

    free_energy = model.free_energy(descriptors_for_model)
    free_energy_adjusted, size_baseline, size_adjustment_stats = adjust_free_energy_for_size(
        free_energy,
        num_nodes=metadata["num_nodes"].to_numpy(dtype=float),
        num_edges=metadata["num_edges"].to_numpy(dtype=float),
        train_mask=train_mask_array,
        method=score_cfg.get("size_adjustment", "none"),
        eps=eps,
    )
    free_energy_norm, free_energy_stats = normalize_free_energy(
        free_energy_adjusted,
        reference_energy=free_energy_adjusted[train_mask_array],
        method=score_cfg.get("free_energy_normalization", "zscore"),
        eps=eps,
        clip_quantile=score_cfg.get("free_energy_clip_quantile"),
    )
    collapse_score, spectral_component = compose_score(
        free_energy_component=free_energy_norm,
        band_ratio=dataset["band_ratio"],
        band_energy_high=metadata["band_energy_high"].to_numpy(dtype=float),
        band_energy_low=metadata["band_energy_low"].to_numpy(dtype=float),
        score_cfg=score_cfg,
    )

    metadata["free_energy"] = free_energy
    metadata["free_energy_size_adjusted"] = free_energy_adjusted
    metadata["size_baseline_component"] = size_baseline
    metadata["free_energy_norm"] = free_energy_norm
    metadata["spectral_score_component"] = spectral_component
    metadata["collapse_score"] = collapse_score
    evaluation_included, evaluation_reasons, evaluation_filter_stats = _apply_evaluation_filter(metadata, score_cfg)
    metadata["evaluation_included"] = evaluation_included
    metadata["evaluation_excluded_reason"] = evaluation_reasons

    threshold_strategy = str(score_cfg.get("threshold_strategy", "f1")).strip().lower()
    threshold_fpr = float(score_cfg.get("threshold_fpr", score_cfg.get("fpr", 0.01)))
    mahalanobis_thresholds: dict[str, float] | None = None
    if isinstance(model, SpectralMahalanobisEnergy):
        _validate_mahalanobis_threshold_contract(score_cfg, threshold_strategy)
        mahalanobis_thresholds = model.threshold_report(fpr=threshold_fpr)

    if isinstance(model, SpectralMahalanobisEnergy) and threshold_strategy in {
        "chi2",
        "theoretical",
        "empirical",
        "mahalanobis_chi2",
        "mahalanobis_empirical",
    }:
        threshold_method = "chi2" if threshold_strategy in {"chi2", "theoretical", "mahalanobis_chi2"} else "empirical"
        threshold = model.threshold(fpr=threshold_fpr, method=threshold_method)
    else:
        supervised_strategy = threshold_strategy
        if supervised_strategy in {"empirical", "chi2", "theoretical", "mahalanobis_chi2", "mahalanobis_empirical"}:
            supervised_strategy = "quantile"
        val_mask = (metadata["split"] == "val") & metadata["evaluation_included"]
        if np.any(val_mask):
            threshold = select_threshold(
                metadata.loc[val_mask, "label"].to_numpy(dtype=int),
                metadata.loc[val_mask, "collapse_score"].to_numpy(dtype=float),
                strategy=supervised_strategy,
                default_quantile=float(score_cfg.get("threshold_quantile", 0.95)),
                precision_floor=float(score_cfg.get("precision_floor", 0.2)),
                fpr_limit=float(score_cfg.get("fpr_limit", 0.2)),
            )
        else:
            threshold = float(np.quantile(metadata.loc[train_mask, "collapse_score"], float(score_cfg.get("threshold_quantile", 0.95))))
    metadata["decision_threshold"] = threshold
    metadata["predicted_label"] = (metadata["collapse_score"] >= threshold).astype(int)
    descriptor_direction_summary = compute_descriptor_direction_summary(metadata)
    descriptor_correlation_matrix = compute_descriptor_correlation_matrix(metadata)

    metrics = {
        "active_label_column": dataset.get("active_label_column", "primary_label_any_attack"),
        "score_composition": str(score_cfg.get("composition", "free_energy_plus_band_ratio")),
        "free_energy_normalization": str(score_cfg.get("free_energy_normalization", "zscore")),
        "free_energy_clip_quantile": score_cfg.get("free_energy_clip_quantile"),
        "size_adjustment": str(score_cfg.get("size_adjustment", "none")),
        "threshold_strategy": threshold_strategy,
        "threshold_fpr": threshold_fpr,
        "threshold": float(threshold),
        "mahalanobis_thresholds": mahalanobis_thresholds,
        "descriptor_direction_summary": descriptor_direction_summary.to_dict(orient="records"),
        "descriptor_correlation_columns": list(descriptor_correlation_matrix.columns),
        "free_energy_stats": free_energy_stats,
        "size_adjustment_stats": size_adjustment_stats,
        "evaluation_filter": evaluation_filter_stats,
        "train": compute_classification_metrics(
            metadata.loc[(metadata["split"] == "train") & metadata["evaluation_included"], "label"].to_numpy(dtype=int),
            metadata.loc[(metadata["split"] == "train") & metadata["evaluation_included"], "collapse_score"].to_numpy(dtype=float),
            threshold=threshold,
        ),
        "val": compute_classification_metrics(
            metadata.loc[(metadata["split"] == "val") & metadata["evaluation_included"], "label"].to_numpy(dtype=int),
            metadata.loc[(metadata["split"] == "val") & metadata["evaluation_included"], "collapse_score"].to_numpy(dtype=float),
            threshold=threshold,
        ),
        "test": compute_classification_metrics(
            metadata.loc[(metadata["split"] == "test") & metadata["evaluation_included"], "label"].to_numpy(dtype=int),
            metadata.loc[(metadata["split"] == "test") & metadata["evaluation_included"], "collapse_score"].to_numpy(dtype=float),
            threshold=threshold,
        ),
    }
    save_window_stats_artifact(metadata, config)
    save_split_distribution_artifact(metadata, config)

    if config["output"].get("save_scores_csv", True):
        report_dir = make_output_paths(config)["report_dir"]
        save_dataframe(report_dir / "scores.csv", metadata)
        save_dataframe(report_dir / "descriptor_direction_summary.csv", descriptor_direction_summary)
        if not descriptor_correlation_matrix.empty:
            save_dataframe(
                report_dir / "descriptor_correlation_matrix.csv",
                descriptor_correlation_matrix.reset_index(names="metric"),
            )
        save_json(report_dir / "metrics.json", metrics)
        _save_error_reports(report_dir, metadata, top_k=int(score_cfg.get("false_positive_report_topk", 30)))
    save_case_artifacts(metadata, config, top_k=int(score_cfg.get("false_positive_report_topk", 30)))

    if config["output"].get("save_figures", True):
        generate_all_figures(
            scores_df=metadata,
            descriptors_raw=dataset["descriptors_raw"],
            descriptors_scaled=dataset["descriptors_scaled"],
            labels=dataset["labels"],
            k_modes=config["spectral"]["k_modes"],
            output_dir=make_output_paths(config)["figure_dir"],
        )

    logger.info("test AUROC=%s AUPRC=%s", metrics["test"]["auroc"], metrics["test"]["auprc"])
    return metadata, metrics


def load_saved_scores(config: dict[str, Any]) -> pd.DataFrame:
    scores_path = make_output_paths(config)["report_dir"] / "scores.csv"
    if not scores_path.exists():
        raise FileNotFoundError(f"Scores not found: {scores_path}")
    return pd.read_csv(scores_path)


def evaluate_saved_outputs(config: dict[str, Any], logger) -> dict[str, Any]:
    dataset = load_descriptor_dataset(config)
    scores_df = load_saved_scores(config)
    score_cfg = config.get("score", {})
    evaluation_included, evaluation_reasons, evaluation_filter_stats = _apply_evaluation_filter(scores_df, score_cfg)
    scores_df["evaluation_included"] = evaluation_included
    scores_df["evaluation_excluded_reason"] = evaluation_reasons
    threshold = float(scores_df["decision_threshold"].iloc[0])
    descriptor_direction_summary = compute_descriptor_direction_summary(scores_df)
    descriptor_correlation_matrix = compute_descriptor_correlation_matrix(scores_df)
    metrics = {
        "active_label_column": str(scores_df.get("active_label_column", pd.Series(["primary_label_any_attack"])).iloc[0]),
        "score_composition": str(score_cfg.get("composition", "free_energy_plus_band_ratio")),
        "free_energy_normalization": str(score_cfg.get("free_energy_normalization", "zscore")),
        "free_energy_clip_quantile": score_cfg.get("free_energy_clip_quantile"),
        "size_adjustment": str(score_cfg.get("size_adjustment", "none")),
        "threshold_strategy": str(score_cfg.get("threshold_strategy", "f1")),
        "threshold": threshold,
        "descriptor_direction_summary": descriptor_direction_summary.to_dict(orient="records"),
        "descriptor_correlation_columns": list(descriptor_correlation_matrix.columns),
        "evaluation_filter": evaluation_filter_stats,
        "train": compute_classification_metrics(
            scores_df.loc[(scores_df["split"] == "train") & scores_df["evaluation_included"], "label"].to_numpy(dtype=int),
            scores_df.loc[(scores_df["split"] == "train") & scores_df["evaluation_included"], "collapse_score"].to_numpy(dtype=float),
            threshold=threshold,
        ),
        "val": compute_classification_metrics(
            scores_df.loc[(scores_df["split"] == "val") & scores_df["evaluation_included"], "label"].to_numpy(dtype=int),
            scores_df.loc[(scores_df["split"] == "val") & scores_df["evaluation_included"], "collapse_score"].to_numpy(dtype=float),
            threshold=threshold,
        ),
        "test": compute_classification_metrics(
            scores_df.loc[(scores_df["split"] == "test") & scores_df["evaluation_included"], "label"].to_numpy(dtype=int),
            scores_df.loc[(scores_df["split"] == "test") & scores_df["evaluation_included"], "collapse_score"].to_numpy(dtype=float),
            threshold=threshold,
        ),
    }
    report_dir = make_output_paths(config)["report_dir"]
    save_dataframe(report_dir / "scores.csv", scores_df)
    save_dataframe(report_dir / "descriptor_direction_summary.csv", descriptor_direction_summary)
    if not descriptor_correlation_matrix.empty:
        save_dataframe(
            report_dir / "descriptor_correlation_matrix.csv",
            descriptor_correlation_matrix.reset_index(names="metric"),
        )
    save_json(report_dir / "metrics.json", metrics)
    _save_error_reports(report_dir, scores_df, top_k=int(score_cfg.get("false_positive_report_topk", 30)))
    save_window_stats_artifact(scores_df, config)
    save_split_distribution_artifact(scores_df, config)
    save_case_artifacts(scores_df, config, top_k=int(score_cfg.get("false_positive_report_topk", 30)))
    if config["output"].get("save_figures", True):
        generate_all_figures(
            scores_df=scores_df,
            descriptors_raw=dataset["descriptors_raw"],
            descriptors_scaled=dataset["descriptors_scaled"],
            labels=dataset["labels"],
            k_modes=config["spectral"]["k_modes"],
            output_dir=make_output_paths(config)["figure_dir"],
        )
    logger.info("recomputed evaluation metrics")
    return metrics


def run_full_pipeline(config: dict[str, Any], logger, force_descriptors: bool = False) -> dict[str, Any]:
    dataset = load_or_generate_descriptor_dataset(config, logger, force=force_descriptors)
    model = train_energy_model(config, dataset, logger)
    scores_df, metrics = score_dataset(config, dataset, model, logger)
    return {
        "dataset": dataset,
        "model": model,
        "scores": scores_df,
        "metrics": metrics,
    }


def load_config(config_paths: list[str]) -> dict[str, Any]:
    return load_config_files(config_paths)
