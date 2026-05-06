from __future__ import annotations

import numpy as np
import pandas as pd


SUPPORTED_WEIGHT_TYPES = {"canonical_flow_count"}


def canonical_5tuple(
    src_ip: object,
    dst_ip: object,
    src_port: object,
    dst_port: object,
    protocol: object,
) -> tuple[str, str, int, int, str]:
    """Normalize a bidirectional flow into a direction-invariant 5-tuple."""
    src_endpoint = (str(src_ip).strip(), int(src_port))
    dst_endpoint = (str(dst_ip).strip(), int(dst_port))
    proto = str(protocol).strip().lower()
    if src_endpoint <= dst_endpoint:
        return src_endpoint[0], dst_endpoint[0], src_endpoint[1], dst_endpoint[1], proto
    return dst_endpoint[0], src_endpoint[0], dst_endpoint[1], src_endpoint[1], proto


def canonical_flow_table(window_df: pd.DataFrame) -> pd.DataFrame:
    """Return one canonical row per raw flow row."""
    if window_df.empty:
        return pd.DataFrame(columns=["src_ip", "dst_ip", "src_port", "dst_port", "protocol"])

    required_columns = {"src_ip", "dst_ip", "src_port", "dst_port", "protocol"}
    missing_columns = required_columns - set(window_df.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise KeyError(f"window_df is missing required flow columns: {missing}")

    working = window_df.copy()
    working["src_ip"] = working["src_ip"].astype(str).str.strip()
    working["dst_ip"] = working["dst_ip"].astype(str).str.strip()
    working["src_port"] = pd.to_numeric(working["src_port"], errors="coerce").fillna(0).round().astype(int)
    working["dst_port"] = pd.to_numeric(working["dst_port"], errors="coerce").fillna(0).round().astype(int)
    working["protocol"] = working["protocol"].astype(str).str.strip().str.lower()

    canonical_records: list[dict[str, object]] = []
    for row in working.itertuples(index=False):
        src, dst, src_port, dst_port, proto = canonical_5tuple(
            getattr(row, "src_ip"),
            getattr(row, "dst_ip"),
            getattr(row, "src_port"),
            getattr(row, "dst_port"),
            getattr(row, "protocol"),
        )
        canonical_records.append(
            {
                "src_ip": src,
                "dst_ip": dst,
                "src_port": src_port,
                "dst_port": dst_port,
                "protocol": proto,
            }
        )
    return pd.DataFrame.from_records(canonical_records)


def deduplicate_canonical_flows(window_df: pd.DataFrame) -> pd.DataFrame:
    """Return unique direction-invariant 5-tuples for a window."""
    canonical_df = canonical_flow_table(window_df)
    if canonical_df.empty:
        return canonical_df
    return canonical_df.drop_duplicates(["src_ip", "dst_ip", "src_port", "dst_port", "protocol"])


def count_deduplicated_connections(window_df: pd.DataFrame) -> int:
    """Count unique canonical 5-tuples in a window."""
    return int(len(deduplicate_canonical_flows(window_df)))


def build_adjacency(
    window_df: pd.DataFrame,
    node_to_idx: dict[str, int],
    symmetrize: bool = True,
    weight_type: str = "canonical_flow_count",
) -> np.ndarray:
    """Build a weighted adjacency matrix from deduplicated canonical flows."""
    weight_key = str(weight_type).strip().lower()
    if weight_key not in SUPPORTED_WEIGHT_TYPES:
        raise ValueError(f"Unsupported weight_type: {weight_type}")

    num_nodes = len(node_to_idx)
    adjacency = np.zeros((num_nodes, num_nodes), dtype=float)
    if window_df.empty:
        return adjacency

    deduplicated = deduplicate_canonical_flows(window_df)
    if deduplicated.empty:
        return adjacency
    aggregated = deduplicated.groupby(["src_ip", "dst_ip"], as_index=False).agg(
        flow_count=("protocol", "size"),
    )

    for row in aggregated.itertuples(index=False):
        src = str(row.src_ip)
        dst = str(row.dst_ip)
        if src not in node_to_idx or dst not in node_to_idx:
            continue
        src_idx = node_to_idx[src]
        dst_idx = node_to_idx[dst]
        weight = np.log1p(float(row.flow_count))
        adjacency[src_idx, dst_idx] = weight

    if symmetrize:
        adjacency = np.maximum(adjacency, adjacency.T)
    return adjacency
