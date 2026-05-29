from __future__ import annotations

import pandas as pd


def build_node_index(df: pd.DataFrame) -> dict[str, int]:
    """Create a deterministic global node-to-index mapping."""
    if "src_ip" not in df.columns or "dst_ip" not in df.columns:
        raise KeyError("df must include src_ip and dst_ip columns")

    src_nodes = df["src_ip"].dropna().astype(str).str.strip()
    dst_nodes = df["dst_ip"].dropna().astype(str).str.strip()
    nodes = sorted(set(src_nodes[src_nodes.ne("")]) | set(dst_nodes[dst_nodes.ne("")]))
    return {node_id: index for index, node_id in enumerate(nodes)}


def count_active_nodes(window_df: pd.DataFrame) -> int:
    """Count nodes that appear in a single window."""
    if window_df.empty:
        return 0
    src_nodes = window_df["src_ip"].dropna().astype(str).str.strip()
    dst_nodes = window_df["dst_ip"].dropna().astype(str).str.strip()
    return len(set(src_nodes[src_nodes.ne("")]) | set(dst_nodes[dst_nodes.ne("")]))
