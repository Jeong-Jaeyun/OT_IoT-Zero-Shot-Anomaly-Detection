from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd


def _candidate_window_starts(
    event_times: pd.Series,
    window_delta: pd.Timedelta,
    stride_delta: pd.Timedelta,
) -> list[pd.Timestamp]:
    ordered_times = pd.to_datetime(event_times).sort_values().reset_index(drop=True)
    if ordered_times.empty:
        return []

    start_time = pd.Timestamp(ordered_times.iloc[0])
    stride_ns = stride_delta.value
    window_ns = window_delta.value
    coverage = max(1, int(np.ceil(window_ns / stride_ns)))

    candidate_indices: set[int] = set()
    for timestamp in ordered_times:
        delta_ns = max(0, int((pd.Timestamp(timestamp) - start_time).value))
        bucket = delta_ns // stride_ns
        min_bucket = max(0, bucket - coverage + 1)
        for candidate in range(min_bucket, bucket + 1):
            candidate_indices.add(candidate)

    return [start_time + index * stride_delta for index in sorted(candidate_indices)]


def generate_windows(
    df: pd.DataFrame,
    time_col: str,
    window_size_sec: int,
    stride_sec: int,
    group_columns: list[str] | None = None,
) -> List[pd.DataFrame]:
    """Split events into sliding windows over time, optionally within capture groups."""
    if df.empty:
        return []

    if group_columns:
        group_columns = [column for column in group_columns if column in df.columns]
    if not group_columns:
        grouped_items = [(None, df)]
    else:
        grouped_items = list(df.groupby(group_columns, dropna=False, sort=False))

    windows: List[pd.DataFrame] = []
    window_delta = pd.Timedelta(seconds=window_size_sec)
    stride_delta = pd.Timedelta(seconds=stride_sec)

    for group_key, group_df in grouped_items:
        indexed = group_df.sort_values(time_col).set_index(time_col, drop=False)
        for cursor in _candidate_window_starts(indexed[time_col], window_delta=window_delta, stride_delta=stride_delta):
            window_end = cursor + window_delta
            window_df = indexed.loc[cursor : window_end - pd.Timedelta(microseconds=1)].reset_index(drop=True)
            if window_df.empty:
                continue
            window_df.attrs["window_start"] = cursor
            window_df.attrs["window_end"] = window_end
            if group_columns:
                if isinstance(group_key, tuple):
                    for column, value in zip(group_columns, group_key):
                        window_df.attrs[column] = value
                else:
                    window_df.attrs[group_columns[0]] = group_key
            windows.append(window_df)

    return windows
