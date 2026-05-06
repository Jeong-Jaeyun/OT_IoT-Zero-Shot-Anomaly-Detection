from __future__ import annotations

import numpy as np
import pandas as pd

from graph.feature_extractor import compute_node_features


def split_window_to_bins(
    window_df: pd.DataFrame,
    tau: int,
    time_col: str = "timestamp",
) -> list[pd.DataFrame]:
    """Split a window into tau equal-duration sub-bin dataframes."""
    if tau <= 0:
        raise ValueError("tau must be positive")
    if time_col not in window_df.columns:
        raise KeyError(f"window_df must include {time_col}")

    window_start = window_df.attrs.get("window_start")
    window_end = window_df.attrs.get("window_end")
    timestamps = pd.to_datetime(window_df[time_col], errors="coerce")
    if window_start is None:
        window_start = timestamps.min()
    if window_end is None:
        window_end = timestamps.max()
        if pd.notna(window_end):
            window_end = pd.Timestamp(window_end) + pd.Timedelta(microseconds=1)
    if pd.isna(window_start) or pd.isna(window_end):
        return [window_df.iloc[0:0].copy() for _ in range(tau)]

    start = pd.Timestamp(window_start)
    end = pd.Timestamp(window_end)
    if end <= start:
        end = start + pd.Timedelta(seconds=1)

    bin_edges = pd.date_range(start=start, end=end, periods=tau + 1)
    bins: list[pd.DataFrame] = []
    indexed = window_df.assign(_lf_timestamp=timestamps)
    for index in range(tau):
        left = bin_edges[index]
        right = bin_edges[index + 1]
        if index == tau - 1:
            mask = (indexed["_lf_timestamp"] >= left) & (indexed["_lf_timestamp"] <= right)
        else:
            mask = (indexed["_lf_timestamp"] >= left) & (indexed["_lf_timestamp"] < right)
        bin_df = indexed.loc[mask].drop(columns=["_lf_timestamp"]).copy()
        bin_df.attrs["window_start"] = left
        bin_df.attrs["window_end"] = right
        bins.append(bin_df)
    return bins


def compute_node_feature_bins(
    window_df: pd.DataFrame,
    node_to_idx: dict[str, int],
    tau: int,
    feature_names: list[str] | None = None,
    dataset_name: str = "flow",
    log_transform: bool = True,
    zscore: bool = False,
    eps: float = 1e-8,
    time_col: str = "timestamp",
) -> np.ndarray:
    """Return an array with shape (tau, num_nodes, num_features)."""
    bins = split_window_to_bins(window_df, tau=tau, time_col=time_col)
    matrices = [
        compute_node_features(
            bin_df,
            node_to_idx=node_to_idx,
            feature_names=feature_names,
            dataset_name=dataset_name,
            log_transform=log_transform,
            zscore=zscore,
            eps=eps,
        )
        for bin_df in bins
    ]
    if not matrices:
        return np.zeros((0, len(node_to_idx), 0), dtype=float)
    return np.stack(matrices, axis=0)


def _temporal_window_values(
    tau: int,
    window: str,
    normalize_power: bool,
    eps: float,
) -> np.ndarray:
    window_key = str(window).strip().lower()
    if window_key in {"none", "rectangular", "boxcar"}:
        values = np.ones(tau, dtype=float)
    elif window_key in {"hann", "hanning"}:
        values = np.hanning(tau).astype(float)
        if not np.any(values):
            values = np.ones(tau, dtype=float)
    else:
        raise ValueError(f"Unsupported temporal FFT window: {window}")

    if normalize_power:
        power = float(np.mean(values**2))
        if power > eps:
            values = values / np.sqrt(power)
    return values


def compute_node_fft(
    X_bins: np.ndarray,
    fft_window: str = "hann",
    normalize_window_power: bool = True,
    eps: float = 1e-8,
) -> np.ndarray:
    """Apply real FFT over the sub-bin axis and drop the DC component."""
    X_bins = np.asarray(X_bins, dtype=float)
    if X_bins.ndim != 3:
        raise ValueError("X_bins must have shape (tau, num_nodes, num_features)")
    window_values = _temporal_window_values(
        tau=X_bins.shape[0],
        window=fft_window,
        normalize_power=bool(normalize_window_power),
        eps=float(eps),
    )
    windowed_bins = X_bins * window_values[:, None, None]
    fft_coefficients = np.fft.rfft(windowed_bins, axis=0)
    return fft_coefficients[1:]


def max_pool_over_nodes(energy: np.ndarray) -> np.ndarray:
    """Max-pool temporal spectral energy over nodes."""
    energy = np.asarray(energy, dtype=float)
    if energy.ndim != 3:
        raise ValueError("energy must have shape (freq_bins, num_nodes, num_features)")
    if energy.shape[1] == 0:
        return np.zeros((energy.shape[0], energy.shape[2]), dtype=float)
    return np.max(energy, axis=1)


def compute_temporal_energy_spectrum(
    X_bins: np.ndarray,
    fft_window: str = "hann",
    normalize_window_power: bool = True,
    eps: float = 1e-8,
) -> dict[str, np.ndarray]:
    """Compute E_T(omega) from binned node features."""
    fft_coefficients = compute_node_fft(
        X_bins,
        fft_window=fft_window,
        normalize_window_power=normalize_window_power,
        eps=eps,
    )
    node_feature_energy = np.abs(fft_coefficients) ** 2
    feature_energy_max = max_pool_over_nodes(node_feature_energy)
    if feature_energy_max.shape[1] == 0:
        temporal_energy = np.zeros(feature_energy_max.shape[0], dtype=float)
    else:
        temporal_energy = np.mean(feature_energy_max, axis=1)
    return {
        "fft_coefficients": fft_coefficients,
        "node_feature_energy": node_feature_energy,
        "feature_energy_max": feature_energy_max,
        "temporal_energy": temporal_energy,
    }
