from __future__ import annotations

import numpy as np


def _entropy(energy: np.ndarray, eps: float) -> float:
    total = float(np.sum(energy))
    if total <= eps:
        return 0.0
    probabilities = np.asarray(energy, dtype=float) / (total + eps)
    return float(-np.sum(probabilities * np.log(probabilities + eps)))


def _active_support_entropy_stats(energy: np.ndarray, eps: float) -> tuple[float, int]:
    energy = np.asarray(energy, dtype=float).reshape(-1)
    support_mask = energy > eps
    support_size = int(np.count_nonzero(support_mask))
    if support_size <= 1:
        return 0.0, support_size
    entropy = _entropy(energy[support_mask], eps=eps)
    return float(entropy / max(float(np.log(support_size)), eps)), support_size


def build_temporal_descriptor(
    temporal_energy: np.ndarray,
    tau: int = 8,
    eps: float = 1e-8,
) -> dict[str, np.ndarray | float]:
    """Build d_T = [R_T, H_T, E_low, E_high, F_1:4] with ordered frequency bins."""
    if tau <= 1 or tau % 2 != 0:
        raise ValueError("tau must be an even integer greater than 1")

    expected_bins = tau // 2
    energy = np.asarray(temporal_energy, dtype=float).reshape(-1)
    if energy.size < expected_bins:
        padded = np.zeros(expected_bins, dtype=float)
        padded[: energy.size] = energy
        energy = padded
    else:
        energy = energy[:expected_bins]

    split_index = max(1, tau // 4)
    low_energy = float(np.sum(energy[:split_index]))
    high_energy = float(np.sum(energy[split_index:expected_bins]))
    band_ratio = high_energy / (low_energy + eps)
    entropy = _entropy(energy, eps=eps)
    support_entropy, support_size = _active_support_entropy_stats(energy, eps=eps)
    top_k = np.sort(energy)[::-1]
    if top_k.size < expected_bins:
        top_k = np.pad(top_k, (0, expected_bins - top_k.size))
    top_k = top_k[:expected_bins]
    ordered_frequency_energy = energy.copy()
    descriptor = np.concatenate(
        [
            np.array([band_ratio, entropy, low_energy, high_energy], dtype=float),
            ordered_frequency_energy.astype(float),
        ]
    )
    return {
        "temporal_energy": energy,
        "band_ratio": float(band_ratio),
        "temporal_entropy": float(entropy),
        "temporal_entropy_active_support": float(support_entropy),
        "temporal_support_size": int(support_size),
        "band_energy_low": low_energy,
        "band_energy_high": high_energy,
        "ordered_frequency_energy": ordered_frequency_energy,
        "top_frequency_energy": top_k,
        "descriptor": descriptor,
    }
