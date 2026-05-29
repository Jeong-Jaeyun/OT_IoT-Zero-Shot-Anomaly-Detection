from __future__ import annotations

from typing import Mapping

import numpy as np


def ratio_normalize(low_energy: float, high_energy: float, eps: float = 1e-8) -> float:
    """Return high-frequency dominance in [0, 1]."""
    low = max(float(low_energy), 0.0)
    high = max(float(high_energy), 0.0)
    return float(high / (low + high + eps))


def compute_cross_terms(
    spatial_descriptor: Mapping[str, object],
    temporal_descriptor: Mapping[str, object],
    eps: float = 1e-8,
) -> dict[str, float | np.ndarray]:
    """Compute d_C = [R_G * R_T, H_G * H_T, E_G_tilde * E_T_tilde]."""
    r_g = float(spatial_descriptor["band_ratio"])
    h_g = float(spatial_descriptor["spectral_entropy"])
    e_g_low = float(spatial_descriptor["band_energy_low"])
    e_g_high = float(spatial_descriptor["band_energy_high"])

    r_t = float(temporal_descriptor["band_ratio"])
    h_t = float(temporal_descriptor["temporal_entropy"])
    e_t_low = float(temporal_descriptor["band_energy_low"])
    e_t_high = float(temporal_descriptor["band_energy_high"])

    e_g_norm = ratio_normalize(e_g_low, e_g_high, eps=eps)
    e_t_norm = ratio_normalize(e_t_low, e_t_high, eps=eps)
    cross_ratio = r_g * r_t
    cross_entropy = h_g * h_t
    cross_energy = e_g_norm * e_t_norm
    descriptor = np.array([cross_ratio, cross_entropy, cross_energy], dtype=float)
    return {
        "cross_ratio": float(cross_ratio),
        "cross_entropy": float(cross_entropy),
        "cross_energy": float(cross_energy),
        "spatial_high_dominance": float(e_g_norm),
        "temporal_high_dominance": float(e_t_norm),
        "descriptor": descriptor,
    }
