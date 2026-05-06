from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import chi2


def chi2_threshold(dim: int, fpr: float) -> float:
    """Return the chi-squared threshold for a target false positive rate."""
    if int(dim) <= 0:
        raise ValueError("dim must be positive")
    fpr_value = min(max(float(fpr), 0.0), 1.0)
    return float(chi2.ppf(1.0 - fpr_value, df=int(dim)))


def _safe_log1p(values: np.ndarray) -> np.ndarray:
    return np.log1p(np.clip(np.asarray(values, dtype=float), a_min=0.0, a_max=None))


def normalize_free_energy(
    free_energy: np.ndarray,
    reference_energy: np.ndarray,
    method: str = "zscore",
    eps: float = 1e-8,
    clip_quantile: float | None = None,
) -> tuple[np.ndarray, dict[str, float | None]]:
    free_energy = np.asarray(free_energy, dtype=float)
    reference_energy = np.asarray(reference_energy, dtype=float)
    method = str(method).strip().lower()

    if reference_energy.size == 0:
        raise ValueError("reference_energy must contain at least one element")

    if method == "none":
        normalized = free_energy.copy()
        stats = {
            "center": None,
            "scale": None,
            "clip_upper": None,
        }
    elif method == "zscore":
        center = float(np.mean(reference_energy))
        scale = float(np.std(reference_energy))
        normalized = (free_energy - center) / (scale + eps)
        stats = {
            "center": center,
            "scale": scale,
            "clip_upper": None,
        }
    elif method == "robust":
        center = float(np.median(reference_energy))
        q1 = float(np.quantile(reference_energy, 0.25))
        q3 = float(np.quantile(reference_energy, 0.75))
        scale = float(q3 - q1)
        normalized = (free_energy - center) / (scale + eps)
        stats = {
            "center": center,
            "scale": scale,
            "clip_upper": None,
        }
    else:
        raise ValueError(f"Unsupported free-energy normalization method: {method}")

    if clip_quantile is not None:
        clip_quantile = float(clip_quantile)
        clip_quantile = min(max(clip_quantile, 0.0), 1.0)
        if method == "none":
            reference_normalized = reference_energy
        elif method == "zscore":
            reference_normalized = (reference_energy - np.mean(reference_energy)) / (np.std(reference_energy) + eps)
        else:
            ref_center = np.median(reference_energy)
            ref_scale = np.quantile(reference_energy, 0.75) - np.quantile(reference_energy, 0.25)
            reference_normalized = (reference_energy - ref_center) / (ref_scale + eps)
        clip_upper = float(np.quantile(reference_normalized, clip_quantile))
        normalized = np.minimum(normalized, clip_upper)
        stats["clip_upper"] = clip_upper

    return normalized, stats


def adjust_free_energy_for_size(
    free_energy: np.ndarray,
    num_nodes: np.ndarray,
    num_edges: np.ndarray,
    train_mask: np.ndarray,
    method: str = "none",
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    free_energy = np.asarray(free_energy, dtype=float)
    num_nodes = np.asarray(num_nodes, dtype=float)
    num_edges = np.asarray(num_edges, dtype=float)
    train_mask = np.asarray(train_mask, dtype=bool)
    method = str(method).strip().lower()

    baseline = np.zeros_like(free_energy, dtype=float)

    if method == "none":
        return free_energy.copy(), baseline, {"method": method}

    if not np.any(train_mask):
        raise ValueError("train_mask must include at least one normal training sample")

    if method == "linear_residual":
        design = np.column_stack(
            [
                np.ones_like(num_nodes, dtype=float),
                np.log1p(np.clip(num_nodes, a_min=0.0, a_max=None)),
                np.log1p(np.clip(num_edges, a_min=0.0, a_max=None)),
            ]
        )
        beta, *_ = np.linalg.lstsq(design[train_mask], free_energy[train_mask], rcond=None)
        baseline = design @ beta
        adjusted = free_energy - baseline
        return adjusted, baseline, {"method": method, "beta": beta.tolist()}

    if method == "divide_log_size":
        scale = np.log1p(np.clip(num_nodes, a_min=0.0, a_max=None)) + np.log1p(np.clip(num_edges, a_min=0.0, a_max=None))
        adjusted = free_energy / (scale + eps)
        return adjusted, scale, {"method": method}

    raise ValueError(f"Unsupported free-energy size adjustment method: {method}")


def compose_score(
    free_energy_component: np.ndarray,
    band_ratio: np.ndarray,
    band_energy_high: np.ndarray,
    band_energy_low: np.ndarray,
    score_cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    mode = str(score_cfg.get("composition", "free_energy_plus_band_ratio")).strip().lower()
    alpha_ratio = float(score_cfg.get("alpha_band_ratio", 0.0))
    alpha_high = float(score_cfg.get("alpha_high_band_energy", 0.0))
    alpha_low = float(score_cfg.get("alpha_low_band_energy", 0.0))

    free_energy_component = np.asarray(free_energy_component, dtype=float)
    spectral_component = np.zeros_like(free_energy_component, dtype=float)

    if mode == "free_energy_only":
        spectral_component = np.zeros_like(free_energy_component, dtype=float)
    elif mode == "free_energy_plus_band_ratio":
        spectral_component = alpha_ratio * _safe_log1p(band_ratio)
    elif mode == "free_energy_minus_band_ratio":
        spectral_component = -alpha_ratio * _safe_log1p(band_ratio)
    elif mode == "free_energy_plus_high_band":
        spectral_component = alpha_high * _safe_log1p(band_energy_high)
    elif mode == "free_energy_plus_low_band":
        spectral_component = alpha_low * _safe_log1p(band_energy_low)
    elif mode == "free_energy_plus_high_minus_ratio":
        spectral_component = alpha_high * _safe_log1p(band_energy_high) - alpha_ratio * _safe_log1p(band_ratio)
    elif mode == "band_ratio_only":
        spectral_component = _safe_log1p(band_ratio)
        return spectral_component, spectral_component
    else:
        raise ValueError(f"Unsupported score composition: {mode}")

    return free_energy_component + spectral_component, spectral_component
