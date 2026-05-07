from __future__ import annotations

import numpy as np


def compute_feature_mode_energy(X_hat: np.ndarray) -> np.ndarray:
    """Compute per-feature energy for each spectral mode."""
    return np.abs(np.asarray(X_hat, dtype=float)) ** 2


def compute_mode_energy(X_hat: np.ndarray) -> np.ndarray:
    """Compute total energy per spectral mode."""
    return np.sum(compute_feature_mode_energy(X_hat), axis=1)


def _select_mode_indices(n_modes: int, requested_k: int, strategy: str) -> np.ndarray:
    if requested_k <= 0:
        raise ValueError("k must be positive")
    if n_modes <= requested_k:
        return np.arange(n_modes, dtype=int)

    strategy = strategy.lower()
    if strategy == "lowest":
        return np.arange(requested_k, dtype=int)
    if strategy != "low_high":
        raise ValueError(f"Unsupported spectral selection strategy: {strategy}")

    low_k = requested_k // 2
    high_k = requested_k - low_k
    low_indices = list(range(low_k))
    high_start = max(low_k, n_modes - high_k)
    high_indices = list(range(high_start, n_modes))

    combined: list[int] = []
    seen: set[int] = set()
    for index in low_indices + high_indices:
        if index not in seen:
            seen.add(index)
            combined.append(index)
    return np.asarray(combined, dtype=int)


def _spectral_entropy(energy: np.ndarray, eps: float) -> float:
    energy = np.asarray(energy, dtype=float)
    total = float(np.sum(energy))
    if total <= eps:
        return 0.0
    probabilities = energy / (total + eps)
    return float(-np.sum(probabilities * np.log(probabilities + eps)))


def _active_support_entropy_stats(energy: np.ndarray, eps: float) -> tuple[float, int, float]:
    energy = np.asarray(energy, dtype=float).reshape(-1)
    if energy.size == 0:
        return 0.0, 0, 0.0
    support_mask = energy > eps
    support_size = int(np.count_nonzero(support_mask))
    support_ratio = float(support_size / max(1, energy.size))
    if support_size <= 1:
        return 0.0, support_size, support_ratio
    entropy = _spectral_entropy(energy[support_mask], eps=eps)
    normalized_entropy = entropy / max(float(np.log(support_size)), eps)
    return float(normalized_entropy), support_size, support_ratio


def build_spectral_descriptor(
    eigenvalues: np.ndarray,
    X_hat: np.ndarray | None,
    k: int,
    eps: float = 1e-8,
    mode_energy: np.ndarray | None = None,
    selection_strategy: str = "low_high",
    band_scope: str = "selected",
    band_cut: float = 1.0,
    band_cut_strategy: str = "eigenvalue",
    feature_names: list[str] | None = None,
) -> dict:
    """Build d_G from core energy stats plus selected spectral modes."""
    requested_k = int(k)
    if requested_k <= 0:
        raise ValueError("k must be positive")

    feature_mode_energy_full = None
    if X_hat is not None:
        feature_mode_energy_full = compute_feature_mode_energy(X_hat)
    if mode_energy is None:
        if X_hat is None:
            raise ValueError("Either X_hat or mode_energy must be provided")
        mode_energy = np.sum(feature_mode_energy_full, axis=1)

    n_modes = min(int(len(eigenvalues)), int(len(mode_energy)))
    if feature_mode_energy_full is not None:
        n_modes = min(n_modes, int(feature_mode_energy_full.shape[0]))
        feature_mode_energy_full = np.asarray(feature_mode_energy_full[:n_modes], dtype=float)
    selected_indices = _select_mode_indices(n_modes=n_modes, requested_k=requested_k, strategy=selection_strategy)
    selected_eigenvalues = np.asarray(eigenvalues[selected_indices], dtype=float)
    selected_mode_energy = np.asarray(mode_energy[selected_indices], dtype=float)
    k_eff = int(len(selected_indices))

    lambda_k = np.zeros(requested_k, dtype=float)
    energy_k = np.zeros(requested_k, dtype=float)
    lambda_k[:k_eff] = selected_eigenvalues
    energy_k[:k_eff] = selected_mode_energy

    band_cut_strategy = str(band_cut_strategy).strip().lower()
    if band_cut_strategy == "eigenvalue":
        eigenvalues_used = np.asarray(eigenvalues[:n_modes], dtype=float)
        low_mask = eigenvalues_used < float(band_cut)
        high_mask = ~low_mask
        low_energy = float(np.sum(np.asarray(mode_energy[:n_modes], dtype=float)[low_mask]))
        high_energy = float(np.sum(np.asarray(mode_energy[:n_modes], dtype=float)[high_mask]))
    elif band_scope.lower() == "full":
        full_split_index = max(1, n_modes // 2)
        low_energy = float(np.sum(np.asarray(mode_energy[:full_split_index], dtype=float)))
        high_energy = float(np.sum(np.asarray(mode_energy[full_split_index:n_modes], dtype=float)))
    else:
        split_index = max(1, k_eff // 2)
        low_energy = float(np.sum(energy_k[:split_index]))
        high_energy = float(np.sum(energy_k[split_index:k_eff]))
    band_ratio = high_energy / (low_energy + eps)
    mode_energy_used = np.asarray(mode_energy[:n_modes], dtype=float)
    entropy = _spectral_entropy(mode_energy_used, eps=eps)
    support_entropy, support_size, support_ratio = _active_support_entropy_stats(mode_energy_used, eps=eps)

    num_features = 0
    if feature_mode_energy_full is not None:
        num_features = int(feature_mode_energy_full.shape[1])
    if feature_names is None:
        feature_names = [f"feature_{index}" for index in range(num_features)]
    else:
        feature_names = list(feature_names)
        if len(feature_names) != num_features and num_features > 0:
            raise ValueError("feature_names length must match the feature dimension of X_hat")

    feature_energy_k = np.zeros((requested_k, num_features), dtype=float)
    feature_low = np.zeros(num_features, dtype=float)
    feature_high = np.zeros(num_features, dtype=float)
    feature_ratio = np.zeros(num_features, dtype=float)

    if feature_mode_energy_full is not None and num_features > 0:
        feature_energy_selected = feature_mode_energy_full[selected_indices]
        feature_energy_k[:k_eff, :] = feature_energy_selected
        if band_cut_strategy == "eigenvalue":
            feature_low = np.sum(feature_mode_energy_full[low_mask, :], axis=0)
            feature_high = np.sum(feature_mode_energy_full[high_mask, :], axis=0)
        elif band_scope.lower() == "full":
            feature_low = np.sum(feature_mode_energy_full[:full_split_index, :], axis=0)
            feature_high = np.sum(feature_mode_energy_full[full_split_index:n_modes, :], axis=0)
        else:
            split_index = max(1, k_eff // 2)
            feature_low = np.sum(feature_energy_k[:split_index, :], axis=0)
            feature_high = np.sum(feature_energy_k[split_index:k_eff, :], axis=0)
        feature_ratio = feature_high / (feature_low + eps)

    descriptor = np.concatenate(
        [
            np.array([band_ratio, entropy, low_energy, high_energy], dtype=float),
            lambda_k,
            energy_k,
        ]
    )

    return {
        "selected_lambda": lambda_k,
        "selected_mode_energy": energy_k,
        "selected_mode_indices": selected_indices,
        "lambda_k": lambda_k,
        "signal_energy_per_band": energy_k,
        "feature_signal_energy_per_mode": feature_energy_k,
        "band_energy_low": low_energy,
        "band_energy_high": high_energy,
        "band_ratio": band_ratio,
        "spectral_entropy": entropy,
        "spectral_entropy_active_support": support_entropy,
        "spectral_support_size": support_size,
        "spectral_support_ratio": support_ratio,
        "band_cut": float(band_cut),
        "band_cut_strategy": band_cut_strategy,
        "feature_band_energy_low": feature_low,
        "feature_band_energy_high": feature_high,
        "feature_band_ratio": feature_ratio,
        "feature_names": feature_names,
        "descriptor": descriptor,
        "effective_k": k_eff,
        "selected_indices": selected_indices,
    }
