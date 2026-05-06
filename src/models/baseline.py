from __future__ import annotations

import importlib

import numpy as np

from models.qbm import EnergyModelBase


class DiagonalGaussianEnergyModel(EnergyModelBase):
    def __init__(self, epsilon: float = 1e-8) -> None:
        self.epsilon = float(epsilon)
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.energy_mean_: float | None = None
        self.energy_std_: float | None = None

    def fit(self, X_normal: np.ndarray) -> None:
        self.mean_ = np.mean(X_normal, axis=0)
        self.std_ = np.std(X_normal, axis=0)
        energy = self.free_energy(X_normal)
        self.energy_mean_ = float(np.mean(energy))
        self.energy_std_ = float(np.std(energy))

    def free_energy(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None
        z = (X - self.mean_) / (self.std_ + self.epsilon)
        return np.sum(z**2, axis=1)

    def score(self, X: np.ndarray, band_ratio: np.ndarray, alpha: float) -> np.ndarray:
        assert self.energy_mean_ is not None and self.energy_std_ is not None
        base = (self.free_energy(X) - self.energy_mean_) / (self.energy_std_ + self.epsilon)
        return base + float(alpha) * np.log1p(np.asarray(band_ratio, dtype=float))


class ShrinkageMahalanobisEnergyModel(EnergyModelBase):
    def __init__(self, shrinkage: float = 0.15, epsilon: float = 1e-8) -> None:
        self.shrinkage = float(shrinkage)
        self.epsilon = float(epsilon)
        self.mean_: np.ndarray | None = None
        self.precision_: np.ndarray | None = None
        self.energy_mean_: float | None = None
        self.energy_std_: float | None = None

    def fit(self, X_normal: np.ndarray) -> None:
        if X_normal.ndim != 2 or X_normal.shape[0] == 0:
            raise ValueError('X_normal must be a non-empty 2D array')
        self.mean_ = np.mean(X_normal, axis=0)
        centered = X_normal - self.mean_
        covariance = np.cov(centered, rowvar=False)
        covariance = np.atleast_2d(covariance)
        diag_target = np.diag(np.diag(covariance))
        covariance_shrunk = (1.0 - self.shrinkage) * covariance + self.shrinkage * diag_target
        covariance_shrunk += self.epsilon * np.eye(covariance_shrunk.shape[0], dtype=float)
        self.precision_ = np.linalg.pinv(covariance_shrunk)
        energy = self.free_energy(X_normal)
        self.energy_mean_ = float(np.mean(energy))
        self.energy_std_ = float(np.std(energy))

    def free_energy(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.precision_ is not None
        centered = X - self.mean_
        return np.einsum('bi,ij,bj->b', centered, self.precision_, centered)

    def score(self, X: np.ndarray, band_ratio: np.ndarray, alpha: float) -> np.ndarray:
        assert self.energy_mean_ is not None and self.energy_std_ is not None
        base = (self.free_energy(X) - self.energy_mean_) / (self.energy_std_ + self.epsilon)
        return base + float(alpha) * np.log1p(np.asarray(band_ratio, dtype=float))


class IsolationForestEnergyModel(EnergyModelBase):
    def __init__(self, n_estimators: int = 200, max_samples: str | int = 'auto', contamination: str | float = 'auto', random_state: int = 42) -> None:
        sklearn_spec = importlib.util.find_spec('sklearn')
        if sklearn_spec is None:
            raise ImportError('scikit-learn is required for IsolationForestEnergyModel')
        from sklearn.ensemble import IsolationForest

        self.model = IsolationForest(
            n_estimators=int(n_estimators),
            max_samples=max_samples,
            contamination=contamination,
            random_state=int(random_state),
        )
        self.energy_mean_: float | None = None
        self.energy_std_: float | None = None

    def fit(self, X_normal: np.ndarray) -> None:
        self.model.fit(X_normal)
        energy = self.free_energy(X_normal)
        self.energy_mean_ = float(np.mean(energy))
        self.energy_std_ = float(np.std(energy))

    def free_energy(self, X: np.ndarray) -> np.ndarray:
        anomaly_score = -self.model.score_samples(X)
        return np.asarray(anomaly_score, dtype=float)

    def score(self, X: np.ndarray, band_ratio: np.ndarray, alpha: float) -> np.ndarray:
        assert self.energy_mean_ is not None and self.energy_std_ is not None
        base = (self.free_energy(X) - self.energy_mean_) / (self.energy_std_ + 1e-8)
        return base + float(alpha) * np.log1p(np.asarray(band_ratio, dtype=float))
