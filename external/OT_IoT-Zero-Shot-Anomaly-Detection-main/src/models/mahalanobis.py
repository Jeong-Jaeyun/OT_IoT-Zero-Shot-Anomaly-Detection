from __future__ import annotations

import numpy as np
from scipy.stats import chi2
from sklearn.covariance import LedoitWolf

from models.qbm import EnergyModelBase
from spectral.eigendecomp import validate_ordered_spectrum


class SpectralMahalanobisEnergy(EnergyModelBase):
    """Primary zero-shot spectral-energy basin estimator.

    The model fits only normal LF descriptors, estimates a Ledoit-Wolf covariance,
    and scores each descriptor by squared whitened distance from the normal basin.
    """

    uses_raw_descriptors = True

    def __init__(self, epsilon: float = 1e-8) -> None:
        self.epsilon = float(epsilon)
        self.mean_: np.ndarray | None = None
        self.covariance_: np.ndarray | None = None
        self.precision_: np.ndarray | None = None
        self.whitening_: np.ndarray | None = None
        self.shrinkage_: float | None = None
        self.train_energy_: np.ndarray | None = None
        self.n_features_: int | None = None
        self.covariance_eigenvalues_: np.ndarray | None = None

    def fit(self, X_normal: np.ndarray) -> "SpectralMahalanobisEnergy":
        X_normal = np.asarray(X_normal, dtype=float)
        if X_normal.ndim != 2 or X_normal.shape[0] == 0:
            raise ValueError("X_normal must be a non-empty 2D array")

        if X_normal.shape[0] == 1:
            self.mean_ = np.asarray(X_normal[0], dtype=float)
            covariance = self.epsilon * np.eye(X_normal.shape[1], dtype=float)
            self.shrinkage_ = 1.0
        else:
            estimator = LedoitWolf().fit(X_normal)
            covariance = np.asarray(estimator.covariance_, dtype=float)
            covariance = covariance + self.epsilon * np.eye(covariance.shape[0], dtype=float)
            self.mean_ = np.asarray(estimator.location_, dtype=float)
            self.shrinkage_ = float(estimator.shrinkage_)
        self.covariance_ = covariance
        self.precision_ = np.linalg.pinv(covariance)
        self.n_features_ = int(X_normal.shape[1])

        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        validate_ordered_spectrum(eigenvalues, name="covariance eigenvalues", atol=self.epsilon)
        eigenvalues = np.clip(eigenvalues, self.epsilon, None)
        self.covariance_eigenvalues_ = eigenvalues
        self.whitening_ = eigenvectors @ np.diag(eigenvalues**-0.5) @ eigenvectors.T
        self.train_energy_ = self.free_energy(X_normal)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.whitening_ is None:
            raise RuntimeError("Model must be fitted before transform")
        X = np.asarray(X, dtype=float)
        return (X - self.mean_) @ self.whitening_

    def free_energy(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.precision_ is None:
            raise RuntimeError("Model must be fitted before scoring")
        X = np.asarray(X, dtype=float)
        centered = X - self.mean_
        return np.einsum("bi,ij,bj->b", centered, self.precision_, centered)

    def score(self, X: np.ndarray, band_ratio: np.ndarray | None = None, alpha: float = 0.0) -> np.ndarray:
        return self.free_energy(X)

    def threshold(self, fpr: float = 0.01, method: str = "empirical") -> float:
        if self.n_features_ is None or self.train_energy_ is None:
            raise RuntimeError("Model must be fitted before thresholding")
        method_key = str(method).strip().lower()
        if method_key in {"chi2", "theoretical"}:
            return float(chi2.ppf(1.0 - float(fpr), df=int(self.n_features_)))
        if method_key in {"empirical", "quantile"}:
            return float(np.quantile(self.train_energy_, 1.0 - float(fpr)))
        raise ValueError(f"Unsupported Mahalanobis threshold method: {method}")

    def threshold_report(self, fpr: float = 0.01) -> dict[str, float]:
        return {
            "chi2": self.threshold(fpr=fpr, method="chi2"),
            "empirical": self.threshold(fpr=fpr, method="empirical"),
        }
