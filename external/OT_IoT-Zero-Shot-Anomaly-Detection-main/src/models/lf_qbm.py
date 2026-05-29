from __future__ import annotations

import numpy as np

from models.mahalanobis import SpectralMahalanobisEnergy
from models.qbm import EnergyModelBase, QuantumBoltzmannModel, RBMFreeEnergyModel


class LFAnomalyDetector:
    """Facade for LF descriptors with Mahalanobis primary or RBM secondary energy."""

    def __init__(
        self,
        model_type: str = "mahalanobis",
        threshold_fpr: float = 0.01,
        threshold_method: str = "empirical",
        **model_kwargs,
    ) -> None:
        self.model_type = str(model_type).strip().lower()
        self.threshold_fpr = float(threshold_fpr)
        self.threshold_method = str(threshold_method).strip().lower()
        if self.model_type in {"mahalanobis", "spectral_mahalanobis"}:
            self.model: EnergyModelBase = SpectralMahalanobisEnergy(**model_kwargs)
        elif self.model_type in {"rbm", "rbm_free_energy"}:
            self.model = RBMFreeEnergyModel(**model_kwargs)
        elif self.model_type in {"qbm", "qiskit_qbm", "quantum_boltzmann"}:
            self.model = QuantumBoltzmannModel(**model_kwargs)
        else:
            raise ValueError(f"Unsupported LF model type: {model_type}")
        self.threshold_: float | None = None

    def fit(self, X_normal: np.ndarray) -> "LFAnomalyDetector":
        self.model.fit(X_normal)
        if isinstance(self.model, SpectralMahalanobisEnergy):
            self.threshold_ = self.model.threshold(fpr=self.threshold_fpr, method=self.threshold_method)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return self.model.free_energy(X)

    def detect(self, X: np.ndarray, threshold: float | None = None) -> np.ndarray:
        resolved_threshold = self.threshold_ if threshold is None else float(threshold)
        if resolved_threshold is None:
            raise RuntimeError("No threshold is available. Fit the detector or pass threshold.")
        return (self.score(X) >= resolved_threshold).astype(int)
