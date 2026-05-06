from __future__ import annotations

import numpy as np


def graph_fourier_transform(U: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Apply the graph Fourier transform using an orthonormal spectral basis."""
    return U.conj().T @ X
