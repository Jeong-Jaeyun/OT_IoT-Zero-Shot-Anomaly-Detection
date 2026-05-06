from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh

from graph.laplacian import compute_laplacian
from spectral.descriptor import compute_mode_energy
from spectral.eigendecomp import is_symmetric_operator, spectral_decompose_operator
from spectral.gft import graph_fourier_transform


class SpectralTransformer:
    def __init__(
        self,
        k_modes: int,
        laplacian_type: str = "normalized",
        epsilon: float = 1e-8,
        self_loop_weight: float = 1e-3,
        sparse_threshold: int = 256,
        graph_mode: str = "symmetrized",
    ) -> None:
        self.k_modes = int(k_modes)
        self.laplacian_type = laplacian_type
        self.epsilon = float(epsilon)
        self.self_loop_weight = float(self_loop_weight)
        self.sparse_threshold = int(sparse_threshold)
        self.graph_mode = str(graph_mode)

    def fit_transform(self, A: np.ndarray, X: np.ndarray) -> dict:
        raise NotImplementedError


class ExactEigenSpectralTransformer(SpectralTransformer):
    def fit_transform(self, A: np.ndarray, X: np.ndarray) -> dict:
        laplacian = compute_laplacian(
            A,
            lap_type=self.laplacian_type,
            eps=self.epsilon,
            self_loop_weight=self.self_loop_weight,
        )
        spectral_values, spectral_basis, decomposition = spectral_decompose_operator(
            laplacian,
            k=None,
            sparse_threshold=self.sparse_threshold,
        )
        x_hat = graph_fourier_transform(spectral_basis, X)
        return {
            "laplacian": laplacian,
            "eigenvalues": spectral_values,
            "eigenvectors": spectral_basis,
            "x_hat": x_hat,
            "mode_energy": compute_mode_energy(x_hat),
            "approximate": False,
            "decomposition": decomposition,
        }


class ChebyshevSpectralTransformer(SpectralTransformer):
    def __init__(
        self,
        k_modes: int,
        laplacian_type: str = "normalized",
        epsilon: float = 1e-8,
        self_loop_weight: float = 1e-3,
        sparse_threshold: int = 256,
        chebyshev_order: int = 16,
        graph_mode: str = "symmetrized",
    ) -> None:
        super().__init__(
            k_modes=k_modes,
            laplacian_type=laplacian_type,
            epsilon=epsilon,
            self_loop_weight=self_loop_weight,
            sparse_threshold=sparse_threshold,
            graph_mode=graph_mode,
        )
        self.chebyshev_order = max(int(chebyshev_order), int(k_modes))

    def _estimate_lmax(self, laplacian: np.ndarray) -> float:
        n_nodes = laplacian.shape[0]
        if not is_symmetric_operator(laplacian):
            spectral_values, _, _ = spectral_decompose_operator(laplacian, k=None, sparse_threshold=self.sparse_threshold)
            return float(np.max(np.asarray(spectral_values, dtype=float)))
        if n_nodes <= 4:
            return float(np.max(np.linalg.eigvalsh(laplacian)))
        try:
            value = eigsh(sparse.csr_matrix(laplacian), k=1, which="LM", return_eigenvectors=False)[0]
            return float(np.real(value))
        except Exception:
            return float(np.max(np.linalg.eigvalsh(laplacian)))

    def fit_transform(self, A: np.ndarray, X: np.ndarray) -> dict:
        laplacian = compute_laplacian(
            A,
            lap_type=self.laplacian_type,
            eps=self.epsilon,
            self_loop_weight=self.self_loop_weight,
        )
        if not is_symmetric_operator(laplacian):
            raise ValueError("Chebyshev mode currently requires a symmetric graph operator. Use spectral.mode=exact for directed_raw graphs.")
        n_nodes = A.shape[0]
        k_eff = min(self.k_modes, n_nodes)
        lmax = max(self._estimate_lmax(laplacian), self.epsilon)
        scaled_laplacian = sparse.csr_matrix((2.0 / lmax) * laplacian - np.eye(n_nodes))

        t0 = np.asarray(X, dtype=float)
        feature_energies = [np.sum(t0**2, axis=0) / max(1, X.size)]

        if k_eff > 1:
            t1 = scaled_laplacian @ t0
            feature_energies.append(np.sum(np.asarray(t1, dtype=float) ** 2, axis=0) / max(1, X.size))
        else:
            t1 = None

        t_prev_prev = t0
        t_prev = t1
        while len(feature_energies) < k_eff:
            t_next = 2.0 * (scaled_laplacian @ t_prev) - t_prev_prev
            t_next = np.asarray(t_next, dtype=float)
            feature_energies.append(np.sum(t_next**2, axis=0) / max(1, X.size))
            t_prev_prev, t_prev = t_prev, t_next

        chebyshev_nodes = np.cos((np.arange(k_eff) + 0.5) * np.pi / k_eff)
        lambda_grid = np.sort(0.5 * lmax * (chebyshev_nodes + 1.0))
        approximate_feature_energy = np.vstack(feature_energies).astype(float)
        approximate_x_hat = np.sqrt(np.maximum(approximate_feature_energy, 0.0))

        return {
            "laplacian": laplacian,
            "eigenvalues": lambda_grid,
            "eigenvectors": None,
            "x_hat": approximate_x_hat,
            "mode_energy": np.sum(approximate_feature_energy, axis=1),
            "approximate": True,
            "decomposition": "chebyshev",
        }


def build_spectral_transformer(config: dict) -> SpectralTransformer:
    spectral_cfg = config["spectral"]
    common_kwargs = {
        "k_modes": spectral_cfg["k_modes"],
        "laplacian_type": config["laplacian"]["type"],
        "epsilon": spectral_cfg["epsilon"],
        "self_loop_weight": config.get("laplacian", {}).get("self_loop_epsilon", 1e-3),
        "sparse_threshold": spectral_cfg.get("sparse_threshold", 256),
        "graph_mode": config["graph"].get("mode", "symmetrized"),
    }
    mode = spectral_cfg["mode"].lower()
    if mode == "exact":
        return ExactEigenSpectralTransformer(**common_kwargs)
    if mode == "chebyshev":
        return ChebyshevSpectralTransformer(
            **common_kwargs,
            chebyshev_order=spectral_cfg.get("chebyshev_order", spectral_cfg["k_modes"]),
        )
    raise ValueError(f"Unsupported spectral mode: {spectral_cfg['mode']}")
