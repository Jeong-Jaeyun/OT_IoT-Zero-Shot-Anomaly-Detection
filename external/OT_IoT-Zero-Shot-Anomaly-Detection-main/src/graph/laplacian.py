from __future__ import annotations

import numpy as np


def compute_laplacian(
    A: np.ndarray,
    lap_type: str = "normalized",
    eps: float = 1e-8,
    self_loop_weight: float = 1e-3,
) -> np.ndarray:
    """Compute an unnormalized or normalized graph Laplacian.

    The self-loop term is a numerical-stability regularizer for degree-zero
    nodes. It is not intended to remove disconnected components or collapse
    their zero-mode multiplicity.
    """
    adjacency = np.asarray(A, dtype=float)
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("A must be a square adjacency matrix")

    loop_weight = float(self_loop_weight)
    if loop_weight > 0.0:
        adjacency = adjacency + loop_weight * np.eye(adjacency.shape[0], dtype=float)

    degree = np.sum(adjacency, axis=1)
    degree_matrix = np.diag(degree)

    if lap_type == "unnormalized":
        return degree_matrix - adjacency
    if lap_type != "normalized":
        raise ValueError(f"Unsupported laplacian type: {lap_type}")

    inv_sqrt_degree = np.zeros_like(degree)
    nonzero = degree > eps
    inv_sqrt_degree[nonzero] = degree[nonzero] ** -0.5
    inv_sqrt_degree_matrix = np.diag(inv_sqrt_degree)
    identity = np.eye(adjacency.shape[0], dtype=float)
    return identity - inv_sqrt_degree_matrix @ adjacency @ inv_sqrt_degree_matrix
