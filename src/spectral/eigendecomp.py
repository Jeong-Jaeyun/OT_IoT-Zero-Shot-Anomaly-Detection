from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh, svds


def is_symmetric_operator(matrix: np.ndarray, atol: float = 1e-8) -> bool:
    return bool(np.allclose(matrix, matrix.T.conj(), atol=atol, rtol=0.0))


def validate_ordered_spectrum(values: np.ndarray, name: str = "spectrum", atol: float = 1e-8) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.size > 1 and np.any(np.diff(values) < -float(atol)):
        raise ValueError(f"{name} must be sorted in non-decreasing order")
    return values


def spectral_decompose_operator(
    operator: np.ndarray,
    k: int | None = None,
    sparse_threshold: int = 256,
    symmetry_tol: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Decompose a graph operator into spectral values and an orthonormal basis.

    Symmetric operators use eigendecomposition. Asymmetric operators use the left
    singular vectors of the operator so directed structure can be retained without
    requiring a non-orthogonal graph Fourier basis.
    """
    n_nodes = operator.shape[0]
    symmetric = is_symmetric_operator(operator, atol=symmetry_tol)

    if symmetric:
        if k is None or k >= n_nodes:
            values, basis = np.linalg.eigh(operator)
        elif n_nodes >= sparse_threshold:
            values, basis = eigsh(sparse.csr_matrix(operator), k=k, which='SM')
        else:
            values, basis = np.linalg.eigh(operator)
            values = values[:k]
            basis = basis[:, :k]
        order = np.argsort(values)
        values = np.asarray(np.real(values[order]), dtype=float)
        basis = np.asarray(basis[:, order], dtype=float)
        validate_ordered_spectrum(values, name="eigenvalues", atol=symmetry_tol)
        return values, basis, 'eigh'

    if k is None or k >= n_nodes:
        basis, values, _ = np.linalg.svd(operator, full_matrices=False)
    elif n_nodes >= sparse_threshold:
        basis, values, _ = svds(sparse.csr_matrix(operator), k=k, which='SM')
    else:
        basis, values, _ = np.linalg.svd(operator, full_matrices=False)
    order = np.argsort(values)
    values = np.asarray(values[order], dtype=float)
    basis = np.asarray(basis[:, order], dtype=float)
    if k is not None and basis.shape[1] > k:
        values = values[:k]
        basis = basis[:, :k]
    validate_ordered_spectrum(values, name="singular values", atol=symmetry_tol)
    return values, basis, 'svd'


def eigendecompose_laplacian(
    L: np.ndarray,
    k: int | None = None,
    sparse_threshold: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    values, basis, _ = spectral_decompose_operator(L, k=k, sparse_threshold=sparse_threshold)
    return values, basis
