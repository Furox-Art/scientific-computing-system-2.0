"""Sparse linear algebra — thin wrapper with CDS-native preconditioners jacobi/ilu."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.sparse.linalg import (
    LinearOperator,
    bicgstab,
    cg,
    eigsh,
    gmres,
    svds,
)

from ._determinism import canonicalize_signs, start_vector
from ._validation import integer_at_least

__all__ = [
    "IterativeSolveResult",
    "EigenpairsResult",
    "TruncatedSVDResult",
    "solve_cg",
    "solve_gmres",
    "solve_bicgstab",
    "largest_eigenpairs",
    "smallest_eigenpairs",
    "truncated_svd",
    "sparse_eye",
    "sparse_diag",
    "sparse_kron",
    "one_norm_est",
    "jacobi_preconditioner",
    "ilu_preconditioner",
]


@dataclass(frozen=True)
class IterativeSolveResult:
    """Solution of an iterative linear solver."""

    x: NDArray[np.float64]
    converged: bool
    iterations_info: int
    residual_norm: float | None = None


@dataclass(frozen=True)
class EigenpairsResult:
    """Eigenvalues and matching eigenvectors (columns)."""

    eigenvalues: NDArray[np.float64]
    eigenvectors: NDArray[np.float64]


@dataclass(frozen=True)
class TruncatedSVDResult:
    """Truncated SVD ``A ~ U diag(s) Vt``."""

    u: NDArray[np.float64]
    s: NDArray[np.float64]
    vt: NDArray[np.float64]


def _as_matrix(A: object) -> sparse.spmatrix | LinearOperator:
    if isinstance(A, LinearOperator):
        return A
    return sparse.csr_matrix(A)


def _finish(A: object, b: np.ndarray, x: np.ndarray, info: int) -> IterativeSolveResult:
    solution = np.asarray(x, dtype=float)
    residual_value = float(np.linalg.norm(_as_matrix(A) @ solution - b))
    return IterativeSolveResult(
        x=solution,
        converged=bool(info == 0),
        iterations_info=int(info),
        residual_norm=residual_value,
    )


def solve_cg(
    A: object,
    b: object,
    rtol: float = 1e-8,
    maxiter: int | None = None,
    M: LinearOperator | None = None,
) -> IterativeSolveResult:
    """Conjugate-gradient solve for symmetric positive-definite systems."""
    rhs = np.asarray(b, dtype=float)
    solution, info = cg(_as_matrix(A), rhs, rtol=rtol, maxiter=maxiter, M=M)
    return _finish(A, rhs, solution, info)


def solve_gmres(
    A: object,
    b: object,
    rtol: float = 1e-8,
    maxiter: int | None = None,
    restart: int | None = None,
    M: LinearOperator | None = None,
) -> IterativeSolveResult:
    """Generalized minimal residual solve for general square systems."""
    rhs = np.asarray(b, dtype=float)
    kwargs: dict[str, object] = {"rtol": rtol, "maxiter": maxiter}
    if restart is not None:
        kwargs["restart"] = restart
    solution, info = gmres(_as_matrix(A), rhs, M=M, **kwargs)
    return _finish(A, rhs, solution, info)


def solve_bicgstab(
    A: object,
    b: object,
    rtol: float = 1e-8,
    maxiter: int | None = None,
    M: LinearOperator | None = None,
) -> IterativeSolveResult:
    """Biconjugate gradient stabilized solve - often faster on nonsymmetric PDEs."""
    rhs = np.asarray(b, dtype=float)
    solution, info = bicgstab(_as_matrix(A), rhs, rtol=rtol, maxiter=maxiter, M=M)
    return _finish(A, rhs, solution, info)


def largest_eigenpairs(A: object, k: int = 6, seed: int | None = None) -> EigenpairsResult:
    """Algebraically largest eigenpairs of a symmetric matrix (Lanczos)."""
    matrix = _as_matrix(A)
    k = integer_at_least(k, "k", 1)
    if k >= matrix.shape[0]:
        raise ValueError(f"k must be less than the matrix size {matrix.shape[0]}")
    values, vectors = eigsh(matrix, k=k, which="LA", v0=start_vector(matrix.shape[0], seed))
    order = np.argsort(values)[::-1]
    return EigenpairsResult(
        eigenvalues=np.asarray(values[order]),
        eigenvectors=canonicalize_signs(np.asarray(vectors[:, order])),
    )


def smallest_eigenpairs(A: object, k: int = 6, seed: int | None = None) -> EigenpairsResult:
    """Smallest algebraic eigenpairs of a symmetric matrix/operator."""
    matrix = _as_matrix(A)
    k = integer_at_least(k, "k", 1)
    if k >= matrix.shape[0]:
        raise ValueError(f"k must be less than the matrix size {matrix.shape[0]}")
    values, vectors = eigsh(matrix, k=k, which="SA", v0=start_vector(matrix.shape[0], seed))
    order = np.argsort(values)
    return EigenpairsResult(
        eigenvalues=np.asarray(values[order]),
        eigenvectors=canonicalize_signs(np.asarray(vectors[:, order])),
    )


def truncated_svd(A: object, k: int = 6, seed: int | None = None) -> TruncatedSVDResult:
    """Rank-``k`` truncated singular value decomposition."""
    k = integer_at_least(k, "k", 1)
    matrix = sparse.csr_matrix(A)
    if k >= min(matrix.shape):
        raise ValueError(f"k must be less than the smallest matrix dimension {min(matrix.shape)}")
    u, s, vt = svds(matrix, k=k, solver="arpack", rng=seed)
    order = np.argsort(s)[::-1]
    return TruncatedSVDResult(
        u=np.asarray(u[:, order]), s=np.asarray(s[order]), vt=np.asarray(vt[order, :])
    )


def sparse_eye(n: int) -> sparse.csr_matrix:
    """Identity matrix in CSR form."""
    n = integer_at_least(n, "n", 1)
    return sparse.eye(n, format="csr")


def sparse_diag(values: Any, offsets: Sequence[int] | None = None) -> sparse.csr_matrix:
    """Diagonal (or multi-offset band) matrix from ``values``."""
    if offsets is None:
        return sparse.diags(np.asarray(values, dtype=float), offsets=0, format="csr")
    bands = [np.asarray(band, dtype=float) for band in values]
    return sparse.diags(bands, list(offsets), format="csr")


def sparse_kron(a: object, b: object) -> sparse.csr_matrix:
    """Kronecker product of two sparse matrices."""
    return sparse.kron(sparse.csr_matrix(a), sparse.csr_matrix(b), format="csr")


def one_norm_est(A: object, seed: int | None = None) -> float:
    """Lower bound estimate of the 1-norm of a square sparse matrix.

    ``seed`` pins scipy's global-RNG estimator; the NumPy RNG state is restored
    afterwards, so the call has no lasting side effect.
    """
    from scipy.sparse.linalg import onenormest

    matrix = sparse.csr_matrix(A)
    if seed is None:
        return float(onenormest(matrix))
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        return float(onenormest(matrix))
    finally:
        np.random.set_state(state)


def jacobi_preconditioner(A: object) -> LinearOperator:
    """Diagonal (Jacobi) preconditioner ``M = diag(A)^{-1}``."""
    matrix = sparse.csr_matrix(A)
    n = matrix.shape[0]
    diagonal_values = np.asarray(matrix.diagonal(), dtype=float)
    inverse_diagonal = np.where(diagonal_values != 0.0, 1.0 / diagonal_values, 1.0)

    def apply(vector: NDArray[np.float64]) -> NDArray[np.float64]:
        return inverse_diagonal * vector

    return LinearOperator((n, n), matvec=apply)


def ilu_preconditioner(
    A: object,
    drop_tol: float = 1e-4,
    fill_factor: float = 10.0,
) -> LinearOperator:
    """Incomplete-LU preconditioner via SuperLU's ILU factorization."""
    from scipy.sparse.linalg import spilu

    matrix = sparse.csc_matrix(A)
    n = matrix.shape[0]
    factorization = spilu(matrix, drop_tol=drop_tol, fill_factor=fill_factor)

    def apply(vector: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(factorization.solve(vector), dtype=float)

    return LinearOperator((n, n), matvec=apply)
