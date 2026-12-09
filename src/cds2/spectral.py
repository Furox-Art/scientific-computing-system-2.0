"""Spectral graph theory: Laplacians, Fiedler vectors, spectral clustering."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import sparse

from ._determinism import canonicalize_signs, start_vector
from ._validation import require_integer
from .ml import KMeans

__all__ = [
    "laplacian",
    "fiedler_vector",
    "algebraic_connectivity",
    "spectral_cluster",
]

FloatArray = NDArray[np.float64]


def laplacian(adj: object, normalized: bool = False) -> sparse.csr_matrix:
    """Graph Laplacian ``L = D - W`` (combinatorial or symmetric-normalized)."""
    # Degree is the weighted degree (row sum of W), not the binary degree
    # (count of neighbours). Using the binary degree made L = D_binary - W
    # and rows summed to -8 instead of 0 on [[0,9,1],[9,0,0],[1,0,0]].
    matrix = sparse.coo_matrix(adj).tocsr()
    if matrix.data.size and not np.all(np.isfinite(matrix.data)):
        raise ValueError("adjacency entries must be finite")
    if matrix.data.size and np.any(matrix.data < 0):
        raise ValueError("adjacency weights must be non-negative")
    degree = np.asarray(matrix.sum(axis=1)).ravel().astype(float)
    degree_matrix = sparse.diags(degree)
    combinatorial = (degree_matrix - matrix).tocsr()
    if not normalized:
        return combinatorial
    inverse_sqrt = 1.0 / np.sqrt(np.where(degree == 0.0, 1.0, degree))
    scaling = sparse.diags(inverse_sqrt)
    return (scaling @ combinatorial @ scaling).tocsr()


def _bottom_eigenvectors(
    laplacian_matrix: sparse.spmatrix, k: int, seed: int | None = None
) -> tuple[FloatArray, FloatArray]:
    from scipy.sparse.linalg import eigsh

    matrix = sparse.csr_matrix(laplacian_matrix).astype(float)
    if k == matrix.shape[0]:
        values, vectors = np.linalg.eigh(matrix.toarray())
    else:
        values, vectors = eigsh(
            matrix,
            k=k,
            sigma=-1e-6,
            which="LM",
            v0=start_vector(matrix.shape[0], seed),
        )
    order = np.argsort(values)
    return np.asarray(values[order]), canonicalize_signs(np.asarray(vectors[:, order]))


def fiedler_vector(adj: object, seed: int | None = None) -> FloatArray:
    """Eigenvector of the second-smallest Laplacian eigenvalue.

    Signs separate the two sides of the best bipartition. The Lanczos start
    vector is derived from ``seed``, so equal seeds give identical vectors.
    """
    laplacian_matrix = laplacian(adj)
    n = laplacian_matrix.shape[0]
    if n < 3:
        msg = "Fiedler vector needs at least 3 nodes"
        raise ValueError(msg)
    _values, vectors = _bottom_eigenvectors(laplacian_matrix, k=2, seed=seed)
    return vectors[:, 1]


def algebraic_connectivity(adj: object) -> float:
    """Second-smallest Laplacian eigenvalue - global connectivity measure."""
    laplacian_matrix = laplacian(adj)
    n = laplacian_matrix.shape[0]
    if n < 2:
        msg = "algebraic connectivity needs at least 2 nodes"
        raise ValueError(msg)
    values, _vectors = _bottom_eigenvectors(laplacian_matrix, k=2)
    return float(max(values[1], 0.0))


def spectral_cluster(
    adj: object,
    n_clusters: int,
    seed: int | None = None,
    normalized: bool = True,
) -> NDArray[np.int64]:
    """Cluster graph nodes by k-means on the bottom Laplacian eigenvectors."""
    n_clusters = require_integer(n_clusters, "n_clusters")
    laplacian_matrix = laplacian(adj, normalized=normalized)
    n = laplacian_matrix.shape[0]
    if not 1 <= n_clusters <= n:
        msg = "n_clusters must be between 1 and the number of nodes"
        raise ValueError(msg)
    _values, embedding = _bottom_eigenvectors(laplacian_matrix, k=n_clusters, seed=seed)
    row_norms = np.linalg.norm(embedding, axis=1, keepdims=True)
    unit_embedding = embedding / np.where(row_norms == 0.0, 1.0, row_norms)
    clusterer = KMeans(n_clusters=n_clusters, seed=seed).fit(unit_embedding)
    labels = clusterer.labels_
    assert labels is not None
    return labels
