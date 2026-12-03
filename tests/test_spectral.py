"""Tests for cds2.spectral graph analysis."""

import numpy as np
import pytest

from cds2 import spectral
from cds2.graph import from_edges


@pytest.fixture()
def path_graph():
    return from_edges(6, [(i, i + 1) for i in range(5)], directed=False)


class TestLaplacian:
    def test_row_sums_zero(self, path_graph) -> None:
        matrix = spectral.laplacian(path_graph).toarray()
        assert np.allclose(matrix.sum(axis=1), 0.0)

    def test_normalized_has_unit_diagonal(self, path_graph) -> None:
        matrix = spectral.laplacian(path_graph, normalized=True).toarray()
        assert np.allclose(np.diag(matrix), 1.0)

    def test_known_combinatorial_values(self, path_graph) -> None:
        matrix = spectral.laplacian(path_graph).toarray()
        assert matrix[0, 0] == pytest.approx(1.0)
        assert matrix[0, 1] == pytest.approx(-1.0)
        assert matrix[2, 2] == pytest.approx(2.0)


class TestConnectivity:
    @pytest.mark.parametrize(
        ("weight", "expected"),
        [(3.0, 6.0), (1.0, 2.0), (0.0, 0.0)],
        ids=["weighted", "unweighted", "disconnected"],
    )
    def test_two_node_connectivity(self, weight: float, expected: float) -> None:
        adj = [[0.0, weight], [weight, 0.0]]
        assert spectral.algebraic_connectivity(adj) == pytest.approx(expected, abs=1e-12)

    def test_algebraic_connectivity_of_path(self, path_graph) -> None:
        expected = 2.0 * (1.0 - np.cos(np.pi / 6))
        assert spectral.algebraic_connectivity(path_graph) == pytest.approx(expected, abs=1e-6)

    def test_disconnected_graph_has_zero_connectivity(self) -> None:
        adj = from_edges(4, [(0, 1), (2, 3)], directed=False)
        value = spectral.algebraic_connectivity(adj)
        assert value < 1e-8

    def test_fiedler_vector_bipartition_signs(self, path_graph) -> None:
        fiedler = spectral.fiedler_vector(path_graph)
        signs = np.sign(fiedler)
        assert np.all(signs[:3] == signs[0])
        assert np.all(signs[3:] == -signs[0])


class TestSpectralClustering:
    @pytest.mark.parametrize("normalized", [False, True])
    def test_single_node_single_cluster(self, normalized: bool) -> None:
        labels = spectral.spectral_cluster([[0.0]], n_clusters=1, seed=42, normalized=normalized)
        np.testing.assert_array_equal(labels, [0])

    @pytest.mark.parametrize("n", [2, 3, 6])
    @pytest.mark.parametrize("normalized", [False, True])
    def test_one_cluster_per_node(self, n: int, normalized: bool) -> None:
        adj = from_edges(
            n, [(i, i + 1, float(i + 3)) for i in range(n - 1)], weighted=True, directed=False
        )
        first = spectral.spectral_cluster(adj, n_clusters=n, seed=42, normalized=normalized)
        second = spectral.spectral_cluster(adj, n_clusters=n, seed=42, normalized=normalized)
        assert first.shape == (n,)
        np.testing.assert_array_equal(np.sort(first), np.arange(n))
        np.testing.assert_array_equal(first, second)

    def test_recovers_two_blobs(self) -> None:
        edges = [(i, i + 1) for i in range(4)] + [(5, 6), (6, 7), (7, 8), (8, 5)]
        adj = from_edges(9, edges, directed=False)
        labels = spectral.spectral_cluster(adj, n_clusters=2, seed=42)
        first_blob = set(labels[:4])
        second_blob = set(labels[5:])
        assert len(first_blob) == 1 and len(second_blob) == 1
        assert first_blob != second_blob

    def test_invalid_cluster_count_raises(self, path_graph) -> None:
        with pytest.raises(ValueError, match="n_clusters"):
            spectral.spectral_cluster(path_graph, n_clusters=99)


class TestSeededDeterminism:
    @pytest.mark.parametrize("n", [1, 2, 4, 6])
    @pytest.mark.parametrize("normalized", [False, True])
    def test_full_spectrum_eigenpairs(self, n: int, normalized: bool) -> None:
        adj = from_edges(
            n, [(i, i + 1, float(i + 3)) for i in range(n - 1)], weighted=True, directed=False
        )
        matrix = spectral.laplacian(adj, normalized=normalized)
        values, vectors = spectral._bottom_eigenvectors(matrix, k=n, seed=7)
        repeated_values, repeated_vectors = spectral._bottom_eigenvectors(matrix, k=n, seed=7)

        assert values.shape == (n,)
        assert vectors.shape == (n, n)
        assert np.all(np.diff(values) >= 0.0)
        np.testing.assert_allclose(values, np.linalg.eigvalsh(matrix.toarray()), atol=1e-12)
        np.testing.assert_allclose(matrix @ vectors, vectors * values, atol=1e-12)
        np.testing.assert_allclose(vectors.T @ vectors, np.eye(n), atol=1e-12)
        pivots = np.argmax(np.abs(vectors), axis=0)
        assert np.all(vectors[pivots, np.arange(n)] > 0.0)
        np.testing.assert_array_equal(values, repeated_values)
        np.testing.assert_array_equal(vectors, repeated_vectors)

    def test_fiedler_vector_reproducible_with_seed(self, path_graph) -> None:
        first = spectral.fiedler_vector(path_graph, seed=7)
        second = spectral.fiedler_vector(path_graph, seed=7)
        assert np.array_equal(first, second)

    def test_fiedler_vector_positive_pivot(self, path_graph) -> None:
        fiedler = spectral.fiedler_vector(path_graph, seed=7)
        assert fiedler[int(np.argmax(np.abs(fiedler)))] > 0.0

    def test_spectral_cluster_reproducible_with_seed(self) -> None:
        edges = [(i, i + 1) for i in range(4)] + [(5, 6), (6, 7), (7, 8), (8, 5)]
        adj = from_edges(9, edges, directed=False)
        first = spectral.spectral_cluster(adj, n_clusters=2, seed=42)
        second = spectral.spectral_cluster(adj, n_clusters=2, seed=42)
        assert np.array_equal(first, second)
