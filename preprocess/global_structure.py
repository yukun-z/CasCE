from __future__ import annotations

import networkx as nx
import numpy as np
import scipy.sparse as sparse
from sklearn import preprocessing
from sklearn.utils.extmath import randomized_svd


class SparseMatrixFactorizationEmbedding:
    """ProNE pre-factorization stage without spectral propagation."""

    def __init__(self, dimension: int, random_state: int = 0):
        self.dimension = dimension
        self.random_state = random_state

    def fit_transform(self, graph: nx.Graph) -> dict[str, np.ndarray]:
        node_ids = list(graph.nodes())
        if not node_ids:
            return {}
        if len(node_ids) == 1:
            return {str(node_ids[0]): np.zeros(self.dimension, dtype=np.float32)}

        adjacency = sparse.csr_matrix(nx.adjacency_matrix(graph, nodelist=node_ids))
        transition = preprocessing.normalize(adjacency, norm="l1")
        negative_distribution = np.asarray(transition.sum(axis=0))[0] ** 0.75
        total = negative_distribution.sum()
        if total <= 0:
            negative_distribution = np.full_like(
                negative_distribution,
                1.0 / len(negative_distribution),
            )
        else:
            negative_distribution /= total
        negative = adjacency.dot(sparse.diags(negative_distribution, format="csr"))

        transition.data[transition.data <= 0] = 1
        negative.data[negative.data <= 0] = 1
        transition.data = np.log(transition.data)
        negative.data = np.log(negative.data)
        factorization_matrix = transition - negative

        components = min(self.dimension, max(1, len(node_ids) - 1))
        left, singular_values, _ = randomized_svd(
            sparse.csc_matrix(factorization_matrix),
            n_components=components,
            n_iter=5,
            random_state=self.random_state,
        )
        embeddings = preprocessing.normalize(
            left * np.sqrt(singular_values),
            norm="l2",
        ).astype(np.float32)
        if components < self.dimension:
            embeddings = np.pad(
                embeddings,
                ((0, 0), (0, self.dimension - components)),
            )
        return {
            str(node_id): embeddings[index]
            for index, node_id in enumerate(node_ids)
        }
