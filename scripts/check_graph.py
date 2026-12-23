"""Recompute graph reach by shortest paths, independently of the notebook."""

from pathlib import Path
import numpy as np
from scipy.sparse.csgraph import shortest_path
from torch_geometric.datasets import Planetoid
from torch_geometric.utils import to_scipy_sparse_matrix


def main():
    root = Path(__file__).resolve().parents[1]
    data = Planetoid(str(root / "data/raw"), "Cora", split="public")[0]
    graph = to_scipy_sparse_matrix(data.edge_index, num_nodes=data.num_nodes).tocsr()
    distances = shortest_path(graph, method="D", directed=False, unweighted=True)
    labels = data.y.numpy()
    test = data.test_mask.numpy()
    source, target = graph.nonzero()
    same = labels[source] == labels[target]
    fraction = np.bincount(source, weights=same) / np.diff(graph.indptr)
    print("Edge agreement", same.mean())
    print("Test nodes with at least half matching", sum(fraction[test] >= 0.5))
    for depth in range(1, 11):
        reach = 100 * np.mean(distances <= depth)
        print(f"{depth:2d} layers   {reach:6.2f}%")
        if depth in (2, 5, 10):
            assert round(reach, 1) == {2: 1.4, 5: 30.0, 10: 81.6}[depth]
    assert sum(fraction[test] >= 0.5) == 882
    assert round(same.mean(), 2) == 0.81


if __name__ == "__main__":
    main()
