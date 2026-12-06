"""Friends-of-friends grouping with periodic boundaries.

Two versions, which number groups differently:

fof_periodic    every point gets a label, singletons included, numbered by
                scipy connected_components. Used by fof_supercluster_finder.
fof_union_find  singletons get -1 and the returned halo pairs come too. Used by
                compare_methods and clusters_per_zone2. Pure Python, so slow
                for large catalogues; switching those scripts to fof_periodic
                would renumber their groups.
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def fof_periodic(positions: np.ndarray, linking_length: float, box_size: float):
    """Return FoF group labels using periodic boundaries."""
    if len(positions) == 0:
        return np.empty(0, dtype=int)

    # cKDTree(boxsize=...) applies minimum-image periodic distances.
    tree = cKDTree(positions, boxsize=box_size)

    # query_pairs returns every pair separated by <= linking_length.
    pairs = tree.query_pairs(linking_length, output_type="ndarray")

    n = len(positions)

    if pairs.size == 0:
        return np.arange(n, dtype=int)

    # Build an undirected graph and find connected components.
    rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
    data = np.ones(len(rows), dtype=np.uint8)

    graph = coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()
    _, labels = connected_components(graph, directed=False, return_labels=True)

    return labels


def fof_union_find(pos, linking_length, box_size):
    """Return (labels, pairs): FoF labels with -1 for singletons, and the linked pairs."""
    N = len(pos)
    tree  = cKDTree(pos, boxsize=box_size)
    pairs = tree.query_pairs(linking_length, output_type='ndarray')
    parent = np.arange(N, dtype=np.int32)
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for i, j in pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
    roots = np.array([find(i) for i in range(N)])
    unique, counts = np.unique(roots, return_counts=True)
    group_of_root  = {r: (gid if cnt > 1 else -1)
                      for gid, (r, cnt) in enumerate(zip(unique, counts))}
    labels = np.array([group_of_root[roots[i]] for i in range(N)], dtype=np.int32)
    return labels, pairs
