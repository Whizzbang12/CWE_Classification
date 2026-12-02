"""Exact search for all pairs of shingle sets with Jaccard similarity of at least a threshold.

Jaccard similarity = size of the shared part / size of both sets together (0 to 1). The search uses 'prefix filtering': order the shingles of every set from rare to common; two sets that are similar enough must share a shingle among their first few. This finds every pair above the threshold without comparing all pairs, and it uses no random numbers.
"""

import math
from collections import defaultdict

import numpy as np
from scipy import sparse


def to_ranks(sets):
    """Replace each shingle hash by its rank: rare shingles get small numbers."""
    lengths = np.array([len(s) for s in sets])
    values, inverse, counts = np.unique(np.concatenate(sets), return_inverse=True, return_counts=True)
    rank = np.empty(len(values), dtype=np.int64)
    rank[np.lexsort((values, counts))] = np.arange(len(values))
    ranked = rank[inverse]
    return [np.sort(part) for part in np.split(ranked, np.cumsum(lengths)[:-1])], len(values)


def all_pairs(ranked, threshold, progress=None):
    """Return (i, j, similarity) for every pair with similarity >= threshold."""
    order = sorted(range(len(ranked)), key=lambda i: (len(ranked[i]), i))
    index = defaultdict(list)
    pairs = []
    for done, i in enumerate(order, 1):
        x = ranked[i]
        size = len(x)
        if size == 0:
            continue
        prefix = size - math.ceil(threshold * size - 1e-9) + 1
        head = x[:prefix].tolist()
        candidates = set()
        for token in head:
            candidates.update(index.get(token, ()))
        minimum = threshold * size - 1e-9
        for j in candidates:
            y = ranked[j]
            if len(y) < minimum:
                continue
            shared = np.intersect1d(x, y, assume_unique=True).size
            similarity = shared / (size + len(y) - shared)
            if similarity >= threshold - 1e-12:
                pairs.append((min(i, j), max(i, j), similarity))
        for token in head:
            index[token].append(i)
        if progress and done % 5000 == 0:
            progress(done, len(order), len(pairs))
    return pairs


def exhaustive_pairs(ranked, n_shingles, queries, threshold, block=200):
    """Compare each query set with every set (no filtering). Used to check all_pairs."""
    lengths = np.array([len(s) for s in ranked])
    indices = np.concatenate(ranked)
    pointers = np.concatenate([[0], np.cumsum(lengths)])
    matrix = sparse.csr_matrix((np.ones(len(indices), dtype=np.int32), indices, pointers), shape=(len(ranked), n_shingles))
    transposed = matrix.T.tocsr()
    found = {}
    for start in range(0, len(queries), block):
        part = queries[start:start + block]
        shared = (matrix[part] @ transposed).tocoo()
        similarity = shared.data / (lengths[part][shared.row] + lengths[shared.col] - shared.data)
        for row, col, value in zip(shared.row[similarity >= threshold - 1e-12], shared.col[similarity >= threshold - 1e-12], similarity[similarity >= threshold - 1e-12]):
            i, j = int(part[row]), int(col)
            if i != j:
                found[(min(i, j), max(i, j))] = float(value)
    return found


class Groups:
    """Union-find: join pairs into groups."""

    def __init__(self):
        self.parent = {}

    def find(self, a):
        self.parent.setdefault(a, a)
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def join(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)
