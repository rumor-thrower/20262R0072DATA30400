"""Sparse-matrix BM25, same scores as `bm25_probe.build_index` and `bm25_full`.

The document-by-term weight matrix is built once from the postings. A query is then
one sparse matrix-vector product over its distinct terms, instead of a Python loop
over every posting of every query term.
"""

import numpy as np
from bm25_probe import BM25Index
from scipy.sparse import csr_matrix


def build_bm25_matrix(
    index: BM25Index, n_docs: int
) -> tuple[csr_matrix, dict[str, int]]:
    """Return (docs x terms) weights and the term -> column map."""
    post, idf, lens, avgdl, k1, b = index
    col = {t: j for j, t in enumerate(post)}
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for t, plist in post.items():
        j = col[t]
        w = idf[t]
        for i, tf in plist:
            rows.append(i)
            cols.append(j)
            vals.append(w * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lens[i] / avgdl)))
    mat = csr_matrix(
        (np.asarray(vals, dtype=np.float32), (rows, cols)),
        shape=(n_docs, len(col)),
    )
    return mat, col


def bm25_scores_sparse(
    mat: csr_matrix, col: dict[str, int], qtoks: list[str]
) -> np.ndarray:
    """Score every document; each distinct query term counts once, as in bm25_full."""
    x = np.zeros(mat.shape[1], dtype=np.float32)
    for t in set(qtoks):
        j = col.get(t)
        if j is not None:
            x[j] = 1.0
    return np.asarray(mat @ x, dtype=np.float32)
