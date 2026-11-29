"""Neighborhood-enriched local marker genes (paper Section 2.5).

Delta_ig = log(mean_{j in N(i)} X_jg + eps) - log(mean_j X_jg + eps), computed on linear
(not log) normalized expression. LM_i is the top-k genes by Delta_ig.
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np
import scipy.sparse as sp

from .graph import row_normalize

EPS = 1e-6


def enrichment(linear_expr: np.ndarray, A2: sp.csr_matrix, eps: float = EPS) -> np.ndarray:
    local = row_normalize(A2) @ linear_expr
    global_mean = linear_expr.mean(axis=0, keepdims=True)
    return np.log(local + eps) - np.log(global_mean + eps)


def top_k_genes(scores: np.ndarray, genes: Sequence[str], k: int = 30) -> List[List[str]]:
    genes = np.asarray(genes)
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.take_along_axis(scores, part, axis=1).argsort(axis=1)[:, ::-1]
    top = np.take_along_axis(part, order, axis=1)
    return [list(genes[row]) for row in top]


def local_markers(linear_expr: np.ndarray, A2: sp.csr_matrix, genes: Sequence[str],
                  k: int = 30, eps: float = EPS) -> List[List[str]]:
    return top_k_genes(enrichment(linear_expr, A2, eps), genes, k)


def region_markers(linear_expr: np.ndarray, labels: np.ndarray, genes: Sequence[str],
                   n: int = 20, eps: float = EPS) -> dict:
    """Region-level version of the same enrichment, used to build NicheCards on a reference."""
    genes = np.asarray(genes)
    global_mean = linear_expr.mean(axis=0) + eps
    out = {}
    for r in np.unique(labels):
        delta = np.log(linear_expr[labels == r].mean(axis=0) + eps) - np.log(global_mean)
        out[str(r)] = list(genes[np.argsort(-delta)[:n]])
    return out
