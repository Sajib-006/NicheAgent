"""Prototype scoring, context refinement and confidence margin (paper Section 2.6).

d_ir  = ||z_i - mu_r||_2                      (RB-only uses argmin_r d_ir)
d'_ir = d_ir - lambda1 * M_ir - lambda2 * N_ir (context-refined score)
gamma_i = d'_(2nd best) - d'_(best)            (confidence margin)
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.spatial.distance import cdist


def standardize(target_log: np.ndarray, centroids_log: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """z-score target units per gene and put the prototypes on the same scale
    using the target statistics (paper Appendix, prototype alignment)."""
    mean = target_log.mean(axis=0, keepdims=True)
    std = target_log.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    return (target_log - mean) / std, (centroids_log - mean) / std


def prototype_distances(Z: np.ndarray, Mu: np.ndarray) -> np.ndarray:
    return cdist(Z, Mu, metric="euclidean")


def marker_consistency(local_markers: Sequence[Sequence[str]], card_markers: Sequence[Sequence[str]],
                       panel: Sequence[str]) -> np.ndarray:
    """M_ir: share of card r's markers (present in the panel) found in LM_i."""
    panel = set(panel)
    card_sets = [set(m) & panel for m in card_markers]
    M = np.zeros((len(local_markers), len(card_sets)))
    for i, lm in enumerate(local_markers):
        lm = set(lm)
        for r, cs in enumerate(card_sets):
            if cs:
                M[i, r] = len(lm & cs) / len(cs)
    return M


def neighbor_consistency(rb_idx: np.ndarray, A2: sp.csr_matrix, n_regions: int) -> np.ndarray:
    """N_ir: share of the 2-hop neighbors of i (excluding i) whose RB-only label is r."""
    A = A2.tolil(copy=True)
    A.setdiag(0)
    A = A.tocsr()
    A.eliminate_zeros()
    onehot = sp.csr_matrix((np.ones(len(rb_idx)), (np.arange(len(rb_idx)), rb_idx)),
                           shape=(len(rb_idx), n_regions))
    counts = np.asarray((A @ onehot).todense())
    deg = counts.sum(axis=1, keepdims=True)
    deg[deg == 0] = 1.0
    return counts / deg


def best_two(scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (best index, second index, margin) for a distance-like score (lower is better)."""
    order = np.argsort(scores, axis=1)
    best, second = order[:, 0], order[:, 1]
    rows = np.arange(scores.shape[0])
    return best, second, scores[rows, second] - scores[rows, best]


def top_k_candidates(scores: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(scores, axis=1)[:, :k]


def escalation_threshold(margin: np.ndarray, quantile: float = 0.2) -> float:
    """tau: a fixed quantile (20th percentile) of the margin distribution. Label free."""
    return float(np.quantile(margin, quantile))


def neighbor_frequencies(labels_idx: np.ndarray, A2: sp.csr_matrix, i: int, names: List[str],
                         top: int = 5) -> List[Tuple[str, float]]:
    row = A2.getrow(i).indices
    row = row[row != i]
    if row.size == 0:
        return []
    vals, cnt = np.unique(labels_idx[row], return_counts=True)
    order = np.argsort(-cnt)[:top]
    return [(names[vals[o]], cnt[o] / row.size) for o in order]
