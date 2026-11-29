"""One round of spatial majority smoothing over N1(i) (paper Section 2.8).

Ties keep the current label.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def smooth_once(labels_idx: np.ndarray, A1: sp.csr_matrix, n_regions: int) -> np.ndarray:
    n = len(labels_idx)
    onehot = sp.csr_matrix((np.ones(n), (np.arange(n), labels_idx)), shape=(n, n_regions))
    counts = np.asarray((A1 @ onehot).todense())
    top = counts.max(axis=1, keepdims=True)
    unique = (counts == top).sum(axis=1) == 1
    return np.where(unique, counts.argmax(axis=1), labels_idx)
