"""Deterministic non-LLM reranker baseline (paper Section 2.7, Table 4).

It sees the same inputs as the LLM reviewer and relabels only escalated cells. Each of the
top-K candidate regions gets a fixed weighted score

    s_ir = w_proto * softmax_r(-d_ir) + w_marker * M_ir + w_neighbor * N_ir

and the best candidate wins. The weights are fixed and shared across datasets. Nothing is
trained, so the setting stays zero-shot.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

DEFAULT_WEIGHTS = {"proto": 0.4, "marker": 0.3, "neighbor": 0.3}


def rerank(D: np.ndarray, M: np.ndarray, N: np.ndarray, cells: Sequence[int],
           candidates: np.ndarray, weights: dict = None) -> np.ndarray:
    """Return the chosen region index for each cell in `cells`.

    candidates: (len(cells), K) region indices for those cells.
    """
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    cells = np.asarray(cells)
    d = D[cells[:, None], candidates]
    p = np.exp(-(d - d.min(axis=1, keepdims=True)))
    p /= p.sum(axis=1, keepdims=True)
    s = w["proto"] * p + w["marker"] * M[cells[:, None], candidates] \
        + w["neighbor"] * N[cells[:, None], candidates]
    return candidates[np.arange(len(cells)), s.argmax(axis=1)]
