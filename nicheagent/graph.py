"""Radius-based spatial graph with 2-hop expansion (paper Section 2.2, Algorithm 1)."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors, radius_neighbors_graph


def radius_from_geometry(coords: np.ndarray, c: float = 4.0, round_to: float = 50.0) -> float:
    """Label-free radius rule: rho = c * median nearest-neighbor distance.

    The result is rounded to the nearest `round_to` units (50 um in the paper).
    """
    nn = NearestNeighbors(n_neighbors=2).fit(coords)
    dist, _ = nn.kneighbors(coords)
    rho = c * float(np.median(dist[:, 1]))
    if round_to and round_to > 0:
        rho = max(round_to, round(rho / round_to) * round_to)
    return rho


def one_hop(coords: np.ndarray, radius: float) -> sp.csr_matrix:
    """N1(i) = {j : ||s_i - s_j|| <= rho}. The cell itself is included."""
    A = radius_neighbors_graph(coords, radius=radius, mode="connectivity", include_self=True)
    return A.tocsr().astype(np.float32)


def two_hop(A1: sp.csr_matrix) -> sp.csr_matrix:
    """N(i) = N1(i) union the N1 of every neighbor in N1(i)."""
    A2 = (A1 @ A1) + A1
    A2.data[:] = 1.0
    return A2.tocsr().astype(np.float32)


def row_normalize(A: sp.csr_matrix) -> sp.csr_matrix:
    deg = np.asarray(A.sum(axis=1)).ravel()
    deg[deg == 0] = 1.0
    return sp.diags(1.0 / deg) @ A
