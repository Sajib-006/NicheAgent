"""Evaluation metrics (paper Appendix, Evaluation Metrics and Protocol).

Ground-truth labels are used here only, after annotation is finished.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn import metrics as skm
from sklearn.decomposition import PCA


def hungarian_map(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, str]:
    """One-to-one map from predicted labels to true labels that maximizes matches.
    Used only for methods that output anonymous clusters."""
    t, p = np.unique(y_true), np.unique(y_pred)
    C = np.zeros((len(p), len(t)))
    for i, a in enumerate(p):
        for j, b in enumerate(t):
            C[i, j] = np.sum((y_pred == a) & (y_true == b))
    r, c = linear_sum_assignment(-C)
    return {p[i]: t[j] for i, j in zip(r, c)}


def evaluate(y_true, y_pred, expr: Optional[np.ndarray] = None, align: str = "names",
             n_pcs: int = 50) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(str)
    y_pred = np.asarray(y_pred).astype(str)
    out = {
        "NMI": skm.normalized_mutual_info_score(y_true, y_pred, average_method="arithmetic"),
        "HOM": skm.homogeneity_score(y_true, y_pred),
        "COM": skm.completeness_score(y_true, y_pred),
        "ARI": skm.adjusted_rand_score(y_true, y_pred),
    }
    y_sup = y_pred
    if align == "hungarian":
        m = hungarian_map(y_true, y_pred)
        y_sup = np.array([m.get(v, "__unmatched__") for v in y_pred])
    out["ACC"] = skm.accuracy_score(y_true, y_sup)
    out["MF1"] = skm.f1_score(y_true, y_sup, average="macro", labels=np.unique(y_true), zero_division=0)
    out["BACC"] = skm.balanced_accuracy_score(y_true, y_sup) if set(y_sup) & set(y_true) else 0.0
    if expr is not None and len(np.unique(y_pred)) > 1:
        k = min(n_pcs, expr.shape[1] - 1, expr.shape[0] - 1)
        Xp = PCA(n_components=k, random_state=0).fit_transform(expr)
        n = len(y_pred)
        idx = np.random.default_rng(0).choice(n, size=min(n, 10000), replace=False)
        out["ASW"] = float(skm.silhouette_score(Xp[idx], y_pred[idx]))
    return {k: float(v) for k, v in out.items()}
