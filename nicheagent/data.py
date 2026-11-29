"""Loading AnnData files and preparing expression matrices."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import scipy.sparse as sp

try:
    import anndata as ad
except ImportError as e:  # pragma: no cover
    raise ImportError("NicheAgent needs `anndata`. Install with `pip install anndata`.") from e

TARGET_SUM = 1e4


def read_h5ad(path: str) -> "ad.AnnData":
    adata = ad.read_h5ad(path)
    adata.var_names_make_unique()
    adata.obs_names_make_unique()
    return adata


def get_coords(adata, spatial_key: str = "spatial", x_col: Optional[str] = None,
               y_col: Optional[str] = None) -> np.ndarray:
    """Return an (n, 2) array of spatial coordinates."""
    if x_col and y_col:
        return adata.obs[[x_col, y_col]].to_numpy(dtype=float)
    if spatial_key in adata.obsm:
        return np.asarray(adata.obsm[spatial_key], dtype=float)[:, :2]
    for xc, yc in (("x", "y"), ("X", "Y"), ("array_col", "array_row")):
        if xc in adata.obs and yc in adata.obs:
            return adata.obs[[xc, yc]].to_numpy(dtype=float)
    raise KeyError(f"No coordinates found: expected obsm['{spatial_key}'] or obs x/y columns.")


def _is_log_normalized(X) -> bool:
    """Heuristic: log-normalized data has non-integer values and a small maximum."""
    vals = X.data if sp.issparse(X) else np.asarray(X).ravel()
    if vals.size == 0:
        return False
    sample = vals[: min(vals.size, 200_000)]
    has_fraction = np.any(np.abs(sample - np.round(sample)) > 1e-6)
    return bool(has_fraction and sample.max() < 50)


def expression(adata, layer: Optional[str] = None, genes: Optional[Sequence[str]] = None,
               log: bool = True) -> np.ndarray:
    """Library-size normalized expression (CP10k), as log1p (log=True) or linear (log=False).

    If the matrix is already log-normalized it is used as is (and converted back with
    expm1 when linear values are needed). Columns follow `genes` when given.
    """
    X = adata.layers[layer] if layer else adata.X
    X = X.tocsr() if sp.issparse(X) else np.asarray(X, dtype=float)
    already_log = _is_log_normalized(X)
    if not already_log:
        lib = np.asarray(X.sum(axis=1)).ravel()
        lib[lib == 0] = 1.0
        scale = TARGET_SUM / lib
        X = sp.diags(scale) @ X if sp.issparse(X) else X * scale[:, None]
    if genes is not None:
        idx = adata.var_names.get_indexer(list(genes))
        if np.any(idx < 0):
            missing = [g for g, i in zip(genes, idx) if i < 0][:5]
            raise KeyError(f"Genes not in dataset: {missing} ...")
        X = X[:, idx]
    X = X.toarray() if sp.issparse(X) else X
    X = np.asarray(X, dtype=np.float64)
    if already_log:
        return X if log else np.expm1(X)
    return np.log1p(X) if log else X


def top_variable_genes(adata, n: int, layer: Optional[str] = None) -> list:
    """Return up to `n` genes with the highest variance of log expression."""
    if adata.n_vars <= n:
        return list(adata.var_names)
    X = adata.layers[layer] if layer else adata.X
    if sp.issparse(X):
        X = X.tocsc()
        mean = np.asarray(X.mean(axis=0)).ravel()
        sq = np.asarray(X.multiply(X).mean(axis=0)).ravel()
        var = sq - mean ** 2
    else:
        var = np.asarray(X).var(axis=0)
    keep = np.argsort(-var)[:n]
    return list(adata.var_names[np.sort(keep)])
