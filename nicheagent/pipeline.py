"""End-to-end NicheAgent annotation (paper Algorithm 4).

This function takes a target AnnData and a fixed NicheCard library. It never reads a
label column from the target data.
"""
from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from . import data as D
from .config import Config
from .graph import one_hop, radius_from_geometry, two_hop
from .markers import local_markers
from .nichecards import NicheCardLibrary
from .reranker import rerank
from .reviewer import DryRunClient, OllamaClient, review
from .scoring import (best_two, escalation_threshold, marker_consistency, neighbor_consistency,
                      neighbor_frequencies, prototype_distances, standardize, top_k_candidates)
from .smoothing import smooth_once

log = logging.getLogger("nicheagent")


def annotate(adata, library: NicheCardLibrary, cfg: Config, client=None) -> Tuple[pd.DataFrame, dict]:
    names = library.names
    R = len(names)

    # (1) spatial graph
    coords = D.get_coords(adata, cfg.spatial_key)
    rho = (radius_from_geometry(coords, cfg.radius_c, cfg.radius_round)
           if cfg.radius == "auto" else float(cfg.radius))
    A1 = one_hop(coords, rho)
    A2 = two_hop(A1)
    log.info("radius=%.1f, mean |N1|=%.1f, mean |N|=%.1f", rho, A1.sum(1).mean(), A2.sum(1).mean())

    # (2) local marker genes LM_i
    marker_genes = D.top_variable_genes(adata, cfg.max_marker_genes, cfg.layer)
    lin = D.expression(adata, layer=cfg.layer, genes=marker_genes, log=False)
    LM = local_markers(lin, A2, marker_genes, k=cfg.k_markers)
    del lin

    # (3) prototype distances on the shared gene set
    shared = [g for g in library.genes if g in set(adata.var_names)]
    if len(shared) < 2:
        raise ValueError("Fewer than 2 NicheCard genes are in this dataset's panel.")
    Z, Mu = standardize(D.expression(adata, layer=cfg.layer, genes=shared, log=True),
                        library.centroids(shared))
    Dist = prototype_distances(Z, Mu)
    rb_idx = Dist.argmin(axis=1)                                    # RB-only

    # (4) context-refined score d'_ir and margin
    M = marker_consistency(LM, [c.markers for c in library.cards], adata.var_names)
    N = neighbor_consistency(rb_idx, A2, R)
    Dref = Dist - cfg.lambda_marker * M - cfg.lambda_neighbor * N
    ref_idx, _, gamma = best_two(Dref)
    tau = escalation_threshold(gamma, cfg.tau_quantile)
    esc = np.where(gamma <= tau)[0]
    cand = top_k_candidates(Dref[esc], cfg.top_k_cards)
    log.info("tau=%.4f, escalated %d / %d units (%.1f%%)", tau, len(esc), len(gamma),
             100 * len(esc) / len(gamma))

    # (5) review of escalated units
    reviewed = ref_idx.copy()
    stats = {}
    if cfg.reviewer == "reranker":
        reviewed[esc] = rerank(Dist, M, N, esc, cand, cfg.reranker_weights)
    elif cfg.reviewer == "llm":
        if client is None:
            client = OllamaClient(**vars(cfg.llm))
        nb = [neighbor_frequencies(rb_idx, A2, i, names) for i in esc]
        choice, stats = review(esc, adata.obs_names, ref_idx[esc], cand, names,
                               [c.aliases for c in library.cards],
                               [c.attributes for c in library.cards], nb, LM,
                               adata.var_names, client, use_rules=cfg.use_marker_rules)
        reviewed[esc] = choice
    elif cfg.reviewer != "none":
        raise ValueError(f"Unknown reviewer: {cfg.reviewer}")

    # (6) one round of smoothing
    final = smooth_once(reviewed, A1, R) if cfg.smoothing else reviewed

    escalated = np.zeros(len(gamma), dtype=bool)
    escalated[esc] = True
    nm = np.asarray(names)
    table = pd.DataFrame({
        "unit_id": adata.obs_names, "rb_label": nm[rb_idx], "refined_label": nm[ref_idx],
        "margin": gamma, "escalated": escalated, "reviewed_label": nm[reviewed],
        "final_label": nm[final], "local_markers": [",".join(m) for m in LM]})
    summary = {"n_units": int(len(gamma)), "radius": rho, "tau": tau,
               "n_escalated": int(len(esc)), "frac_escalated": float(len(esc) / len(gamma)),
               "n_shared_genes": len(shared), "reviewer": cfg.reviewer, "review_stats": stats,
               "config": cfg.to_dict()}
    return table, summary


def make_client(cfg: Config, dry_run_path: Optional[str] = None, cache_path: Optional[str] = None):
    if dry_run_path:
        return DryRunClient(dry_run_path)
    return OllamaClient(cache_path=cache_path, **vars(cfg.llm))
