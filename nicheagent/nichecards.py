"""NicheCards: Card(r) = (mu_r, M_r, A_r) (paper Section 2.4).

A NicheCard library is built once from an annotated REFERENCE dataset that is disjoint
from the datasets you evaluate on (different subject, slice or replicate). It is saved
as JSON and then fixed. Annotation never reads labels from the target dataset.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Dict, List, Optional

import numpy as np

from . import data as D
from .markers import region_markers

# Cell-type name patterns used to summarize reference cell-type metadata into card attributes.
_CELLTYPE_PATTERNS = {
    "inhibitory": r"inhib|gaba|interneuron|pvalb|sst|vip",
    "excitatory": r"excit|glut|pyramid",
    "astro": r"astro",
    "oligo": r"oligo|\bod\b|opc",
}
_MYELIN_GENES = ("Mbp", "Plp1", "Mog", "Mobp")


@dataclass
class NicheCard:
    name: str
    centroid: List[float]                       # mu_r: mean log-normalized expression on `genes`
    markers: List[str]                          # M_r: canonical marker set
    aliases: List[str] = field(default_factory=list)       # A_r
    attributes: Dict[str, float] = field(default_factory=dict)  # summary fields shown in the prompt


@dataclass
class NicheCardLibrary:
    genes: List[str]
    cards: List[NicheCard]
    meta: Dict = field(default_factory=dict)

    @property
    def names(self) -> List[str]:
        return [c.name for c in self.cards]

    def centroids(self, genes: Optional[List[str]] = None) -> np.ndarray:
        M = np.asarray([c.centroid for c in self.cards], dtype=np.float64)
        if genes is None:
            return M
        idx = [self.genes.index(g) for g in genes]
        return M[:, idx]

    def save(self, path: str) -> None:
        payload = {"meta": self.meta, "genes": self.genes, "cards": [asdict(c) for c in self.cards]}
        with open(path, "w") as f:
            json.dump(payload, f, indent=1)

    @classmethod
    def load(cls, path: str) -> "NicheCardLibrary":
        with open(path) as f:
            payload = json.load(f)
        cards = [NicheCard(**c) for c in payload["cards"]]
        return cls(genes=payload["genes"], cards=cards, meta=payload.get("meta", {}))


def load_region_ontology(path: Optional[str]) -> Dict[str, dict]:
    if not path:
        return {}
    with open(path) as f:
        return json.load(f).get("regions", {})


def _celltype_fractions(celltypes: np.ndarray) -> Dict[str, float]:
    low = np.char.lower(celltypes.astype(str))
    out = {}
    for key, pat in _CELLTYPE_PATTERNS.items():
        rx = re.compile(pat)
        out[key] = float(np.mean([bool(rx.search(c)) for c in low])) if len(low) else 0.0
    return out


def _minmax(values: Dict[str, float]) -> Dict[str, float]:
    v = np.array(list(values.values()), dtype=float)
    lo, hi = v.min(), v.max()
    span = hi - lo if hi > lo else 1.0
    return {k: (x - lo) / span for k, x in values.items()}


def build_library(adata, region_col: str, regions: Optional[Dict[str, dict]] = None,
                  celltype_col: Optional[str] = None, depth_col: Optional[str] = None,
                  n_markers: int = 20, min_cells: int = 10, layer: Optional[str] = None,
                  source: str = "") -> NicheCardLibrary:
    """Build NicheCards from an annotated reference AnnData.

    genes     : the union of all card markers. Prototype distances use only these genes
                (intersected with the target panel at annotation time).
    centroid  : mean log-normalized expression of the reference cells in each region,
                on `genes`.
    markers   : curated markers from `regions` (if given) followed by the top region-level
                enriched genes of the reference (same enrichment as the local markers).
    attributes: optional summaries from reference metadata: `ie` (inhibitory share of
                neurons), `astro`, `oligo` (cell-type fractions), `myelin` (myelin gene
                level, scaled 0-1 across regions), `depth` (scaled 0-1).
    """
    regions = regions or {}
    labels = adata.obs[region_col].astype(str).to_numpy()
    keep_regions = [r for r in sorted(set(labels)) if (labels == r).sum() >= min_cells
                    and r.lower() not in ("nan", "none", "")]
    if regions:  # restrict to the ontology when one is given
        keep_regions = [r for r in keep_regions if r in regions]
    mask = np.isin(labels, keep_regions)
    ref = adata[mask]
    labels = labels[mask]
    genes = list(ref.var_names)

    log_x = D.expression(ref, layer=layer, log=True)
    lin_x = D.expression(ref, layer=layer, log=False)
    auto_markers = region_markers(lin_x, labels, genes, n=n_markers)

    myelin_idx = [genes.index(g) for g in _MYELIN_GENES if g in genes]
    myelin_raw, depth_raw = {}, {}
    cards = []
    for r in keep_regions:
        sel = labels == r
        curated = [g for g in regions.get(r, {}).get("markers", []) if g in genes]
        markers = list(dict.fromkeys(curated + auto_markers[r]))[:max(n_markers, len(curated))]
        attrs = {}
        if celltype_col and celltype_col in ref.obs:
            fr = _celltype_fractions(ref.obs[celltype_col].to_numpy()[sel])
            neurons = fr["inhibitory"] + fr["excitatory"]
            attrs["ie"] = fr["inhibitory"] / neurons if neurons > 0 else 0.0
            attrs["astro"] = fr["astro"]
            attrs["oligo"] = fr["oligo"]
        if myelin_idx:
            myelin_raw[r] = float(log_x[sel][:, myelin_idx].mean())
        if depth_col and depth_col in ref.obs:
            depth_raw[r] = float(ref.obs[depth_col].to_numpy(dtype=float)[sel].mean())
        cards.append(NicheCard(name=r, centroid=log_x[sel].mean(axis=0).tolist(),
                               markers=markers, aliases=list(regions.get(r, {}).get("aliases", [])),
                               attributes=attrs))
    for scaled, key in ((_minmax(myelin_raw) if myelin_raw else {}, "myelin"),
                        (_minmax(depth_raw) if depth_raw else {}, "depth")):
        for c in cards:
            if c.name in scaled:
                c.attributes[key] = scaled[c.name]
    card_genes = list(dict.fromkeys(g for c in cards for g in c.markers))
    gidx = [genes.index(g) for g in card_genes]
    for c in cards:
        c.attributes = {k: round(float(v), 2) for k, v in c.attributes.items()}
        c.centroid = np.round(np.asarray(c.centroid)[gidx], 5).tolist()

    meta = {"source": source, "region_col": region_col, "n_reference_units": int(mask.sum()),
            "created": date.today().isoformat(),
            "note": "Built from a reference dataset only. Keep it disjoint from evaluation data."}
    return NicheCardLibrary(genes=card_genes, cards=cards, meta=meta)
