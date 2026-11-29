"""Make a small synthetic layered-cortex dataset for a quick test of the pipeline.

It writes two separate tissue sections with different random seeds:
  reference.h5ad  (annotated, used only to build NicheCards)
  target.h5ad     (the section to annotate; its labels are used only by `evaluate`)

Usage: python examples/make_toy_data.py --out-dir examples/toy
"""
import argparse
import os

import anndata as ad
import numpy as np
import pandas as pd

REGIONS = ["Layer1", "Layer2/3", "Layer4", "Layer5", "Layer6", "WM"]
MARKERS = {
    "Layer1": ["Reln", "Ndnf", "Cxcl14"], "Layer2/3": ["Cux2", "Lamp5", "Otof"],
    "Layer4": ["Rorb", "Rspo1", "Whrn"], "Layer5": ["Bcl11b", "Fezf2", "Parm1"],
    "Layer6": ["Foxp2", "Tle4", "Syt6"], "WM": ["Mbp", "Plp1", "Mog"],
}
CELLTYPE_GENES = {"Excit": ["Slc17a7"], "Inhib": ["Gad1", "Gad2"], "Astro": ["Aqp4", "Gfap"], "Oligo": ["Mobp"]}
CELLTYPE_MIX = {  # cell-type shares per region: Excit, Inhib, Astro, Oligo
    "Layer1": [0.15, 0.45, 0.35, 0.05], "Layer2/3": [0.65, 0.15, 0.15, 0.05],
    "Layer4": [0.70, 0.12, 0.12, 0.06], "Layer5": [0.65, 0.12, 0.13, 0.10],
    "Layer6": [0.60, 0.10, 0.12, 0.18], "WM": [0.05, 0.03, 0.12, 0.80],
}
THICKNESS = [0.10, 0.22, 0.14, 0.18, 0.18, 0.18]


def make_section(n_cells: int, seed: int, wobble: float) -> ad.AnnData:
    rng = np.random.default_rng(seed)
    background = [f"Gene{i:02d}" for i in range(40)]
    genes = [g for r in REGIONS for g in MARKERS[r]] + [g for v in CELLTYPE_GENES.values() for g in v] + background
    gi = {g: i for i, g in enumerate(genes)}
    width, height = 1000.0, 1400.0
    xy = rng.uniform([0, 0], [width, height], size=(n_cells, 2))
    depth = xy[:, 1] / height + wobble * np.sin(2 * np.pi * xy[:, 0] / width)
    bounds = np.cumsum(THICKNESS)
    region_idx = np.clip(np.searchsorted(bounds, np.clip(depth, 0, 0.999)), 0, len(REGIONS) - 1)
    region = np.array(REGIONS)[region_idx]
    types = list(CELLTYPE_GENES)
    celltype = np.array([types[rng.choice(4, p=CELLTYPE_MIX[r])] for r in region])
    rate = np.full((n_cells, len(genes)), 0.6)
    for i, (r, ri) in enumerate(zip(region, region_idx)):
        for g in MARKERS[r]:
            rate[i, gi[g]] = 3.5
        for nb in (ri - 1, ri + 1):  # weaker signal from adjacent layers makes boundaries hard
            if 0 <= nb < len(REGIONS):
                for g in MARKERS[REGIONS[nb]]:
                    rate[i, gi[g]] = 1.6
        for g in CELLTYPE_GENES[celltype[i]]:
            rate[i, gi[g]] = 5.0
    counts = rng.poisson(rate * rng.uniform(0.7, 1.3, size=(n_cells, 1))).astype(np.float32)
    obs = pd.DataFrame({"region": region, "cell_type": celltype, "depth": depth},
                       index=[f"cell{i:05d}" for i in range(n_cells)])
    a = ad.AnnData(X=counts, obs=obs, var=pd.DataFrame(index=genes))
    a.obsm["spatial"] = xy
    return a


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="examples/toy")
    p.add_argument("--n-cells", type=int, default=3000)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    make_section(a.n_cells, seed=1, wobble=0.00).write_h5ad(os.path.join(a.out_dir, "reference.h5ad"))
    make_section(a.n_cells, seed=2, wobble=0.03).write_h5ad(os.path.join(a.out_dir, "target.h5ad"))
    print(f"Wrote {a.out_dir}/reference.h5ad and {a.out_dir}/target.h5ad")


if __name__ == "__main__":
    main()
