"""Command line interface: `nicheagent build-cards | threshold | annotate | evaluate`."""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys

import pandas as pd


def _build_cards(a):
    from . import data as D
    from .nichecards import build_library, load_region_ontology

    ref = D.read_h5ad(a.reference)
    lib = build_library(ref, region_col=a.region_col, regions=load_region_ontology(a.regions),
                        celltype_col=a.celltype_col, depth_col=a.depth_col,
                        n_markers=a.n_markers, min_cells=a.min_cells, layer=a.layer,
                        source=os.path.basename(a.reference))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    lib.save(a.out)
    print(f"Saved {len(lib.cards)} NicheCards on {len(lib.genes)} genes to {a.out}")
    for c in lib.cards:
        print(f"  {c.name:<12} markers: {', '.join(c.markers[:6])} ...  {c.attributes}")


def _annotate(a):
    from . import data as D
    from .config import Config
    from .nichecards import NicheCardLibrary
    from .pipeline import annotate, make_client

    cfg = Config.from_yaml(a.config, reviewer=a.reviewer, radius=a.radius, tau=a.tau)
    adata = D.read_h5ad(a.h5ad)
    lib = NicheCardLibrary.load(a.cards)
    os.makedirs(a.out_dir, exist_ok=True)
    client = None
    if cfg.reviewer == "llm":
        client = make_client(cfg, dry_run_path=os.path.join(a.out_dir, "prompts.txt") if a.dry_run else None,
                             cache_path=os.path.join(a.out_dir, "llm_cache.jsonl"))
    table, summary = annotate(adata, lib, cfg, client=client)
    table.to_csv(os.path.join(a.out_dir, "predictions.csv"), index=False)
    with open(os.path.join(a.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "config"}, indent=1))
    print(f"Wrote {a.out_dir}/predictions.csv and summary.json")


def _threshold(a):
    from . import data as D
    from .config import Config
    from .nichecards import NicheCardLibrary
    from .pipeline import pooled_threshold

    cfg = Config.from_yaml(a.config, radius=a.radius)
    tau = pooled_threshold([D.read_h5ad(p) for p in a.h5ad], NicheCardLibrary.load(a.cards), cfg)
    print(f"tau = {tau:.6f}  ({cfg.tau_quantile:.0%} quantile of the margin over {len(a.h5ad)} sections)")
    print(f"Pass it to annotate with --tau {tau:.6f}")


def _evaluate(a):
    from . import data as D
    from .metrics import evaluate

    adata = D.read_h5ad(a.h5ad)
    pred = pd.read_csv(a.pred).set_index("unit_id")
    pred.index = pred.index.astype(str)
    truth = adata.obs[a.truth_col].astype(str)
    truth = truth[~truth.str.lower().isin(["nan", "none", ""])]
    common = truth.index.intersection(pred.index)
    if a.label_map:
        with open(a.label_map) as f:
            truth = truth.replace(json.load(f))
    expr = None
    if not a.no_asw:
        genes = D.top_variable_genes(adata, 2000)
        sub = adata[common]
        expr = D.expression(sub, genes=genes, log=True)
    rows = {}
    for col in [c for c in ("rb_label", "refined_label", "final_label") if c in pred]:
        rows[col] = evaluate(truth.loc[common].to_numpy(), pred.loc[common, col].to_numpy(),
                             expr=expr if col == "final_label" else None, align=a.align)
    res = pd.DataFrame(rows).T.round(4)
    print(res.to_string())
    if a.out:
        res.to_csv(a.out)
        print(f"Wrote {a.out}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="nicheagent", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-cards", help="build a NicheCard library from an annotated REFERENCE dataset")
    b.add_argument("--reference", required=True, help="reference .h5ad (disjoint from evaluation data)")
    b.add_argument("--region-col", dest="region_col", required=True, help="region label column in the reference")
    b.add_argument("--regions", help="region ontology JSON with aliases and curated markers")
    b.add_argument("--celltype-col", dest="celltype_col", help="reference cell-type column (for card attributes)")
    b.add_argument("--depth-col", dest="depth_col", help="reference depth column (for card attributes)")
    b.add_argument("--n-markers", dest="n_markers", type=int, default=20)
    b.add_argument("--min-cells", dest="min_cells", type=int, default=10)
    b.add_argument("--layer", default=None)
    b.add_argument("--out", required=True, help="output JSON")
    b.set_defaults(func=_build_cards)

    n = sub.add_parser("annotate", help="annotate a target dataset (reads no labels)")
    n.add_argument("--h5ad", required=True)
    n.add_argument("--cards", required=True, help="NicheCard library JSON")
    n.add_argument("--config", help="YAML config (see configs/)")
    n.add_argument("--reviewer", choices=["llm", "reranker", "none"], help="override the config")
    n.add_argument("--radius", type=float, help="override the config radius")
    n.add_argument("--tau", type=float, help="fixed escalation threshold (see `nicheagent threshold`)")
    n.add_argument("--dry-run", dest="dry_run", action="store_true", help="write LLM prompts, do not call the model")
    n.add_argument("--out-dir", dest="out_dir", required=True)
    n.set_defaults(func=_annotate)

    t = sub.add_parser("threshold", help="label-free tau pooled over several sections of one platform")
    t.add_argument("--h5ad", nargs="+", required=True, help="all sections of the platform")
    t.add_argument("--cards", required=True)
    t.add_argument("--config")
    t.add_argument("--radius", type=float)
    t.set_defaults(func=_threshold)

    e = sub.add_parser("evaluate", help="score predictions against ground truth")
    e.add_argument("--h5ad", required=True)
    e.add_argument("--pred", required=True, help="predictions.csv from `annotate`")
    e.add_argument("--truth-col", dest="truth_col", required=True)
    e.add_argument("--label-map", dest="label_map", help="JSON map from ground-truth names to NicheCard names")
    e.add_argument("--align", choices=["names", "hungarian"], default="names")
    e.add_argument("--no-asw", dest="no_asw", action="store_true")
    e.add_argument("--out", help="output CSV")
    e.set_defaults(func=_evaluate)

    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    a.func(a)


if __name__ == "__main__":
    sys.exit(main())
