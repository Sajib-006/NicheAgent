# NicheAgent

Code for the paper **"Constrained Language-Guided Refinement for Zero-Shot Spatial Annotation"**
(Sajib Acharjee Dip and Liqing Zhang, Virginia Tech).

NicheAgent labels every cell or spot in a spatial transcriptomics dataset with a tissue region
(for example a cortical layer). It does not train on the target data and reads no labels from it.
It works in three steps:

1. **Nearest prototype.** Each unit is matched to region prototypes ("NicheCards") built from a separate, annotated reference dataset.
2. **Context.** The match is refined with local marker genes and the labels of nearby units.
3. **Constrained review.** Only the least confident units (20% by default) go to a local LLM. The LLM must pick one label from a fixed list; any other answer is rejected.

![NicheAgent overview](assets/overview.png)

## Installation

```bash
git clone https://github.com/Sajib-006/NicheAgent.git
cd NicheAgent
conda create -n nicheagent python=3.10 -y && conda activate nicheagent
pip install -e .            # add ".[test]" to run the tests
```

The LLM reviewer runs through [Ollama](https://ollama.com). It is only needed for the full method:

```bash
ollama pull qwen2.5:14b-instruct    # the reviewer used in the paper
ollama serve                        # if it is not already running
```

## Quick start (about 1 minute, no GPU)

```bash
bash examples/run_toy_example.sh
```

This makes a small synthetic cortex section, builds NicheCards from a separate reference
section, annotates the target with each reviewer mode, and prints the metrics. The LLM step
runs in `--dry-run` mode, so it writes the prompts to `examples/toy/llm_dry_run/prompts.txt`
without calling a model.

## Run on your own data

Input is an AnnData file (`.h5ad`) with expression in `X` (raw counts or log-normalized) and
coordinates in `obsm["spatial"]`. The datasets in the paper come from
[SDMBench](https://figshare.com/projects/SDMBench/163942).

**1. Build NicheCards from a reference dataset.** Use a subject, slice or replicate that you
will *not* evaluate on.

```bash
nicheagent build-cards \
  --reference data/visium/reference_section.h5ad \
  --region-col layer_guess \
  --regions nicheagent/resources/ontology/cortex_regions.json \
  --out nichecards/visium_cortex.json
```

`--regions` is optional. It fixes the label set and adds aliases and curated markers. Without
it, the region names of the reference become the label set. `--celltype-col` and `--depth-col`
add the short summaries (`ie`, `astro`, `oligo`, `myelin`, `depth`) that the LLM sees for each card.

**2. Annotate the target dataset.** This step reads no label column.

```bash
nicheagent annotate \
  --h5ad data/visium/target_section.h5ad \
  --cards nichecards/visium_cortex.json \
  --config configs/visium.yaml \
  --out-dir outputs/visium_target
```

In the paper, the escalation threshold tau is the 20th percentile of the margin pooled over
all sections of a platform. Compute it once (no labels are read) and pass it to `annotate`:

```bash
nicheagent threshold --h5ad data/visium/section_*.h5ad \
  --cards nichecards/visium_cortex.json --config configs/visium.yaml
nicheagent annotate ... --tau <value printed above>
```

Without `--tau`, the 20th percentile of the section itself is used, so exactly 20% of its
units are reviewed. With a pooled tau, the share in one section can be a little higher or lower.

Use `--reviewer reranker` for the non-LLM baseline, `--reviewer none` for prototypes plus
context only, and `--dry-run` to see the prompts without calling the model.

**3. Evaluate.** Ground truth is used only here.

```bash
nicheagent evaluate \
  --h5ad data/visium/target_section.h5ad \
  --pred outputs/visium_target/predictions.csv \
  --truth-col layer_guess
```

It reports NMI, HOM, COM, ARI, ACC, MF1, BACC and ASW for the RB-only, refined and final labels.
If the ground-truth names differ from the card names, pass `--label-map map.json`
(for example `{"L2/3": "Layer2/3"}`). Use `--align hungarian` only for methods that output
anonymous clusters.

### Outputs

| File | Content |
|---|---|
| `predictions.csv` | per unit: `rb_label` (nearest prototype), `refined_label`, `margin`, `escalated`, `reviewed_label`, `final_label` (after smoothing), `local_markers` |
| `summary.json` | radius, threshold tau, share of escalated units, reviewer counts, full config |
| `llm_cache.jsonl` | cached LLM replies, so a rerun gives the same answers without new calls |
| `prompts.txt` | the prompts (only with `--dry-run`) |

## Method and settings

| Step | Paper | Code | Default |
|---|---|---|---|
| Spatial graph, radius rho, 2-hop neighbors | Sec. 2.2 | `graph.py` | MERFISH 150, STARmap 700, Visium 400 um (`radius: auto` uses 4 x median nearest-neighbor distance) |
| NicheCards (mu_r, M_r, A_r) | Sec. 2.4 | `nichecards.py` | built from a reference dataset |
| Local markers LM_i | Sec. 2.5 | `markers.py` | k = 30 |
| Prototype distance d, refined score d', margin gamma | Sec. 2.6 | `scoring.py` | lambda_1 = lambda_2 = 1 |
| Escalation threshold tau | Sec. 2.7 | `scoring.py`, `pipeline.py` | 20th percentile of gamma, pooled over a platform's sections (`nicheagent threshold`) |
| Constrained LLM reviewer | Sec. 2.7 | `reviewer.py` | Qwen2.5-14B-Instruct, temperature 0, top-3 candidate cards |
| Non-LLM reranker | Sec. 2.7 | `reranker.py` | fixed weights 0.4 / 0.3 / 0.3 |
| One round of smoothing | Sec. 2.8 | `smoothing.py` | majority over 1-hop neighbors, ties keep the label |
| Metrics | Appendix | `metrics.py` | |

All settings live in `configs/*.yaml`. Only the radius differs between platforms.

**What the reviewer sees.** For each escalated unit the prompt lists the top-3 candidate cards
(candidate 1 is the rule-based proposal), the allowed labels, the shares of neighbor region
labels from the nearest-prototype step, and the local marker genes. The reply must be JSON
`{"label": ...}`. It is mapped back to a region name through the card aliases and checked
against the marker rules in `nicheagent/resources/ontology/marker_rules.json`. If any check
fails, the unit keeps its rule-based label.

## Repository layout

```
NicheAgent/
├── configs/                  settings per platform (merfish, starmap, visium)
├── nicheagent/
│   ├── cli.py                `nicheagent build-cards | threshold | annotate | evaluate`
│   ├── pipeline.py           end-to-end annotation
│   ├── data.py               reading h5ad files, normalization
│   ├── graph.py              radius graph and 2-hop neighbors
│   ├── markers.py            local marker genes
│   ├── nichecards.py         NicheCard format and building cards from a reference
│   ├── scoring.py            prototype distance, refined score, margin, threshold
│   ├── reviewer.py           prompt, LLM client, parsing, marker rules
│   ├── reranker.py           non-LLM reranker baseline
│   ├── smoothing.py          spatial smoothing
│   ├── metrics.py            evaluation metrics
│   └── resources/
│       ├── prompts/          reviewer prompt, system prompt, other templates in variants/
│       ├── schemas/          JSON schema of the LLM output and of the marker rules
│       └── ontology/         cortex region list with aliases, marker rules
├── examples/                 synthetic data and a one-command demo
└── tests/
```

## Notes

- This is a cleaned reference implementation of the method in the paper. The defaults follow
  the paper, but it is not the exact set of scripts behind every table, so numbers can differ a little.
- The prompt templates, schemas and marker rules are also archived on Zenodo:
  [10.5281/zenodo.18159937](https://zenodo.org/records/18159937).
- Training-based parts of our research code (for example learned acceptors) are not included.
  They are not part of the method in the paper.

## Citation

```bibtex
@inproceedings{dip2027nicheagent,
  title     = {Constrained Language-Guided Refinement for Zero-Shot Spatial Annotation},
  author    = {Dip, Sajib Acharjee and Zhang, Liqing},
  booktitle = {Proceedings of the 2027 Conference of the European Chapter of the Association for Computational Linguistics (EACL)},
  year      = {2027}
}
```

## License

MIT. See [LICENSE](LICENSE).
