#!/usr/bin/env bash
# End-to-end run on synthetic data. Takes under a minute and needs no GPU.
# The LLM step runs in dry-run mode (prompts are written, the model is not called).
set -euo pipefail
OUT=examples/toy

python examples/make_toy_data.py --out-dir "$OUT"

# 1) Build NicheCards from the reference section only.
nicheagent build-cards \
  --reference "$OUT/reference.h5ad" --region-col region \
  --regions nicheagent/resources/ontology/cortex_regions.json \
  --celltype-col cell_type --depth-col depth \
  --out "$OUT/nichecards.json"

# 2) Annotate the target section (no labels are read).
nicheagent annotate --h5ad "$OUT/target.h5ad" --cards "$OUT/nichecards.json" \
  --radius 50 --reviewer none --out-dir "$OUT/rb"
nicheagent annotate --h5ad "$OUT/target.h5ad" --cards "$OUT/nichecards.json" \
  --radius 50 --reviewer reranker --out-dir "$OUT/reranker"
nicheagent annotate --h5ad "$OUT/target.h5ad" --cards "$OUT/nichecards.json" \
  --radius 50 --reviewer llm --dry-run --out-dir "$OUT/llm_dry_run"

# 3) Score against the target labels.
for run in rb reranker; do
  echo "== $run"
  nicheagent evaluate --h5ad "$OUT/target.h5ad" --pred "$OUT/$run/predictions.csv" --truth-col region
done
echo "Example prompts: $OUT/llm_dry_run/prompts.txt"
