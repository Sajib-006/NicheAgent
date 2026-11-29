import json
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "examples"))

from make_toy_data import make_section  # noqa: E402

from nicheagent import Config, annotate, build_library  # noqa: E402
from nicheagent.metrics import evaluate  # noqa: E402
from nicheagent.nichecards import NicheCardLibrary, load_region_ontology  # noqa: E402
from nicheagent.reviewer import LabelCleaner, parse_label, passes_marker_rules  # noqa: E402

REGIONS = os.path.join(ROOT, "nicheagent", "resources", "ontology", "cortex_regions.json")


@pytest.fixture(scope="module")
def toy():
    ref = make_section(1500, seed=1, wobble=0.0)
    tgt = make_section(1500, seed=2, wobble=0.03)
    lib = build_library(ref, "region", regions=load_region_ontology(REGIONS),
                        celltype_col="cell_type", depth_col="depth")
    return ref, tgt, lib


class EchoFirstCandidate:
    """Fake LLM: answers with the first candidate as JSON."""

    def __init__(self):
        self.n = 0

    def generate(self, prompt, system=None):
        self.n += 1
        line = [ln for ln in prompt.splitlines() if ln.startswith("1) ")][0]
        return json.dumps({"label": line[3:].split(":")[0]})


def test_library_roundtrip(toy, tmp_path):
    _, _, lib = toy
    assert set(lib.names) == {"Layer1", "Layer2/3", "Layer4", "Layer5", "Layer6", "WM"}
    path = tmp_path / "cards.json"
    lib.save(str(path))
    again = NicheCardLibrary.load(str(path))
    assert again.names == lib.names and again.genes == lib.genes


@pytest.mark.parametrize("reviewer", ["none", "reranker", "llm"])
def test_annotate_runs_without_labels(toy, reviewer):
    _, tgt, lib = toy
    unlabeled = tgt.copy()
    del unlabeled.obs["region"], unlabeled.obs["cell_type"], unlabeled.obs["depth"]
    cfg = Config(radius=50, reviewer=reviewer)
    client = EchoFirstCandidate() if reviewer == "llm" else None
    table, summary = annotate(unlabeled, lib, cfg, client=client)
    assert set(table["final_label"]) <= set(lib.names)
    assert abs(summary["frac_escalated"] - 0.2) < 0.05
    ari = evaluate(tgt.obs["region"].to_numpy(), table["final_label"].to_numpy())["ARI"]
    assert ari > 0.5
    if reviewer == "llm":
        assert client.n == summary["n_escalated"]


def test_pooled_threshold(toy):
    from nicheagent.pipeline import pooled_threshold
    ref, tgt, lib = toy
    cfg = Config(radius=50, reviewer="none")
    tau = pooled_threshold([tgt, make_section(1500, seed=3, wobble=0.06)], lib, cfg)
    cfg.tau = tau
    _, summary = annotate(tgt, lib, cfg)
    assert summary["tau"] == tau and 0.0 < summary["frac_escalated"] < 1.0


def test_parsing_and_rules():
    clean = LabelCleaner(["Layer2/3", "WM"], [["L2/3", "Layer 2/3"], ["White matter"]])
    assert clean(parse_label('{"label": "L2/3"}')) == "Layer2/3"
    assert clean(parse_label("white matter")) == "WM"
    assert clean(parse_label('{"label": "Layer9"}')) is None
    rules = {"Layer1": {"require_any": ["Reln"], "forbid_any": ["Mbp"]}}
    assert passes_marker_rules("Layer1", ["Reln"], ["Reln", "Mbp"], rules)
    assert not passes_marker_rules("Layer1", ["Reln", "Mbp"], ["Reln", "Mbp"], rules)
    assert not passes_marker_rules("Layer1", ["Gad1"], ["Reln", "Gad1"], rules)


def test_cli_help():
    out = subprocess.run([sys.executable, "-m", "nicheagent", "--help"], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0 and "annotate" in out.stdout
