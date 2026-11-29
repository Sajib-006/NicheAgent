"""Constrained LLM reviewer for low-confidence cells (paper Section 2.7, Algorithm 3).

For each escalated cell the prompt holds the top-K candidate NicheCards (candidate 1 is the
rule-based proposal r*), the allowed label set, the neighbor region frequencies (from
RB-only predictions) and the local marker genes LM_i. The reply is parsed as strict JSON
{"label": ...}, mapped back to a canonical region with the alias sets A_r, and checked
against the marker rules. Any reply that fails a step keeps the rule-based label, so the
reviewer can never add a label outside the ontology.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from importlib import resources
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import requests


def _resource(*parts: str) -> str:
    return resources.files("nicheagent").joinpath("resources", *parts).read_text()


PROMPT_TEMPLATE = _resource("prompts", "reviewer.txt")
SYSTEM_PROMPT = _resource("prompts", "system.txt").strip()
LABEL_SCHEMA = json.loads(_resource("schemas", "label_output.schema.json"))
DEFAULT_RULES = json.loads(_resource("ontology", "marker_rules.json"))


# ---------------------------------------------------------------- prompt
def _fmt_attrs(attrs: Dict[str, float]) -> str:
    return ", ".join(f"{k}={v:.2f}" for k, v in attrs.items())


def render_prompt(cell_id: str, allowed: Sequence[str], candidates: Sequence[Tuple[str, Dict]],
                  neighbor_types: Sequence[Tuple[str, float]], markers: Sequence[str]) -> str:
    cand_lines = []
    for j, (name, attrs) in enumerate(candidates, 1):
        a = _fmt_attrs(attrs)
        cand_lines.append(f"{j}) {name}: {a}" if a else f"{j}) {name}")
    nb = ", ".join(f"{t}({p:.2f})" for t, p in neighbor_types) or "none"
    return PROMPT_TEMPLATE.format(allowed=", ".join(allowed), candidates="\n".join(cand_lines),
                                  cell_id=cell_id, neighbor_types=nb,
                                  marker_genes=", ".join(markers))


# ---------------------------------------------------------------- parsing
def _norm(s: str) -> str:
    return re.sub(r"[\s_\-\.\"'`]", "", str(s)).lower()


class LabelCleaner:
    """Map a free-text label to a canonical region name using names and aliases."""

    def __init__(self, names: Sequence[str], aliases: Sequence[Sequence[str]]):
        self.lookup = {}
        for name, al in zip(names, aliases):
            for key in [name, *al]:
                self.lookup.setdefault(_norm(key), name)

    def __call__(self, text: Optional[str]) -> Optional[str]:
        if text is None:
            return None
        return self.lookup.get(_norm(text))


def parse_label(reply: Optional[str]) -> Optional[str]:
    """Strict JSON first, then a {"label": "..."} pattern, then the bare reply."""
    if not reply:
        return None
    reply = reply.strip()
    try:
        obj = json.loads(reply)
        if isinstance(obj, dict) and isinstance(obj.get("label"), str):
            return obj["label"]
    except json.JSONDecodeError:
        pass
    m = re.search(r'"label"\s*:\s*"([^"]+)"', reply)
    if m:
        return m.group(1)
    first = reply.splitlines()[0].strip()
    return first if len(first) <= 40 else None


def passes_marker_rules(label: str, local_markers: Iterable[str], panel: Iterable[str],
                        rules: Dict[str, dict]) -> bool:
    """require_any: at least one required gene is in LM_i (checked only if the panel has one).
    forbid_any: no forbidden gene is in LM_i."""
    rule = rules.get(label)
    if not rule:
        return True
    lm, panel = set(local_markers), set(panel)
    req = [g for g in rule.get("require_any", []) if g in panel]
    if req and not (lm & set(req)):
        return False
    return not (lm & set(rule.get("forbid_any", [])))


# ---------------------------------------------------------------- clients
class OllamaClient:
    """Local Ollama model with deterministic decoding and schema-constrained output."""

    def __init__(self, model: str = "qwen2.5:14b-instruct", url: str = "http://localhost:11434",
                 temperature: float = 0.0, seed: int = 0, timeout: float = 120.0,
                 retries: int = 3, cache_path: Optional[str] = None):
        self.model, self.url, self.temperature, self.seed = model, url.rstrip("/"), temperature, seed
        self.timeout, self.retries = timeout, retries
        self.cache_path = cache_path
        self.cache = {}
        if cache_path and os.path.exists(cache_path):
            with open(cache_path) as f:
                for line in f:
                    rec = json.loads(line)
                    self.cache[rec["key"]] = rec["reply"]

    def _key(self, system: str, prompt: str) -> str:
        return hashlib.sha256(f"{self.model}|{self.temperature}|{system}|{prompt}".encode()).hexdigest()

    def generate(self, prompt: str, system: str = SYSTEM_PROMPT) -> Optional[str]:
        key = self._key(system, prompt)
        if key in self.cache:
            return self.cache[key]
        body = {"model": self.model, "system": system, "prompt": prompt, "stream": False,
                "format": LABEL_SCHEMA, "options": {"temperature": self.temperature, "seed": self.seed}}
        reply = None
        for attempt in range(self.retries):
            try:
                r = requests.post(f"{self.url}/api/generate", json=body, timeout=self.timeout)
                r.raise_for_status()
                reply = r.json().get("response", "")
                break
            except requests.RequestException:
                time.sleep(2 * (attempt + 1))
        if reply is not None:
            self.cache[key] = reply
            if self.cache_path:
                with open(self.cache_path, "a") as f:
                    f.write(json.dumps({"key": key, "reply": reply}) + "\n")
        return reply


class DryRunClient:
    """Writes prompts to a file and returns no reply (cells keep the rule-based label)."""

    def __init__(self, path: Optional[str] = None):
        self.path, self.prompts = path, []

    def generate(self, prompt: str, system: str = SYSTEM_PROMPT) -> Optional[str]:
        self.prompts.append(prompt)
        if self.path:
            with open(self.path, "a") as f:
                f.write(prompt.rstrip() + "\n\n---\n\n")
        return None


# ---------------------------------------------------------------- review loop
def review(cells: Sequence[int], cell_ids: Sequence[str], proposals: Sequence[int],
           candidates, names: List[str], aliases: List[List[str]], attributes: List[Dict],
           neighbor_types: List[List[Tuple[str, float]]], local_markers: List[List[str]],
           panel: Sequence[str], client, rules: Optional[Dict] = None,
           use_rules: bool = True) -> Tuple[List[int], Dict[str, int]]:
    """Return the reviewed region index per escalated cell and simple counts."""
    rules = DEFAULT_RULES if rules is None else rules
    clean = LabelCleaner(names, aliases)
    display = names  # canonical names go in the prompt; aliases are used for parsing
    idx_of = {n: i for i, n in enumerate(names)}
    stats = {"queried": 0, "no_reply": 0, "invalid_label": 0, "rule_rejected": 0, "changed": 0}
    out = []
    for c, i in enumerate(cells):
        cand = [(display[r], attributes[r]) for r in candidates[c]]
        nb = [(display[idx_of[t]], p) for t, p in neighbor_types[c]]
        prompt = render_prompt(str(cell_ids[i]), display, cand, nb, local_markers[i])
        reply = client.generate(prompt)
        stats["queried"] += 1
        label = clean(parse_label(reply))
        choice = proposals[c]
        if reply is None:
            stats["no_reply"] += 1
        elif label is None:
            stats["invalid_label"] += 1
        elif use_rules and not passes_marker_rules(label, local_markers[i], panel, rules):
            stats["rule_rejected"] += 1
        else:
            choice = idx_of[label]
        stats["changed"] += int(choice != proposals[c])
        out.append(choice)
    return out, stats
