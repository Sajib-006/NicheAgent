"""Run settings. Defaults follow the paper; only the radius differs between platforms."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Optional, Union

import yaml


@dataclass
class LLMConfig:
    model: str = "qwen2.5:14b-instruct"
    url: str = "http://localhost:11434"
    temperature: float = 0.0
    seed: int = 0
    timeout: float = 120.0


@dataclass
class Config:
    # spatial graph
    radius: Union[float, str] = "auto"   # um, or "auto" for rho = c * median NN distance
    radius_c: float = 4.0
    radius_round: float = 50.0
    spatial_key: str = "spatial"
    # local markers
    k_markers: int = 30                  # |LM_i|
    max_marker_genes: int = 3000         # marker search uses the most variable genes if the panel is larger
    # prototype scoring
    lambda_marker: float = 1.0           # lambda_1 in d'_ir
    lambda_neighbor: float = 1.0         # lambda_2 in d'_ir
    top_k_cards: int = 3                 # candidates shown to the reviewer
    # escalation and review
    tau_quantile: float = 0.2            # tau = 20th percentile of the margin
    tau: Optional[float] = None          # fixed tau (e.g. from `nicheagent threshold`); None = this section only
    reviewer: str = "llm"                # "llm", "reranker" or "none"
    use_marker_rules: bool = True
    reranker_weights: dict = field(default_factory=lambda: {"proto": 0.4, "marker": 0.3, "neighbor": 0.3})
    llm: LLMConfig = field(default_factory=LLMConfig)
    # smoothing
    smoothing: bool = True
    layer: Optional[str] = None

    @classmethod
    def from_yaml(cls, path: Optional[str], **overrides) -> "Config":
        raw = {}
        if path:
            with open(path) as f:
                raw = yaml.safe_load(f) or {}
        raw.update({k: v for k, v in overrides.items() if v is not None})
        llm = LLMConfig(**raw.pop("llm", {}))
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(llm=llm, **raw)

    def to_dict(self) -> dict:
        return asdict(self)
