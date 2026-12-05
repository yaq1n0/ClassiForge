"""The two contracts everything else plugs into.

1. Classifier: a folder whose ``classify.py`` exposes ``classify(case: dict) -> str``.
   ``case = {"id": str, "input": str}``; the return value is one of the dataset's labels.

2. Dataset adapter: ``data/<name>/adapter.py`` exposing ``load(variant, store) -> Dataset``.
   Adding a dataset means adding one adapter; no harness changes.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

CLASSIFY_STUB = '''"""Classifier entry point. The harness calls classify(case) once per decision.

case = {"id": str, "input": str}. Return exactly one of the labels listed in TASK.md.
Runtime model calls must go through meter_client (see TASK.md); nothing else may call a model.
"""


def classify(case: dict) -> str:
    raise NotImplementedError
'''


class Classifier(Protocol):
    def __call__(self, case: dict) -> str: ...


@dataclass
class KnownRule:
    """A ground-truth rule of a synthetic dataset, for hidden-rule recovery.

    ``features`` are keywords; a rule counts as recovered when a classifier's code or
    decision-API questions mention at least half of them (see harness/recovery.py).
    """

    id: str
    description: str
    features: list[str]


@dataclass
class Dataset:
    name: str                          # e.g. "hypobench:election_hard"
    labels: list[str]
    task: str                          # task description shown to the agent (and the baseline, unless baseline_task)
    examples: list[dict]               # [{"id", "input", "label"}], input already rendered to text
    split_seed: int
    cost: dict[str, dict[str, float]] | None = None   # cost[truth][pred]; None = 0/1 symmetric
    sealed_size: int = 600
    val_fraction: float = 0.25         # of the non-sealed remainder
    known_rules: list[KnownRule] | None = None
    notes: str = ""                    # provenance, shown in results metadata
    baseline_task: str | None = None   # task text for the zero-shot baseline, which sees no examples

    def zero_shot_task(self) -> str:
        return self.baseline_task or self.task

    def cost_matrix(self) -> dict[str, dict[str, float]]:
        if self.cost is not None:
            return self.cost
        return {t: {p: (0.0 if t == p else 1.0) for p in self.labels} for t in self.labels}


@dataclass
class AdapterInfo:
    """Optional module-level ``INFO`` in an adapter, listing variants for ``--data name:variant``."""

    variants: list[str] = field(default_factory=list)
    default_variant: str | None = None


LoadFn = Callable[[str | None, Path], Dataset]
