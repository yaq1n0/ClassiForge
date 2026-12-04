"""Metrics: expected error cost per 1,000 decisions, balanced accuracy, accuracy."""
from __future__ import annotations

INVALID = "__invalid__"


def score(truth: list[str], pred: list[str], labels: list[str], cost: dict[str, dict[str, float]]) -> dict:
    """An invalid prediction (not a label, or an exception) costs the worst entry in its truth row."""
    n = len(truth)
    if n == 0:
        return {"n": 0}
    conf = {t: {p: 0 for p in labels + [INVALID]} for t in labels}
    total_cost = 0.0
    for t, p in zip(truth, pred):
        p = p if p in labels else INVALID
        conf[t][p] += 1
        total_cost += max(cost[t].values()) if p == INVALID else cost[t][p]
    recalls = [conf[t][t] / sum(conf[t].values()) for t in labels if sum(conf[t].values())]
    return {
        "n": n,
        "accuracy": sum(conf[t][t] for t in labels) / n,
        "balanced_accuracy": sum(recalls) / len(recalls) if recalls else 0.0,
        "error_cost_per_1k": 1000 * total_cost / n,
        "invalid": sum(conf[t][INVALID] for t in labels),
        "confusion": conf,
    }
