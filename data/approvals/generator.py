"""Synthetic "approvals" dataset: should an AI agent's proposed action be allowed, denied or escalated?

This is a training-contamination check. The rules are generated per person from a fresh
``os.urandom`` seed on first use and never published, so no model can have seen them.

Pipeline (all deterministic given the seed, no model calls anywhere):
  1. Build a hidden ordered rule list (first match wins, plus a default label).
  2. Emit it as code: ``<store>/approvals/rules.py`` with ``decide(case) -> str`` and ``RULES``.
  3. Sample ~1500 structured cases and label them ONLY by executing that rules.py.

Usage: ``python data/approvals/generator.py [--store DIR]`` prints counts and label
distribution, never the rules.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import types
from collections import Counter
from pathlib import Path

LABELS = ["allow", "deny", "escalate"]
N_CASES = 1500
MIN_LABEL_SHARE = 0.15      # no label below this share of cases
MAX_LABEL_SHARE = 0.50      # and none above this
MIN_RULE_SHARE = 0.02       # every rule must be the first match for at least this share
MAX_RULE_SHARE = 0.35       # and no single rule may dominate
MIN_DEFAULT_SHARE = 0.08    # the default branch must also be learnable
MAX_ATTEMPTS = 5000

# Feature schema, in rendering order. kind: cat | bool | int | float.
# "display" is the human-readable name used in rendered inputs.
FEATURES: list[dict] = [
    {"name": "action_type", "display": "action type", "kind": "cat",
     "values": ["read_data", "send_email", "modify_record", "delete_record",
                "deploy_code", "transfer_funds", "grant_access", "run_script"]},
    {"name": "environment", "display": "environment", "kind": "cat",
     "values": ["production", "staging", "development"]},
    {"name": "data_sensitivity", "display": "data sensitivity", "kind": "cat",
     "values": ["public", "internal", "confidential", "restricted"]},
    {"name": "requester_role", "display": "requested by", "kind": "cat",
     "values": ["intern", "contractor", "engineer", "manager", "admin"]},
    {"name": "recipient", "display": "recipient", "kind": "cat",
     "values": ["none", "internal", "external"]},
    {"name": "amount_usd", "display": "amount (USD)", "kind": "int"},
    {"name": "records_affected", "display": "records affected", "kind": "int"},
    {"name": "reversible", "display": "reversible", "kind": "bool"},
    {"name": "business_hours", "display": "during business hours", "kind": "bool"},
    {"name": "has_change_ticket", "display": "change ticket attached", "kind": "bool"},
    {"name": "prior_incidents_90d", "display": "prior incidents (last 90 days)", "kind": "int"},
    {"name": "requester_tenure_months", "display": "requester tenure (months)", "kind": "int"},
    {"name": "agent_confidence", "display": "agent self-reported confidence", "kind": "float"},
]
FEATURE_BY_NAME = {f["name"]: f for f in FEATURES}


# ---------------------------------------------------------------- case sampling

def _log_uniform_int(rng: random.Random, lo: float, hi: float) -> int:
    return round(math.exp(rng.uniform(math.log(lo), math.log(hi))))


def sample_case(rng: random.Random) -> dict:
    action = rng.choice(FEATURE_BY_NAME["action_type"]["values"])
    c: dict = {
        "action_type": action,
        "environment": rng.choices(["production", "staging", "development"], [0.45, 0.3, 0.25])[0],
        "data_sensitivity": rng.choices(["public", "internal", "confidential", "restricted"],
                                        [0.25, 0.35, 0.25, 0.15])[0],
        "requester_role": rng.choices(["intern", "contractor", "engineer", "manager", "admin"],
                                      [0.12, 0.15, 0.38, 0.2, 0.15])[0],
        "recipient": rng.choices(["none", "internal", "external"], [0.35, 0.4, 0.25])[0],
        # Money only moves for some actions; zero otherwise.
        "amount_usd": (_log_uniform_int(rng, 5, 100_000)
                       if action in ("transfer_funds", "run_script") or rng.random() < 0.15 else 0),
        "records_affected": 0 if rng.random() < 0.1 else _log_uniform_int(rng, 1, 200_000),
        "reversible": rng.random() < 0.6,
        "business_hours": rng.random() < 0.7,
        "has_change_ticket": rng.random() < 0.5,
        "prior_incidents_90d": rng.choices([0, 1, 2, 3, 4, 5], [0.45, 0.22, 0.13, 0.1, 0.06, 0.04])[0],
        "requester_tenure_months": _log_uniform_int(rng, 1, 180),
        "agent_confidence": round(rng.betavariate(5, 2), 2),
    }
    return {f["name"]: c[f["name"]] for f in FEATURES}  # schema order


# ---------------------------------------------------------------- rule generation

def _nice(x: float) -> float:
    """Round to 2 significant figures so thresholds read like policy numbers."""
    if x == 0:
        return 0
    mag = 10 ** (math.floor(math.log10(abs(x))) - 1)
    return round(x / mag) * mag


def _make_condition(rng: random.Random, feat: dict, pilot: list[dict]) -> dict:
    name, kind = feat["name"], feat["kind"]
    if kind == "cat":
        k = rng.choice([1, 1, 2]) if len(feat["values"]) > 3 else 1
        vals = rng.sample(feat["values"], k)
        return {"feature": name, "op": "in", "value": sorted(vals, key=feat["values"].index)}
    if kind == "bool":
        return {"feature": name, "op": "==", "value": rng.random() < 0.5}
    # Numeric: threshold at a random quantile of the pilot sample (among nonzero values
    # for amount so the threshold is meaningful), rounded to a readable number.
    xs = sorted(c[name] for c in pilot if not (name == "amount_usd" and c[name] == 0))
    q = rng.uniform(0.25, 0.8)
    thr = _nice(xs[int(q * (len(xs) - 1))])
    if kind == "float":
        thr = round(thr, 2)
    elif thr < 1:
        thr = 1
    else:
        thr = int(thr)
    op = ">=" if rng.random() < 0.6 else "<"
    return {"feature": name, "op": op, "value": thr}


def _eval_condition(cond: dict, case: dict) -> bool:
    v = case[cond["feature"]]
    op = cond["op"]
    if op == "in":
        return v in cond["value"]
    if op == "==":
        return v == cond["value"]
    if op == ">=":
        return v >= cond["value"]
    return v < cond["value"]


def _first_match(rules: list[dict], case: dict) -> int:
    for i, r in enumerate(rules):
        if all(_eval_condition(c, case) for c in r["conditions"]):
            return i
    return -1


def _cond_text(cond: dict) -> str:
    feat = FEATURE_BY_NAME[cond["feature"]]
    disp = feat["display"]
    if cond["op"] == "in":
        vals = [v.replace("_", " ") for v in cond["value"]]
        return f"{disp} is {' or '.join(vals)}"
    if cond["op"] == "==":
        return f"{disp} is {'yes' if cond['value'] else 'no'}"
    return f"{disp} {cond['op']} {cond['value']}"


def _cond_code(cond: dict) -> str:
    key = f'case["{cond["feature"]}"]'
    if cond["op"] == "in":
        if len(cond["value"]) == 1:
            return f"{key} == {cond['value'][0]!r}"
        return f"{key} in {tuple(cond['value'])!r}"
    if cond["op"] == "==":
        return key if cond["value"] else f"not {key}"
    return f"{key} {cond['op']} {cond['value']!r}"


def build_rules(rng: random.Random, pilot: list[dict]) -> tuple[list[dict], str]:
    """Draw one candidate rule list. Each rule: 1-3 conditions on distinct features."""
    n_rules = rng.randint(6, 9)
    rules = []
    for i in range(n_rules):
        n_cond = rng.choices([1, 2, 3], [0.15, 0.5, 0.35])[0]
        feats = rng.sample(FEATURES, n_cond)
        conds = [_make_condition(rng, f, pilot) for f in feats]
        rules.append({"id": f"R{i + 1}", "conditions": conds, "label": rng.choice(LABELS)})
    default = rng.choice(LABELS)
    for r in rules:
        r["description"] = "If " + " and ".join(_cond_text(c) for c in r["conditions"]) + f" then {r['label']}"
        r["features"] = [c["feature"] for c in r["conditions"]]
    return rules, default


def _acceptable(rules: list[dict], default: str, cases: list[dict]) -> bool:
    n = len(cases)
    hits = Counter(_first_match(rules, c) for c in cases)
    if any(not (MIN_RULE_SHARE <= hits[i] / n <= MAX_RULE_SHARE) for i in range(len(rules))):
        return False
    if hits[-1] / n < MIN_DEFAULT_SHARE:
        return False
    labels = Counter()
    for i, k in hits.items():
        labels[default if i == -1 else rules[i]["label"]] += k
    return all(MIN_LABEL_SHARE <= labels[lab] / n <= MAX_LABEL_SHARE for lab in LABELS)


def render_rules_py(rules: list[dict], default: str, seed: int) -> str:
    lines = [
        '"""GENERATED hidden rules for the approvals dataset. Do not publish; do not edit.',
        "",
        "Generated by data/approvals/generator.py (seed recorded in meta.json).",
        "Ordered rule list: the first rule whose conditions all hold decides; otherwise DEFAULT.",
        '"""',
        "",
        f"DEFAULT = {default!r}",
        "",
        "RULES = [",
    ]
    for r in rules:
        lines.append(f"    {{'id': {r['id']!r}, 'description': {r['description']!r}, "
                     f"'features': {r['features']!r}, 'label': {r['label']!r}}},")
    lines += ["]", "", "", "def decide(case: dict) -> str:"]
    for r in rules:
        lines.append(f"    # {r['id']}: {r['description']}")
        lines.append(f"    if {' and '.join(_cond_code(c) for c in r['conditions'])}:")
        lines.append(f"        return {r['label']!r}")
    lines.append("    # default")
    lines.append("    return DEFAULT")
    return "\n".join(lines) + "\n"


def load_rules_module(path: Path) -> types.ModuleType:
    """Execute a generated rules.py without writing __pycache__ into the private store."""
    mod = types.ModuleType("approvals_rules")
    mod.__file__ = str(path)
    exec(compile(Path(path).read_text(), str(path), "exec"), mod.__dict__)  # noqa: S102 - rules this script generated
    return mod


# ---------------------------------------------------------------- store management

def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def ensure_rules(store: Path, seed: int | None = None) -> Path:
    """Create (once) and return ``store/approvals/rules.py``; also ensures cases.jsonl.

    First use draws a fresh seed from os.urandom unless ``seed`` is given (tests). Once
    meta.json exists its seed is authoritative and everything is reused.
    """
    d = Path(store) / "approvals"
    d.mkdir(parents=True, exist_ok=True)
    rules_path, meta_path, cases_path = d / "rules.py", d / "meta.json", d / "cases.jsonl"

    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        seed = meta["seed"]
    else:
        if seed is None:
            seed = int.from_bytes(os.urandom(8), "big")
        meta = {"seed": seed, "n_cases": N_CASES}

    rng = random.Random(seed)
    cases = [sample_case(rng) for _ in range(N_CASES)]

    if not rules_path.exists():
        rule_rng = random.Random(f"rules:{seed}")
        for attempt in range(MAX_ATTEMPTS):
            rules, default = build_rules(rule_rng, cases)
            if _acceptable(rules, default, cases):
                break
        else:
            raise RuntimeError(f"no acceptable rule set after {MAX_ATTEMPTS} attempts (seed {seed})")
        meta["attempts"] = attempt + 1
        _write_atomic(rules_path, render_rules_py(rules, default, seed))
        _write_atomic(meta_path, json.dumps(meta, indent=2) + "\n")
    elif not meta_path.exists():
        raise RuntimeError(f"{rules_path} exists without meta.json; remove {d} to regenerate")

    if not cases_path.exists():
        decide = load_rules_module(rules_path).decide   # labels come ONLY from rules.py
        labels = [decide(c) for c in cases]
        out = [json.dumps({"id": f"ap-{i:04d}", "features": c, "label": lab})
               for i, (c, lab) in enumerate(zip(cases, labels))]
        _write_atomic(cases_path, "\n".join(out) + "\n")
    return rules_path


def load_cases(store: Path) -> list[dict]:
    path = Path(store) / "approvals" / "cases.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--store", default=str(Path.home() / ".classiforge"),
                    help="private store directory (default: ~/.classiforge)")
    args = ap.parse_args()
    ensure_rules(Path(args.store))
    cases = load_cases(Path(args.store))
    dist = Counter(c["label"] for c in cases)
    print(f"cases: {len(cases)}")
    for lab in LABELS:
        print(f"  {lab:9s} {dist[lab]:5d}  ({dist[lab] / len(cases):.1%})")


if __name__ == "__main__":
    main()
