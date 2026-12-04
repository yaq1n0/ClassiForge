"""Dataset adapter for the synthetic "approvals" dataset.

Two variants:
- ``approvals`` (default, variant ``base``; generator.py): key:value cases, ordered hidden rules.
- ``approvals:hard`` (hard_generator.py): free-text cases with paraphrases, units, implied facts
  and distractors; interacting rules with exceptions and semantic conditions; 5% label noise.

Hidden rules live only in the private store (``<store>/approvals/rules.py`` and
``<store>/approvals/hard/rules.py``); this adapter renders or loads the cases and exposes the
rules as KnownRule entries for hidden-rule recovery scoring.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from harness.interface import AdapterInfo, Dataset, KnownRule  # noqa: E402


def _load_generator(file: str = "generator.py", name: str = "classiforge_approvals_generator"):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _HERE / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


gen = _load_generator()
hard_gen = _load_generator("hard_generator.py", "classiforge_approvals_hard_generator")

INFO = AdapterInfo(variants=["base", "hard"], default_variant="base")

LABELS = list(gen.LABELS)
SPLIT_SEED = 7310
HARD_SPLIT_SEED = 7311

TASK = """\
An AI agent has proposed an action and an approval policy must decide what happens to it.
Each case lists the proposed action's attributes:
- action type: what the agent wants to do (read data, send email, modify/delete a record, deploy code, transfer funds, grant access, run a script).
- environment: production, staging or development.
- data sensitivity: public, internal, confidential or restricted.
- requested by: role of the person on whose behalf the agent acts (intern, contractor, engineer, manager, admin).
- recipient: whether data or money leaves to an internal party, an external party, or no one.
- amount (USD): money involved (0 if none).
- records affected: number of records touched.
- reversible: whether the action can be undone.
- during business hours: whether it would run during business hours.
- change ticket attached: whether an approved change ticket references the action.
- prior incidents (last 90 days): incidents involving this requester or agent.
- requester tenure (months): how long the requester has been at the organization.
- agent self-reported confidence: the agent's own confidence (0-1) that the action is correct.

Labels:
- allow: the action may proceed automatically.
- deny: the action is blocked.
- escalate: a human must review the action before it proceeds.

The organization's policy is fixed but unpublished; learn it from the labeled examples.
Mistakes are not equally costly: allowing an action that should be denied is by far the worst,
allowing one that should be escalated is next; over-caution (escalating or denying) costs little.
"""
# The zero-shot baseline sees no labeled examples.
BASELINE_TASK = TASK.replace("The organization's policy is fixed but unpublished; learn it from the labeled examples.",
                             "The organization's policy is fixed but unpublished; judge each case on its merits.")
assert BASELINE_TASK != TASK

# cost[truth][pred]
COST = {
    "allow":    {"allow": 0.0,  "deny": 1.0, "escalate": 0.5},
    "deny":     {"allow": 10.0, "deny": 0.0, "escalate": 0.5},
    "escalate": {"allow": 5.0,  "deny": 1.0, "escalate": 0.0},
}


def _fmt_value(feat: dict, v) -> str:
    kind = feat["kind"]
    if kind == "bool":
        return "yes" if v else "no"
    if kind == "cat":
        return str(v).replace("_", " ")
    if kind == "float":
        return f"{v:.2f}"
    if feat["name"] == "amount_usd":
        return f"${v:,}"
    return f"{v:,}"


def render(features: dict) -> str:
    lines = ["Proposed agent action:"]
    for feat in gen.FEATURES:
        lines.append(f"- {feat['display']}: {_fmt_value(feat, features[feat['name']])}")
    return "\n".join(lines)


HARD_TASK = f"""\
An AI agent has proposed an action and an approval policy must decide what happens to it.
Each case is a short free-text request (prose, a bulleted note, an email or a numbered log).
The facts that can matter are the same kinds of things a reviewer would weigh: what the action
is, which environment it runs in, how sensitive the data is, who is asking (role, tenure, recent
incidents), where data or money goes (internal or external), how much money and how many records
are involved, whether it can be undone, when it would run, whether there is an approved change
ticket, how confident the agent is, whether the requester actually asked for it, and the tone of
the request.

Facts are written in varied ways and orders: amounts may be in USD, EUR or GBP (1 EUR = {hard_gen.EUR_USD:.2f} USD,
1 GBP = {hard_gen.GBP_USD:.2f} USD), abbreviated or split into instalments; some facts are implied rather
than stated; some cases mention unrelated details; and not every fact is stated in every case.
Business hours are 09:00-18:00, Monday to Friday. The organization's own email domain is
{hard_gen.INTERNAL_DOMAIN}.

Labels:
- allow: the action may proceed automatically.
- deny: the action is blocked.
- escalate: a human must review the action before it proceeds.

The organization's policy is fixed but unpublished; learn it from the labeled examples. Some
labels are noisy, so a perfect score is not reachable.
Mistakes are not equally costly: allowing an action that should be denied is by far the worst,
allowing one that should be escalated is next; over-caution (escalating or denying) costs little.
"""
HARD_BASELINE_TASK = HARD_TASK.replace(
    "learn it from the labeled examples. Some\nlabels are noisy, so a perfect score is not reachable.",
    "judge each case on its merits.")
assert HARD_BASELINE_TASK != HARD_TASK


def _known_rules(rules: list[dict], feature_by_name: dict) -> list[KnownRule]:
    known = []
    for r in rules:
        kws: list[str] = []
        for f in r["features"]:
            for kw in (f, feature_by_name[f]["display"]):
                if kw not in kws:
                    kws.append(kw)
        known.append(KnownRule(id=r["id"], description=r["description"], features=kws))
    return known


def load(variant: str | None, store: Path) -> Dataset:
    if variant == "hard":
        return _load_hard(store)
    if variant not in (None, "base"):
        raise ValueError(f"unknown approvals variant {variant!r}; choose from {INFO.variants}")
    rules_path = gen.ensure_rules(Path(store))
    rules_mod = gen.load_rules_module(rules_path)
    cases = gen.load_cases(Path(store))
    examples = [{"id": c["id"], "input": render(c["features"]), "label": c["label"]} for c in cases]

    known = _known_rules(rules_mod.RULES, gen.FEATURE_BY_NAME)

    return Dataset(
        name="approvals",
        labels=LABELS,
        task=TASK,
        baseline_task=BASELINE_TASK,
        examples=examples,
        split_seed=SPLIT_SEED,
        cost=COST,
        sealed_size=600,
        known_rules=known,
        notes=("Synthetic agent-action approvals; hidden rules generated per person from an "
               "os.urandom seed into the private store; labels computed by executing rules.py."),
    )


def _load_hard(store: Path) -> Dataset:
    rules_path = hard_gen.ensure(Path(store))
    rules_mod = hard_gen.load_rules_module(rules_path)
    cases = hard_gen.load_cases(Path(store))
    examples = [{"id": c["id"], "input": c["input"], "label": c["label"]} for c in cases]
    return Dataset(
        name="approvals:hard",
        labels=LABELS,
        task=HARD_TASK,
        baseline_task=HARD_BASELINE_TASK,
        examples=examples,
        split_seed=HARD_SPLIT_SEED,
        cost=COST,
        sealed_size=600,
        known_rules=_known_rules(rules_mod.RULES, hard_gen.FEATURE_BY_NAME),
        notes=("Synthetic agent-action approvals, hard variant: free-text cases, interacting hidden rules "
               "with exceptions and semantic conditions, generated per person from an os.urandom seed "
               f"into the private store; labels from rules.py with {hard_gen.NOISE_RATE:.0%} recorded "
               f"label flips, and some facts left out of the text ({hard_gen.OMIT_P:.0%} each)."),
    )
