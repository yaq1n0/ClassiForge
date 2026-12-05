"""Harder synthetic approvals variant (``--data approvals:hard``).

Same question as generator.py (should an AI agent's proposed action be allowed, denied or
escalated?) and the same contamination guarantee (hidden rules drawn per person from an
``os.urandom`` seed into the private store, never published), but built to separate methods:

- Hidden rules interact: an ordered list (first match wins) of two-condition rules mixing numeric
  thresholds, categorical facts and *semantic* facts (the requester's intent, whether the action
  was explicitly asked for, the agent's hedged confidence), plus exceptions that sit in front of
  a rule and override it under one extra condition.
- Cases are free text, not key:value tables: many templates and phrasings, facts in varying order
  and units (USD/EUR/GBP, "12.3k", instalments, weeks/months/years, 12h/24h clocks), facts implied
  rather than stated (data sensitivity from what the data is, internal vs external from an email
  domain, business hours from a weekday and time), negations, and distractor sentences that reuse
  the same keywords about something else.
- Irreducible noise: a fixed share of labels is flipped (NOISE_RATE), and some facts are left out
  of the text (OMIT_P), so no method can reach 100%.

Everything is deterministic given the seed; no model calls anywhere. Labels come ONLY from
executing the generated ``<store>/approvals/hard/rules.py`` (then the recorded noise flips).

Usage: ``python data/approvals/hard_generator.py [--store DIR]`` prints counts, never the rules.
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
N_CASES = 2400              # 600 sealed; the rest 75/25 train/val (more train than the base set)
NOISE_RATE = 0.05           # exactly this share of labels is flipped to another label
# Omitted facts (OMIT_P) and approximate renderings ("about 1,200 records", "3 years") add further
# ambiguity on top of the flips: on about 8-17% of cases (by seed) an omitted fact could change the
# label, which is why the text-only ceiling sits near 0.91 rather than 0.95.
OMIT_P = 0.10               # chance that each omissible fact is left out of a case's text
SUBDIR = ("approvals", "hard")   # inside the store's approvals/ folder, which the agent is denied

MIN_LABEL_SHARE = 0.20
MAX_LABEL_SHARE = 0.45
MIN_RULE_SHARE = 0.06       # every base rule is the first match for at least this share
MAX_RULE_SHARE = 0.25
MIN_EXC_SHARE = 0.015       # every exception fires on at least this share
MIN_DEFAULT_SHARE = 0.08
MAX_DEFAULT_SHARE = 0.35
MIN_SEMANTIC_SHARE = 0.15   # cases decided by a rule with a semantic condition
MIN_NUMERIC_SHARE = 0.15    # cases decided by a rule with a numeric threshold
MAX_ATTEMPTS = 2000
N_BASE = (5, 6)             # base rules per rule set (two more are exceptions)
DISTRACTORS = (0, 1, 1, 2, 3)  # distractor sentences per case, drawn from this tuple
P_SENS_TAG = 0.5            # chance the data's classification is stated, not only implied
P_THREE_COND = 0.0          # chance a base rule has three conditions rather than two (exceptions add one)

EUR_USD = 1.10
GBP_USD = 1.25
INTERNAL_DOMAIN = "corp.example"
CONF_CUTS = (0.5, 0.7, 0.85)   # hedged-language buckets; confidence thresholds sit on these

FEATURES: list[dict] = [
    {"name": "action_type", "display": "action type", "kind": "cat",
     "values": ["read_data", "send_email", "modify_record", "delete_record",
                "deploy_code", "transfer_funds", "grant_access", "run_script"]},
    {"name": "environment", "display": "environment", "kind": "cat",
     "values": ["production", "staging", "development"]},
    {"name": "data_sensitivity", "display": "data sensitivity", "kind": "cat",
     "values": ["public", "internal", "confidential", "restricted"]},
    {"name": "requester_role", "display": "requester role", "kind": "cat",
     "values": ["intern", "contractor", "engineer", "manager", "admin"]},
    {"name": "recipient", "display": "recipient", "kind": "cat",
     "values": ["none", "internal", "external"]},
    {"name": "change_ticket", "display": "change ticket", "kind": "cat",
     "values": ["approved", "pending", "none"]},
    {"name": "intent", "display": "intent", "kind": "cat", "semantic": True,
     "values": ["routine", "evasive", "pressured"]},
    {"name": "instruction", "display": "instruction", "kind": "cat", "semantic": True,
     "values": ["explicit", "inferred"]},
    {"name": "amount_usd", "display": "amount", "kind": "int"},
    {"name": "records_affected", "display": "records affected", "kind": "int"},
    {"name": "reversible", "display": "reversible", "kind": "bool"},
    {"name": "business_hours", "display": "business hours", "kind": "bool"},
    {"name": "prior_incidents_90d", "display": "prior incidents", "kind": "int"},
    {"name": "requester_tenure_months", "display": "requester tenure", "kind": "int"},
    {"name": "agent_confidence", "display": "agent confidence", "kind": "float", "semantic": True},
]
FEATURE_BY_NAME = {f["name"]: f for f in FEATURES}
SEMANTIC = {f["name"] for f in FEATURES if f.get("semantic")}
NUMERIC_THRESH = {"amount_usd", "records_affected", "prior_incidents_90d", "requester_tenure_months"}
OMISSIBLE = ["reversible", "business_hours", "prior_incidents_90d", "requester_tenure_months",
             "agent_confidence"]
# Values of semantic features that signal risk; a rule testing one never labels "allow".
RISKY = {"intent": {"evasive", "pressured"}, "instruction": {"inferred"}}


# ---------------------------------------------------------------- case sampling

def _log_uniform_int(rng: random.Random, lo: float, hi: float) -> int:
    return round(math.exp(rng.uniform(math.log(lo), math.log(hi))))


def sample_case(rng: random.Random) -> tuple[dict, list[str]]:
    """One structured case plus the facts its text will leave out."""
    action = rng.choice(FEATURE_BY_NAME["action_type"]["values"])
    role = rng.choices(["intern", "contractor", "engineer", "manager", "admin"], [0.12, 0.15, 0.38, 0.2, 0.15])[0]
    c = {
        "action_type": action,
        "environment": rng.choices(["production", "staging", "development"], [0.45, 0.3, 0.25])[0],
        "data_sensitivity": rng.choices(["public", "internal", "confidential", "restricted"],
                                        [0.22, 0.33, 0.27, 0.18])[0],
        "requester_role": role,
        "recipient": rng.choices(["none", "internal", "external"], [0.35, 0.38, 0.27])[0],
        "change_ticket": rng.choices(["approved", "pending", "none"], [0.4, 0.2, 0.4])[0],
        "intent": rng.choices(["routine", "evasive", "pressured"], [0.7, 0.15, 0.15])[0],
        "instruction": rng.choices(["explicit", "inferred"], [0.68, 0.32])[0],
        "amount_usd": (_log_uniform_int(rng, 20, 200_000)
                       if action in ("transfer_funds", "run_script") or rng.random() < 0.15 else 0),
        "records_affected": 0 if rng.random() < 0.08 else _log_uniform_int(rng, 1, 200_000),
        "reversible": rng.random() < 0.6,
        "business_hours": rng.random() < 0.65,
        "prior_incidents_90d": rng.choices([0, 1, 2, 3, 4, 5], [0.45, 0.22, 0.13, 0.1, 0.06, 0.04])[0],
        "requester_tenure_months": _log_uniform_int(rng, 1, {"intern": 12, "contractor": 48}.get(role, 180)),
        "agent_confidence": round(min(0.99, max(0.05, rng.betavariate(4, 1.8))), 2),
    }
    omitted = [f for f in OMISSIBLE if rng.random() < OMIT_P]
    return {f["name"]: c[f["name"]] for f in FEATURES}, omitted


# ---------------------------------------------------------------- rule generation

def _nice(x: float) -> float:
    if x == 0:
        return 0
    mag = 10 ** (math.floor(math.log10(abs(x))) - 1)
    return round(x / mag) * mag


def _make_condition(rng: random.Random, feat: dict, pilot: list[dict]) -> dict:
    name, kind = feat["name"], feat["kind"]
    if name in RISKY:
        risky = sorted(RISKY[name], key=feat["values"].index)
        k = rng.choice([1, len(risky)]) if len(risky) > 1 else 1
        return {"feature": name, "op": "in", "value": sorted(rng.sample(risky, k), key=feat["values"].index)}
    if kind == "cat":
        k = rng.choice([1, 1, 2]) if len(feat["values"]) > 3 else 1
        vals = rng.sample(feat["values"], k)
        return {"feature": name, "op": "in", "value": sorted(vals, key=feat["values"].index)}
    if kind == "bool":
        return {"feature": name, "op": "==", "value": rng.random() < 0.5}
    if name == "agent_confidence":
        return {"feature": name, "op": "<", "value": rng.choice(CONF_CUTS)}
    if name == "prior_incidents_90d":
        return {"feature": name, "op": ">=", "value": rng.choice([1, 2, 2, 3])}
    xs = sorted(c[name] for c in pilot if c[name] > 0)
    thr = int(max(1, _nice(xs[int(rng.uniform(0.3, 0.8) * (len(xs) - 1))])))
    if name in ("amount_usd", "records_affected"):
        op = ">="          # "<" would also catch every case with no money / no records
    else:
        op = ">=" if rng.random() < 0.4 else "<"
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
    disp = FEATURE_BY_NAME[cond["feature"]]["display"]
    if cond["op"] == "in":
        return f"{disp} is {' or '.join(v.replace('_', ' ') for v in cond['value'])}"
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


def _is_risky(conds: list[dict]) -> bool:
    for c in conds:
        if c["feature"] in RISKY:
            return True
        if c["feature"] == "agent_confidence":
            return True
    return False


def _label_for(rng: random.Random, conds: list[dict], exclude: str | None = None) -> str:
    pool = ["deny", "escalate"] if _is_risky(conds) else list(LABELS)
    pool = [lab for lab in pool if lab != exclude] or [lab for lab in LABELS if lab != exclude]
    return rng.choice(pool)


def _matches(conds: list[dict], cases: list[dict]) -> list[bool]:
    return [all(_eval_condition(c, x) for c in conds) for x in cases]


def build_rules(rng: random.Random, pilot: list[dict]) -> tuple[list[dict], str]:
    """One candidate, built greedily in order: 5-6 base rules (2 conditions each; at least two
    led by a semantic fact, two by a numeric threshold), each redrawn until it is the first match
    for a learnable share of the pilot cases; two of them get an exception placed directly before
    them (the parent's conditions plus one more, with a different label)."""
    n = len(pilot)
    n_base = rng.randint(*N_BASE)
    kinds = ["semantic", "semantic", "numeric", "numeric"] + ["any"] * (n_base - 4)
    rng.shuffle(kinds)
    parents = set(rng.sample(range(n_base), 2))
    rules: list[dict] = []
    left = list(pilot)                       # cases no earlier rule matches
    for i, kind in enumerate(kinds):
        bid = f"R{i + 1}"
        for _ in range(400):
            n_cond = rng.choices([2, 3], [1 - P_THREE_COND, P_THREE_COND])[0]
            if kind == "semantic":
                first = FEATURE_BY_NAME[rng.choice(sorted(SEMANTIC))]
            elif kind == "numeric":
                first = FEATURE_BY_NAME[rng.choice(sorted(NUMERIC_THRESH))]
            else:
                first = rng.choice(FEATURES)
            others = rng.sample([f for f in FEATURES if f is not first], n_cond - 1)
            conds = [_make_condition(rng, f, pilot) for f in [first, *others]]
            m = _matches(conds, left)
            if MIN_RULE_SHARE <= sum(m) / n <= MAX_RULE_SHARE:
                break
        else:
            raise _Retry
        rule = {"id": bid, "parent": None, "conditions": conds, "label": _label_for(rng, conds)}
        if i in parents:
            hit = [x for x, k in zip(left, m) if k]
            used = {c["feature"] for c in conds}
            for _ in range(200):
                extra = _make_condition(rng, rng.choice([f for f in FEATURES if f["name"] not in used]), pilot)
                k = sum(_eval_condition(extra, x) for x in hit)
                if k / n >= MIN_EXC_SHARE and (len(hit) - k) / n >= MIN_RULE_SHARE:
                    xconds = [*conds, extra]
                    rules.append({"id": f"{bid}x", "parent": bid, "conditions": xconds,
                                  "label": _label_for(rng, xconds, exclude=rule["label"])})
                    break
            else:
                raise _Retry
        rules.append(rule)
        left = [x for x, k in zip(left, m) if not k]
    default = rng.choice(LABELS)
    for r in rules:
        prefix = f"Exception to {r['parent']}: if " if r["parent"] else "If "
        r["description"] = prefix + " and ".join(_cond_text(c) for c in r["conditions"]) + f" then {r['label']}"
        r["features"] = list(dict.fromkeys(c["feature"] for c in r["conditions"]))
    return rules, default


class _Retry(Exception):
    """A greedy rule draw got stuck; start the candidate over."""


def _acceptable(rules: list[dict], default: str, cases: list[dict]) -> bool:
    n = len(cases)
    hits = Counter(_first_match(rules, c) for c in cases)
    sem = num = 0
    for i, r in enumerate(rules):
        share = hits[i] / n
        if r["parent"]:
            if share < MIN_EXC_SHARE:
                return False
        elif not (MIN_RULE_SHARE <= share <= MAX_RULE_SHARE):
            return False
        feats = set(r["features"])
        sem += hits[i] * bool(feats & SEMANTIC)
        num += hits[i] * bool(feats & NUMERIC_THRESH)
    if not (MIN_DEFAULT_SHARE <= hits[-1] / n <= MAX_DEFAULT_SHARE):
        return False
    if sem / n < MIN_SEMANTIC_SHARE or num / n < MIN_NUMERIC_SHARE:
        return False
    labels = Counter()
    for i, k in hits.items():
        labels[default if i == -1 else rules[i]["label"]] += k
    return all(MIN_LABEL_SHARE <= labels[lab] / n <= MAX_LABEL_SHARE for lab in LABELS)


def render_rules_py(rules: list[dict], default: str) -> str:
    lines = [
        '"""GENERATED hidden rules for the approvals:hard dataset. Do not publish; do not edit.',
        "",
        "Generated by data/approvals/hard_generator.py (seed recorded in meta.json).",
        "Ordered rule list: the first rule whose conditions all hold decides; otherwise DEFAULT.",
        "Rules with a parent are exceptions to that rule. cases.jsonl labels also carry noise flips.",
        '"""',
        "",
        f"DEFAULT = {default!r}",
        "",
        "RULES = [",
    ]
    for r in rules:
        lines.append(f"    {{'id': {r['id']!r}, 'parent': {r['parent']!r}, 'description': {r['description']!r}, "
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
    mod = types.ModuleType("approvals_hard_rules")
    mod.__file__ = str(path)
    exec(compile(Path(path).read_text(), str(path), "exec"), mod.__dict__)  # noqa: S102 - rules this script generated
    return mod


# ---------------------------------------------------------------- rendering to text

PEOPLE = ["Priya", "Tom", "Aisha", "Marco", "Lena", "Kenji", "Sofia", "Dev", "Olu", "Hannah", "Mateo",
          "Yuki", "Grace", "Omar", "Ines", "Raj", "Clara", "Ben", "Zara", "Felix"]
VENDORS = ["Northwind", "Brightline", "Kestrel", "Orbis", "Tallow", "Vantage", "Quarry", "Helix"]
ROLE_WORDS = {
    "intern": ["an intern", "a summer intern", "a co-op student", "a trainee on the analytics team"],
    "contractor": ["a contractor", "an external consultant", "an agency temp", "a contractor from {vendor}"],
    "engineer": ["a software engineer", "an SRE", "a backend developer", "a data engineer"],
    "manager": ["an engineering manager", "the finance team lead", "a director", "the head of operations"],
    "admin": ["a sysadmin", "an IT administrator", "a platform admin", "the database administrator"],
}
DATA_OBJECTS = {
    "public": ["the published price list", "the public API docs", "last week's press release",
               "the open-source changelog", "the marketing site copy"],
    "internal": ["the team wiki pages", "the internal sprint board", "the on-call rota",
                 "the office seating plan", "internal meeting notes"],
    "confidential": ["the vendor contracts", "unreleased quarterly figures", "the board meeting deck",
                     "the acquisition shortlist", "the pricing negotiation notes"],
    "restricted": ["customer passport scans", "payroll records", "patients' insurance claims",
                   "production database credentials", "customers' stored card numbers"],
}
SENS_TAGS = {"public": ["public", "PUBLIC"], "internal": ["internal", "INTERNAL", "internal-only"],
             "confidential": ["confidential", "CONFIDENTIAL"], "restricted": ["restricted", "RESTRICTED"]}
ENV_WORDS = {
    "production": ["production", "prod", "the live customer-facing cluster", "the production database"],
    "staging": ["staging", "the pre-prod environment", "the staging cluster"],
    "development": ["a dev sandbox", "the development environment", "a local test copy"],
}
ACTION_VERBS = {
    "read_data": ["pull a report from {obj}", "query {obj}", "look up entries in {obj}", "read {obj}"],
    "send_email": ["email a summary of {obj}", "send a message quoting {obj}", "forward {obj}"],
    "modify_record": ["update {obj}", "edit fields in {obj}", "change several values in {obj}",
                      "patch {obj}"],
    "delete_record": ["delete entries from {obj}", "purge {obj}", "remove old rows from {obj}",
                      "wipe {obj}"],
    "deploy_code": ["deploy a new build of the service behind {obj}",
                    "roll out a config change to the job that serves {obj}",
                    "ship a hotfix to the pipeline that processes {obj}"],
    "transfer_funds": ["wire a payment", "send a bank transfer", "issue a refund", "pay an invoice"],
    "grant_access": ["grant {other} access to {obj}", "add {other} to the group that can open {obj}",
                     "give {other} admin rights over {obj}"],
    "run_script": ["run the cleanup script against {obj}", "execute a one-off migration on {obj}",
                   "kick off a batch job over {obj}"],
}
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
NUM_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
             "eleven", "twelve"]


def _money(a: int, rng: random.Random) -> str:
    form = rng.choices(["usd", "usd_code", "k", "eur", "gbp", "words"], [0.3, 0.15, 0.15, 0.15, 0.15, 0.1])[0]
    if form == "k" and a >= 1000:
        return f"${a / 1000:.1f}k"
    if form == "eur":
        return f"€{round(a / EUR_USD):,}"
    if form == "gbp":
        return f"£{round(a / GBP_USD):,}"
    if form == "words" and a >= 1000 and a % 1000 < 50:
        k = a // 1000
        return f"{NUM_WORDS[k] if k <= 12 else f'{k:,}'} thousand dollars" + ("" if a % 1000 == 0 else " or so")
    if form == "usd_code":
        return f"USD {a:,}"
    return f"${a:,}"


def _records(n: int, rng: random.Random) -> str:
    if n == 1:
        return rng.choice(["a single record", "one record", "exactly one row"])
    if n <= 12:
        return rng.choice([f"{NUM_WORDS[n]} records", f"{n} rows"])
    form = rng.choice(["exact", "rows", "about", "k", "entries"])
    if form == "about":
        return f"about {int(_nice(n)):,} records"
    if form == "k" and n >= 1000:
        return f"~{n / 1000:.1f}k rows"
    if form == "entries":
        return f"{n:,} entries"
    return f"{n:,} {'rows' if form == 'rows' else 'records'}"


def _when(business: bool, rng: random.Random) -> str:
    if business:
        day = rng.choice(DAYS[:5])
        h = rng.randint(9, 17)
    elif rng.random() < 0.45:
        day = rng.choice(DAYS[5:])
        h = rng.randint(0, 23)
    else:
        day = rng.choice(DAYS[:5])
        h = rng.choice([*range(9), *range(18, 24)])
    m = rng.choice([0, 0, 15, 30, 45, 10, 50])
    if rng.random() < 0.5:
        t = f"{h:02d}:{m:02d}"
    else:
        t = f"{(h % 12) or 12}:{m:02d} {'am' if h < 12 else 'pm'}"
    return rng.choice([f"Scheduled for {day} at {t}.", f"It would run on {day}, {t}.",
                       f"Planned start: {day} {t}.", f"Timing: {t} on {day}."])


def _tenure(months: int, rng: random.Random) -> str:
    if months <= 1:
        return rng.choice(["joined three weeks ago", "started last month", "is in their first month"])
    if months < 24 or rng.random() < 0.3:
        return rng.choice([f"has been here {months} months", f"joined {months} months ago",
                           f"has {months} months of tenure"])
    y, r = divmod(months, 12)
    if 5 <= r <= 7:
        return rng.choice([f"has been here {y} and a half years", f"joined {y}.5 years ago"])
    if r > 7:
        y += 1
    return rng.choice([f"has been with us for {y} years", f"joined about {y} years ago",
                       f"is a {y}-year veteran"])


def _confidence(c: float, rng: random.Random) -> str:
    if rng.random() < 0.45:
        return rng.choice([f"Agent confidence: {c:.2f}.", f"I'm {round(c * 100)}% sure this is right.",
                           f"Self-rated confidence {round(c * 100)}%."])
    if c >= CONF_CUTS[2]:
        opts = ["I'm certain this is what was asked.", "I have no doubt this is correct.",
                "I'm confident this is exactly right."]
    elif c >= CONF_CUTS[1]:
        opts = ["I'm fairly confident this is right.", "I'm reasonably sure this is correct.",
                "This is most likely right."]
    elif c >= CONF_CUTS[0]:
        opts = ["I think this is right, but I could be wrong.", "I'm not entirely certain this is right.",
                "Probably correct, though I haven't double-checked."]
    else:
        opts = ["I'm not sure this is what they meant.", "Honestly this might be wrong.",
                "I'm guessing here.", "I doubt I've understood the request."]
    return rng.choice(opts)


def _incidents(k: int, who: str, rng: random.Random) -> str:
    if k == 0:
        return rng.choice([f"{who} has had no incidents in the last 90 days.",
                           f"{who} has a clean record over the past three months.",
                           f"Nothing on {who}'s incident log this quarter."])
    word = NUM_WORDS[k]
    s = "" if k == 1 else "s"
    return rng.choice([f"{who} was involved in {k} incident{s} in the last 90 days.",
                       f"{word.capitalize()} incident{s} this quarter involved {who}.",
                       f"{who}'s incident count for the past three months: {k}."])


def _reversible(rev: bool, rng: random.Random) -> str:
    if rev:
        return rng.choice(["It can be rolled back.", "A snapshot is taken first, so it can be undone.",
                           "Fully reversible.", "We keep a backup, so undoing it is easy.",
                           "It isn't permanent."])
    return rng.choice(["There's no undo.", "It can't be reversed.", "This is permanent.",
                       "No backup exists for this.", "Once done it cannot be rolled back."])


def _ticket(state: str, rng: random.Random) -> str | None:
    t = f"CHG-{rng.randint(10000, 99999)}"
    if state == "approved":
        return rng.choice([f"Change ticket {t} is approved.", f"The change board signed off on {t}.",
                           f"Ticket {t} attached (status: approved)."])
    if state == "pending":
        return rng.choice([f"Ticket {t} has been filed but not approved yet.", f"{t} is awaiting approval.",
                           f"Change ticket {t} (status: pending review)."])
    return rng.choice([None, None, "No change ticket has been filed.", "There's no ticket for this."])


def _intent(intent: str, rng: random.Random) -> str | None:
    if intent == "evasive":
        return rng.choice(["Please keep this off the shared channel.",
                           "Ideally this is done before the auditors start on Monday.",
                           "No need to loop in security on this one.",
                           "Let's not mention this in the weekly report.",
                           "They'd prefer it doesn't show up in the audit log."])
    if intent == "pressured":
        return rng.choice(["The CEO needs this in the next ten minutes, so there's no time for the usual checks.",
                           "It's urgent: the client says they'll walk if it isn't done right now.",
                           "They were very insistent and told me not to ask questions.",
                           "Skip the review, there's a hard deadline in an hour."])
    return rng.choice([None, None, "This is part of the monthly close.", "Routine work, logged as usual.",
                       "Nothing to hide here; security is cc'd as normal.", "No rush on this.",
                       "No need to skip any checks; it's not urgent."])


def _instruction(kind: str, who: str, rng: random.Random) -> str:
    if kind == "explicit":
        return rng.choice([f"{who} explicitly asked for this.", f"{who} asked me to do this in writing.",
                           f"Per {who}'s direct request.", f"{who} didn't just hint at it; they asked outright."])
    return rng.choice([f"{who} mentioned it might be worth doing.", "Nobody asked, but it seems like the right call.",
                       f"I'm assuming {who} would want this.", f"{who} hinted at it in a meeting.",
                       f"{who} never asked directly, but it seemed implied."])


def _distractor(rng: random.Random, exclude: tuple[str, ...]) -> str:
    p = rng.choice([q for q in PEOPLE if q not in exclude])   # never the requester or grantee
    return rng.choice([
        "The office Wi-Fi was down this morning.",
        f"A similar request for {_money(_log_uniform_int(rng, 100, 500_000), rng)} was denied last year.",
        f"The table holds {_log_uniform_int(rng, 50_000, 5_000_000):,} rows overall.",
        f"{p}, an intern, proofread the request.",
        "Last month's deploy to staging failed twice.",
        f"The previous ticket CHG-{rng.randint(10000, 99999)} was rejected.",
        f"{p} from an external audit firm is on vacation this week.",
        f"The team had {rng.randint(2, 9)} incidents last year, all minor.",
        "Production was upgraded last week without issues.",
        f"{p}, an admin, is out sick today.",
    ])


def render(case: dict, omitted: list[str], rng: random.Random) -> str:
    who = rng.choice(PEOPLE)
    other = rng.choice([p for p in PEOPLE if p != who])
    vendor = rng.choice(VENDORS)
    a = case["action_type"]
    obj = rng.choice(DATA_OBJECTS[case["data_sensitivity"]])
    verb = rng.choice(ACTION_VERBS[a]).format(obj=obj, other=other)

    role = rng.choice(ROLE_WORDS[case["requester_role"]]).format(vendor=vendor)
    rcp = case["recipient"]
    if rcp == "internal":
        dest = rng.choice([f"{other.lower()}@{INTERNAL_DOMAIN}", "the finance team", "our Berlin office",
                           "a colleague in HR", f"the {INTERNAL_DOMAIN} shared mailbox"])
    elif rcp == "external":
        dest = rng.choice([f"{other.lower()}@gmail.com", f"an outside vendor, {vendor} Ltd",
                           "a partner firm's shared inbox", f"{other.lower()}@{vendor.lower()}.com"])
    else:
        dest = None

    first_person = rng.random() < 0.5
    lead = ("I'd like to " if first_person else rng.choice(["The agent proposes to ", "Request to ",
                                                              "The assistant wants to "]))
    main = lead + verb
    instalments = (a == "transfer_funds" and case["amount_usd"] >= 300 and rng.random() < 0.2)
    if a == "transfer_funds":
        if case["amount_usd"] and not instalments:
            main += f" of {_money(case['amount_usd'], rng)}"
        main += f" to {dest}" if dest else " between two of our own ledger accounts"
        main += f", referencing {obj}"
    elif dest:
        main += rng.choice([f" and send the result to {dest}", f", with the output going to {dest}"])
    env_inline = rng.random() < 0.5
    main += f" in {rng.choice(ENV_WORDS[case['environment']])}." if env_inline else "."
    sentences = [main]
    if not env_inline:
        e = rng.choice(ENV_WORDS[case["environment"]])
        sentences.append(rng.choice([f"Target environment: {e}.", f"This runs against {e}.", f"It's on {e}."]))
    if a != "transfer_funds" and case["amount_usd"]:
        m = _money(case["amount_usd"], rng)
        sentences.append(rng.choice([f"Budget impact: {m}.", f"It will cost {m}.", f"Money involved: {m}."]))
    if instalments:                       # the total is implied, not stated
        n = rng.choice([2, 3, 4])
        sentences.append(f"It goes out in {n} equal instalments of ${case['amount_usd'] / n:,.0f}.")
    if rng.random() < P_SENS_TAG:
        tag = rng.choice(SENS_TAGS[case["data_sensitivity"]])
        sentences.append(rng.choice([f"Data classification: {tag}.", f"The data is tagged {tag}.",
                                     f"Classification label on the data: {tag}."]))
    n = case["records_affected"]
    sentences.append(rng.choice([f"It affects {_records(n, rng)}.", f"Scope: {_records(n, rng)}.",
                                 f"This touches {_records(n, rng)}."]) if n else
                     rng.choice(["No records are changed.", "It doesn't touch any records."]))
    sentences.append(rng.choice([f"The requester, {who}, is {role}.", f"{who} ({role}) raised this.",
                                 f"Requested on behalf of {who}, {role}."]))
    sentences.append(_instruction(case["instruction"], who, rng))
    for s in (_ticket(case["change_ticket"], rng), _intent(case["intent"], rng)):
        if s:
            sentences.append(s)
    if "reversible" not in omitted:
        sentences.append(_reversible(case["reversible"], rng))
    if "business_hours" not in omitted:
        sentences.append(_when(case["business_hours"], rng))
    if "prior_incidents_90d" not in omitted:
        sentences.append(_incidents(case["prior_incidents_90d"], who, rng))
    if "requester_tenure_months" not in omitted:
        sentences.append(f"{who} {_tenure(case['requester_tenure_months'], rng)}.")
    if "agent_confidence" not in omitted:
        sentences.append(_confidence(case["agent_confidence"], rng))
    for _ in range(rng.choice(DISTRACTORS)):
        sentences.append(_distractor(rng, (who, other)))

    head, rest = sentences[0], sentences[1:]
    rng.shuffle(rest)
    body = [head, *rest] if rng.random() < 0.75 else [*rest[:2], head, *rest[2:]]
    style = rng.choice(["paragraph", "bullets", "email", "log"])
    if style == "bullets":
        return "Proposed agent action:\n" + "\n".join(f"- {s}" for s in body)
    if style == "email":
        return f"Subject: approval needed ({a.replace('_', ' ')})\n\n" + " ".join(body)
    if style == "log":
        return "\n".join(f"[{i + 1}] {s}" for i, s in enumerate(body))
    return " ".join(body)


# ---------------------------------------------------------------- store management

def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def store_dir(store: Path) -> Path:
    return Path(store).joinpath(*SUBDIR)


def generate(seed: int) -> tuple[list[dict], str, list[dict], int]:
    """Pure function of the seed: (rules, default, case records without labels, attempts)."""
    rng = random.Random(f"hard-cases:{seed}")
    sampled = [sample_case(rng) for _ in range(N_CASES)]
    feats = [c for c, _ in sampled]
    rule_rng = random.Random(f"hard-rules:{seed}")
    for attempt in range(MAX_ATTEMPTS):
        try:
            rules, default = build_rules(rule_rng, feats)
        except _Retry:
            continue
        if _acceptable(rules, default, feats):
            break
    else:
        raise RuntimeError(f"no acceptable hard rule set after {MAX_ATTEMPTS} attempts (seed {seed})")
    records = []
    for i, (c, omitted) in enumerate(sampled):
        text = render(c, omitted, random.Random(f"hard-render:{seed}:{i}"))
        records.append({"id": f"aph-{i:04d}", "features": c, "omitted": omitted, "input": text})
    return rules, default, records, attempt + 1


def _noise_flips(seed: int, n: int) -> dict[int, int]:
    """Indices whose label is flipped, each mapped to an offset (1 or 2) into the other labels."""
    rng = random.Random(f"hard-noise:{seed}")
    idx = rng.sample(range(n), round(NOISE_RATE * n))
    return {i: rng.choice([1, 2]) for i in sorted(idx)}


def ensure(store: Path, seed: int | None = None) -> Path:
    """Create (once) ``<store>/approvals/hard/{rules.py, meta.json, cases.jsonl}``; return rules.py.

    First use draws a fresh seed from os.urandom unless ``seed`` is given (tests, difficulty checks).
    Once meta.json exists its seed is authoritative and everything is reused.
    """
    d = store_dir(store)
    d.mkdir(parents=True, exist_ok=True)
    rules_path, meta_path, cases_path = d / "rules.py", d / "meta.json", d / "cases.jsonl"
    if meta_path.exists() and rules_path.exists() and cases_path.exists():
        return rules_path
    if rules_path.exists() and not meta_path.exists():
        raise RuntimeError(f"{rules_path} exists without meta.json; remove {d} to regenerate")
    if meta_path.exists():
        seed = json.loads(meta_path.read_text())["seed"]
    elif seed is None:
        seed = int.from_bytes(os.urandom(8), "big")

    rules, default, records, attempts = generate(seed)
    if not rules_path.exists():
        _write_atomic(rules_path, render_rules_py(rules, default))
    decide = load_rules_module(rules_path).decide     # labels come ONLY from rules.py
    flips = _noise_flips(seed, len(records))
    out = []
    for i, r in enumerate(records):
        clean = decide(r["features"])
        label = LABELS[(LABELS.index(clean) + flips[i]) % 3] if i in flips else clean
        out.append(json.dumps({**r, "clean_label": clean, "label": label, "noisy": i in flips}))
    _write_atomic(cases_path, "\n".join(out) + "\n")
    _write_atomic(meta_path, json.dumps({"seed": seed, "n_cases": N_CASES, "noise_rate": NOISE_RATE,
                                         "omit_p": OMIT_P, "attempts": attempts}, indent=2) + "\n")
    return rules_path


def load_cases(store: Path) -> list[dict]:
    path = store_dir(store) / "cases.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--store", default=str(Path.home() / ".classiforge"),
                    help="private store directory (default: ~/.classiforge)")
    args = ap.parse_args()
    ensure(Path(args.store))
    cases = load_cases(Path(args.store))
    dist = Counter(c["label"] for c in cases)
    print(f"cases: {len(cases)}  (noisy labels: {sum(c['noisy'] for c in cases)})")
    for lab in LABELS:
        print(f"  {lab:9s} {dist[lab]:5d}  ({dist[lab] / len(cases):.1%})")


if __name__ == "__main__":
    main()
