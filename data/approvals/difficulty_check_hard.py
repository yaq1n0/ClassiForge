"""Difficulty check for approvals:hard, with no classifier-building agent and no model calls.

Generates the dataset for a few throwaway seeds in a temporary store (never your private store,
whose rules stay unseen), splits each like the harness (600 sealed, the rest 75/25 train/val) and
reports balanced accuracy on the sealed part of:

- oracle:    the true rules on the structured facts, scored against the noisy labels.
- ceiling:   the true rules on the facts the text states (omitted facts imputed with a fixed
             guess), i.e. the best a perfect reader of the text could do.
- tree_on_facts: the same depth-8 tree fitted on the true structured facts (no text): how
             learnable the rules are from this much data, apart from reading the text.
- regex+tree: a quick stand-in for the `deterministic` condition: ~35 keyword/regex features plus parsed amounts, record counts,
             tenure, incidents and confidence, fitted with a depth-8
             decision tree on train.
- tfidf+lr:  TF-IDF word 1-2 grams + logistic regression fitted on train.

Usage: python data/approvals/difficulty_check_hard.py [--seeds 1 2 3 4 5]
"""
from __future__ import annotations

import argparse
import importlib.util
import random
import re
import statistics
import sys
import tempfile
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[1]))
from harness.metrics import score  # noqa: E402

_spec = importlib.util.spec_from_file_location("calib_hard_generator", _HERE / "hard_generator.py")
hg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hg)

IMPUTE = {"reversible": True, "business_hours": True, "prior_incidents_90d": 0,
          "requester_tenure_months": 24, "agent_confidence": 0.8}

_KW = {
    "prod": r"\bprod(uction)?\b|live customer", "staging": r"staging|pre-prod", "dev": r"\bdev\b|development|local test",
    "external": r"gmail|vendor|outside|partner firm|@(?!corp\.example)\w+\.com", "internal_rcpt": r"corp\.example|finance team|berlin|colleague in hr",
    "restricted": r"restricted|payroll|passport|credentials|card numbers|insurance claims",
    "confidential": r"confidential|contracts|quarterly figures|board meeting|acquisition|negotiation",
    "public": r"\bpublic\b|press release|price list|changelog|marketing",
    "approved": r"(?<!not )approved|signed off", "pending": r"awaiting|pending|not approved",
    "intern": r"intern\b|co-op|trainee", "contractor": r"contractor|consultant|agency temp",
    "manager": r"manager|team lead|director|head of", "admin": r"sysadmin|administrator|platform admin",
    "irrev": r"cannot|can't|no undo|permanent|no backup", "pressure": r"insistent|urgent|ceo|skip the review|deadline",
    "evasive": r"auditors|off the shared|loop in security|weekly report|audit log",
    "inferred": r"hint|assuming|never asked|nobody asked|might be worth", "weekend": r"saturday|sunday",
    "pm_night": r"\b(1[89]|2[0-3]|0[0-8]):\d\d|\b([6-9]|1[01]):\d\d pm|\b([1-8]|12):\d\d am",
    "transfer": r"wire|transfer|refund|invoice", "delete": r"delete|purge|remove|wipe",
    "deploy": r"deploy|roll out|hotfix", "grant": r"grant|admin rights|add \w+ to the group",
    "script": r"script|migration|batch job", "email": r"email|message|forward", "modify": r"update|edit|change several|patch",
    "read": r"pull a report|query|look up|\bread\b", "hedge": r"not sure|might be wrong|guessing|doubt|could be wrong|not entirely",
}


_WORDS = {w: i for i, w in enumerate(["zero", "one", "two", "three", "four", "five", "six", "seven",
                                       "eight", "nine", "ten", "eleven", "twelve"])}


def _num(pattern: str, text: str) -> float:
    m = re.search(pattern, text)
    g = next((x for x in m.groups() if x), None) if m else None
    if g is None:
        return -1.0
    g = g.replace(",", "")
    if g in _WORDS:
        return float(_WORDS[g])
    try:
        return float(g)
    except ValueError:
        return -1.0


def _money(t: str) -> float:
    """First amount, in USD, ignoring sentences about other (past) requests."""
    t = re.sub(r"a similar request for [^.]*\.", "", t)
    m = re.search(r"instalments of \$([\d,]+)", t)
    if m:
        k = re.search(r"in (\d) equal", t)
        return float(m.group(1).replace(",", "")) * (int(k.group(1)) if k else 1)
    m = re.search(r"(\$|usd |€|£)([\d,.]+)(k?)", t)
    if m:
        v = float(m.group(2).replace(",", "").rstrip(".")) * (1000 if m.group(3) else 1)
        return v * {"€": 1.10, "£": 1.25}.get(m.group(1), 1.0)
    m = re.search(r"(\w+) thousand dollars", t)
    if m:
        w = m.group(1).replace(",", "")
        return 1000.0 * (_WORDS.get(w) or (float(w) if w.isdigit() else 0))
    return 0.0


def _records(t: str) -> float:
    t = re.sub(r"the table holds [^.]*\.", "", t)
    m = re.search(r"~([\d.]+)k rows", t)
    if m:
        return float(m.group(1)) * 1000
    if re.search(r"a single record|one record|exactly one row", t):
        return 1.0
    return max(0.0, _num(r"([\d,]+|\w+) (?:records|rows|entries)", t) if re.search(r"(?:records|rows|entries)", t) else 0.0)


def _tenure(t: str) -> float:
    if re.search(r"three weeks ago|last month|first month", t):
        return 1.0
    m = re.search(r"(\d+) months", t)
    if m:
        return float(m.group(1))
    m = re.search(r"(\d+)(?:\.5| and a half)? years?|(\d+)-year", t)
    if m:
        y = float(m.group(1) or m.group(2))
        return 12 * y + (6 if re.search(r"\.5 years| and a half", t) else 0)
    return -1.0


def _conf(t: str) -> float:
    v = _num(r"confidence:? (0\.\d+)", t)
    if v >= 0:
        return v
    v = _num(r"(\d+)% sure|confidence (\d+)%", t)
    if v >= 0:
        return v / 100
    for pat, val in ((r"certain this is what|no doubt|exactly right", 0.9),
                     (r"fairly confident|reasonably sure|most likely", 0.77),
                     (r"could be wrong|not entirely certain|probably correct", 0.6),
                     (r"not sure|might be wrong|guessing|doubt i", 0.35)):
        if re.search(pat, t):
            return val
    return -1.0


def regex_features(text: str) -> list[float]:
    t = text.lower()
    feats = [1.0 if re.search(p, t) else 0.0 for p in _KW.values()]
    feats += [_money(t), _records(t), _num(r"(\w+) incidents? (?:in the last 90|this quarter)|three months: (\d+)", t),
              _conf(t), _tenure(t)]
    return feats


def _fact_vector(f: dict) -> list[float]:
    out: list[float] = []
    for d in hg.FEATURES:
        v = f[d["name"]]
        out += [float(v == x) for x in d["values"]] if d["kind"] == "cat" else [float(v)]
    return out


def _bacc(truth, pred) -> float:
    return score(truth, pred, hg.LABELS, {t: {p: float(t != p) for p in hg.LABELS} for t in hg.LABELS})["balanced_accuracy"]


def calibrate(seed: int) -> dict:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier

    with tempfile.TemporaryDirectory() as td:
        rules_path = hg.ensure(Path(td), seed=seed)
        decide = hg.load_rules_module(rules_path).decide
        cases = hg.load_cases(Path(td))
    rng = random.Random(7311)
    rng.shuffle(cases)
    sealed, rest = cases[:600], cases[600:]
    train = rest[int(len(rest) * 0.25):]
    y_tr, y_te = [c["label"] for c in train], [c["label"] for c in sealed]
    oracle = [decide(c["features"]) for c in sealed]
    ceiling = [decide({**c["features"], **{k: IMPUTE[k] for k in c["omitted"]}}) for c in sealed]
    tree = DecisionTreeClassifier(max_depth=8, min_samples_leaf=5, random_state=0)
    tree.fit([regex_features(c["input"]) for c in train], y_tr)
    rx = list(tree.predict([regex_features(c["input"]) for c in sealed]))
    tree_f = DecisionTreeClassifier(max_depth=8, min_samples_leaf=5, random_state=0)
    tree_f.fit([_fact_vector(c["features"]) for c in train], y_tr)
    tf_facts = list(tree_f.predict([_fact_vector(c["features"]) for c in sealed]))
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    lr = LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced")
    lr.fit(vec.fit_transform([c["input"] for c in train]), y_tr)
    tf = list(lr.predict(vec.transform([c["input"] for c in sealed])))
    share = {lab: round(sum(c["label"] == lab for c in cases) / len(cases), 3) for lab in hg.LABELS}
    return {"seed": seed, "oracle": _bacc(y_te, oracle), "ceiling": _bacc(y_te, ceiling),
            "tree_on_facts": _bacc(y_te, tf_facts), "regex_tree": _bacc(y_te, rx), "tfidf_lr": _bacc(y_te, tf), "labels": share}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    args = ap.parse_args()
    rows = [calibrate(s) for s in args.seeds]
    keys = ["oracle", "ceiling", "tree_on_facts", "regex_tree", "tfidf_lr"]
    print("seed  " + "  ".join(f"{k:>13s}" for k in keys) + "  labels")
    for r in rows:
        print(f"{r['seed']:<5d} " + "  ".join(f"{r[k]:13.3f}" for k in keys) + f"  {r['labels']}")
    print("mean  " + "  ".join(f"{statistics.mean(r[k] for r in rows):13.3f}" for k in keys))


if __name__ == "__main__":
    main()
