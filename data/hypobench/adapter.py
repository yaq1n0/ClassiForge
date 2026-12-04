"""Dataset adapter for a small synthetic subset of HypoBench (Liu et al. 2025, arXiv 2504.11524).

Four variants from HypoBench's "controlled" synthetic grid, 2 domains x easy/hard:

- election_*:   a tweet -> the author's likely voting preference.
- preference_*: a tweet -> the author's preference profile.
- *_easy: grid cell 5_0_0.1  (1 impactful feature, no label flipping, 10% weight dropout).
- *_hard: grid cell 20_0.1_0.1 (4 impactful features incl. the tweet template,
  10% label flipping, 10% weight dropout).

Each tweet is a template filled with paraphrased phrases for 4 categorical features; labels
come from a logistic-regression model over (template, features) whose ground-truth
hypotheses HypoBench publishes in metadata.json. Those become KnownRule entries.
Raw files live in <store>/raw/hypobench (see fetch.py); HypoBench's own train/val/test
are pooled because the harness makes its own splits.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from harness.interface import AdapterInfo, Dataset, KnownRule  # noqa: E402


def _load_fetch():
    name = "classiforge_hypobench_fetch"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _HERE / "fetch.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_fetch = _load_fetch()

INFO = AdapterInfo(variants=list(_fetch.VARIANTS), default_variant="preference_easy")
SPLIT_SEED = 2504

TASKS = {
    "election": (
        "Each input is a short social-media post (a tweet) written by one person about politics.\n"
        "Predict that person's likely voting preference in a U.S. presidential election.\n"
        "Labels:\n{labels}\n"
    ),
    "preference": (
        "Each input is a short social-media post (a tweet) written by one person about their "
        "hobbies, views, entertainment and diet.\n"
        "Predict which consumer-preference profile the person belongs to.\n"
        "Labels:\n{labels}\n"
    ),
}
# The agent gets labelled train/val data; the zero-shot baseline gets none, so it is told to judge.
REFINER_NOTE = ("The labels come from a fixed synthetic labeling process that is not published; "
                "learn it from the labeled examples.")
BASELINE_NOTE = ("The labels come from a fixed synthetic labeling process that is not published; "
                 "judge from the post's content which label fits best.")


def task_texts(domain: str, labels: list[str]) -> tuple[str, str]:
    """(agent task, zero-shot baseline task)."""
    head = TASKS[domain].format(labels="\n".join(f"- {lab}" for lab in labels))
    return head + REFINER_NOTE, head + BASELINE_NOTE


# Keywords per feature value: short phrases that survive HypoBench's paraphrasing of each value
# in the tweet text, so a classifier that found the rule would likely mention one of them.
VALUE_KEYWORDS: dict[str, list[str]] = {
    # election: political_endorsement
    "endorses the Democratic candidate": ["democratic candidate"],
    "champions conservative values": ["conservative values"],
    "advocates for third-party alternatives": ["third-party alternatives", "third-party options"],
    "criticizes mainstream political parties": ["mainstream political parties", "mainstream parties"],
    "promotes non-voting as a protest": ["non-voting", "not voting"],
    # election: policy_stance
    "advocates for universal healthcare": ["universal healthcare"],
    "opposes tax cuts for corporations": ["tax cuts", "corporate tax"],
    "supports immigration reform": ["immigration"],
    "endorses climate change initiatives": ["climate change initiatives"],
    "champions gun rights": ["gun rights"],
    # election: partisan_language
    "promotes universal healthcare": ["universal healthcare"],
    "defends Second Amendment rights": ["second amendment"],
    "advocates for libertarian policies": ["libertarian"],
    "criticizes two-party system": ["two-party"],
    "supports social justice initiatives": ["social justice"],
    # election: political_event_reaction
    "criticizes Supreme Court decision favoring conservatives": ["supreme court"],
    "praises Biden's climate change policy": ["biden"],
    "condemns government shutdown orchestrated by Republicans": ["government shutdown", "shutdown"],
    "expresses frustration over lack of third-party debate presence": ["third-party debate", "debate"],
    "celebrates passage of bipartisan infrastructure bill": ["infrastructure"],
    # preference: favorite_activity
    "hiking in national parks": ["hiking", "national park"],
    "testing the latest gadgets": ["gadget"],
    "preparing plant-based meals": ["plant-based"],
    "exploring new bike trails": ["bike trail", "biking", "cycling"],
    "coding in spare time": ["coding", "programming"],
    # preference: political_opinion
    "advocates for environmental policies": ["environmental"],
    "endorses digital privacy rights": ["privacy"],
    "supports healthcare reform": ["healthcare reform"],
    "champions sustainable practices": ["sustainable", "sustainability"],
    "favors data-driven governance": ["data-driven"],
    # preference: entertainment_preference
    "enjoys adventure documentaries": ["documentaries", "documentary"],
    "follows tech influencers": ["tech influencer", "influencer"],
    "watches health-related TV shows": ["tv shows", "health-related tv", "health topics"],
    "subscribes to outdoor photography channels": ["photography"],
    "engages with fitness apps entertainment": ["fitness app"],
    # preference: dietary_choice
    "prefers high-protein snacks": ["protein"],
    "favors organic produce": ["organic"],
    "chooses plant-based meals": ["plant-based"],
    "enjoys meal delivery kits": ["meal delivery", "meal kit"],
    "opts for gluten-free options": ["gluten"],
}

# Template rules: distinctive fixed wording of each tweet template, keyed by its opening words.
TEMPLATE_KEYWORDS: dict[str, list[str]] = {
    "I have always shown strong support": ["always shown strong support", "clearly reflect my stance"],
    "After the recent": ["after the recent", "become more vocal"],
    "My belief in": ["my belief in", "has been strengthened"],
    "In light of": ["in light of", "articulate my perspective"],
    "I just spent the weekend": ["spent the weekend", "surprisingly delicious"],
    "During my free time": ["during my free time", "game changer"],
    "If I'm not doing": ["if i'm not doing", "you can find me"],
    "Loving the thrill of": ["loving the thrill", "it's been great"],
}

_HYP_RE = re.compile(r'^If the "([^"]+)" of the given tweet is "(.*)", then it is ', re.S)


def _template_keywords(template: str) -> list[str]:
    t = template.strip().strip('"')
    for prefix, kws in TEMPLATE_KEYWORDS.items():
        if t.startswith(prefix):
            return list(kws)
    # Fallback: the longest literal stretch of the template between placeholders.
    parts = [p.strip(" ,.!?\"").lower() for p in re.split(r"\[[^\]]+\]", t)]
    return [max(parts, key=len)] if parts else []


def _rule_from_hypothesis(i: int, hyp: str) -> KnownRule:
    m = _HYP_RE.match(hyp)
    if not m:
        return KnownRule(id=f"r{i:02d}", description=hyp, features=[])
    feature, value = m.group(1), m.group(2)
    if feature == "template":
        kws = _template_keywords(value)
    else:
        kws = list(VALUE_KEYWORDS.get(value, [value.lower()]))
    return KnownRule(id=f"r{i:02d}_{feature}", description=hyp, features=kws)


def _render(text: str) -> str:
    t = text.strip()
    if len(t) >= 2 and t[0] == '"' and t[-1] == '"':
        t = t[1:-1].strip()
    return t


def load(variant: str | None, store: Path) -> Dataset:
    variant = variant or INFO.default_variant
    if variant not in _fetch.VARIANTS:
        raise ValueError(f"unknown hypobench variant {variant!r}; choose from {INFO.variants}")
    domain, sub = _fetch.VARIANTS[variant]
    raw = _fetch.raw_dir(Path(store))
    if not all((raw / rel).exists() for rel in _fetch.variant_files(variant)):
        _fetch.fetch(Path(store), [variant])

    vdir = raw / "synthetic" / sub
    meta = json.loads((vdir / "metadata.json").read_text())

    examples, seen, n_dup, n_conflict = [], {}, 0, 0
    for split in _fetch.SPLITS:
        d = json.loads((vdir / f"synthetic_{domain}_{split}.json").read_text())
        for j, (text, label) in enumerate(zip(d["text"], d["label"])):
            inp = _render(text)
            if inp in seen:
                n_dup += 1
                n_conflict += seen[inp] != label
                continue
            seen[inp] = label
            examples.append({"id": f"{variant}-{split}-{j:04d}", "input": inp, "label": str(label)})

    labels = sorted({e["label"] for e in examples})
    hyps = meta.get("ground_truth_hypotheses") or meta.get("gt_hypotheses") or []
    known = [_rule_from_hypothesis(i, h) for i, h in enumerate(hyps, 1)]
    n = len(examples)

    task, baseline_task = task_texts(domain, labels)
    return Dataset(
        name=f"hypobench:{variant}",
        labels=labels,
        task=task,
        baseline_task=baseline_task,
        examples=examples,
        split_seed=SPLIT_SEED,
        cost=None,
        sealed_size=min(600, int(n * 0.6)),
        known_rules=known,
        notes=(f"HypoBench synthetic {domain}, HF {_fetch.REPO_ID}@{_fetch.REVISION[:12]} "
               f"synthetic/{sub} (num_impactful_feature={meta.get('num_impactful_feature')}, "
               f"label_flipping_ratio={meta.get('label_flipping_ratio')}, "
               f"weight_dropout_ratio={meta.get('weight_dropout_ratio')}); "
               f"pooled train/val/test, {n} examples after dropping {n_dup} duplicate inputs "
               f"({n_conflict} with conflicting labels); {len(known)} published ground-truth "
               "hypotheses."),
    )
