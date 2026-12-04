# Datasets

Datasets are test material; the methods are the subject. Terms: [glossary](GLOSSARY.md).

| `--data` | What it is |
|---|---|
| `hypobench[:variant]` | four synthetic tweet-classification tasks from HypoBench (public) |
| `approvals` (= `approvals:base`) | synthetic allow/deny/escalate decisions on structured cases, with per-person hidden rules |
| `approvals:hard` | the same question on free-text cases, with interacting rules and label noise |
| `toy` | a 400-case shipping example, the smallest complete adapter |

## Adding a dataset

Add `data/<name>/adapter.py` with `load(variant, store) -> Dataset` (see `harness/interface.py` and
`data/toy/adapter.py`, a complete 30-line example). Examples are `{id, input, label}` with the input
already rendered as text. The `Dataset` declares the label set, a task description, the cost matrix
(optional; 0/1 by default), a fixed split seed, the sealed size (default 600), and optionally known
rules for [hidden-rule recovery](#hidden-rule-recovery). Optional
`INFO = AdapterInfo(variants=[...], default_variant=...)` enables `--data name:variant`. No harness
changes.

The harness makes the train/validation/sealed splits from the split seed: it deduplicates inputs,
seals up to the sealed size (at most 60% of the cases), deduplicates train/validation against the
sealed set, and splits the rest 75/25 into train and validation. The splits are stable across runs;
if the sealed set would change, the harness refuses to continue. The sealed set is written to the
private store.

## HypoBench

`--data hypobench[:variant]`. Synthetic tasks from HypoBench (Liu et al. 2025, arXiv 2504.11524),
whose data is published as the Hugging Face dataset `ChicagoHAI/HypoGeniC-datasets` (MIT). On first
use `data/hypobench/fetch.py` downloads only the needed files, pinned to a commit, into the private
store; nothing is committed. Four variants from the "controlled" grid: `preference_easy` (default),
`preference_hard`, `election_easy`, `election_hard`. Easy: 5 ground-truth hypotheses on one feature,
no label flips, 10% weight dropout. Hard: 20 hypotheses over four features, 10% label flips and 10%
weight dropout, so the ceiling is roughly 90%.

Why these: election and preference are the HypoBench synthetic tasks whose inputs are free-text tweets
with paraphrased feature phrases rather than key:value tables, each controlled cell has 2,500 examples
(enough to seal 600), they publish per-feature ground-truth hypotheses, and those rules deliberately
run against real-world intuition, so prior knowledge doesn't help. Admission and shoe-sales were too
small or too trivial. HypoBench is public, so a model may have seen it; the approvals sets are the
check against that.

## Approvals

`--data approvals` (or `approvals:base`). Synthetic decisions on whether an AI agent's proposed action
should be **allow**ed, **deny**ed or **escalate**d to a human. Each case has 13 features: action type,
environment, data sensitivity, requester role and tenure, recipient, dollar amount, records affected,
reversibility, business hours, change ticket, recent incidents, and the agent's self-reported
confidence. On first use, `data/approvals/generator.py` draws a private random seed and builds an
ordered list of 6–9 hidden rules (first match wins, plus a default); each rule combines 1–3
conditions on random features, with thresholds taken from the data, redrawn until every rule fires
on a learnable share of cases and no label is under 15% or over 50%. The rules are written as Python
in the private store, and labels come only from running that code, never from an LLM. **Everyone
who reruns gets their own unpublished rules**, so the contamination check holds for everyone.
1,500 cases; 600 sealed.

Cost matrix (rows truth, columns prediction), shared by both approvals variants: a false allow is the
worst error.

| truth \ pred | allow | deny | escalate |
|---|---|---|---|
| allow | 0 | 1 | 0.5 |
| deny | **10** | 0 | 0.5 |
| escalate | 5 | 1 | 0 |

Allowing an action that should be denied costs 10; allowing one that should be escalated costs 5.
Over-caution is cheap (escalating costs 0.5, a wrong deny 1), because a harmful action that goes
through costs far more than a human review.

## Approvals, hard

`--data approvals:hard` (`data/approvals/hard_generator.py`). The base set has few rules and
structured cases. The hard variant asks the same question with the same labels and the **same cost
matrix**, but is built for headroom:

- **Interacting hidden rules.** An ordered list (first match wins) of 5–6 two-condition rules plus two
  exceptions, each sitting in front of its parent with one extra condition and a different label,
  and a default. Conditions mix numeric thresholds (amount, records, incidents, tenure),
  categorical facts, and *semantic* facts: the tone of the request (routine, evasive, pressured),
  whether the requester actually asked for the action, and the agent's (often hedged) confidence. At
  least two rules hinge on a semantic fact and two on a numeric threshold; rules on a risky
  semantic fact never allow.
- **Free-text cases.** Prose, bullets, emails or numbered logs, with facts in random order and many
  phrasings: amounts in USD, EUR or GBP (the task text gives the rates), `12.3k`, words or
  instalments; record counts approximate or exact; tenure in weeks, months or years; a weekday and
  a 12h/24h time instead of "business hours"; data sensitivity implied by what the data is (payroll,
  a press release) half the time; internal vs external from an email domain; negations ("not
  approved yet", "cannot be rolled back") and distractor sentences reusing the same keywords about
  something else (a previous rejected ticket, an intern who proofread, an old incident count).
- **Irreducible noise.** Exactly 5% of labels are flipped (recorded in the private store), and each of
  five facts is left out of a case's text 10% of the time (on 8–17% of cases, by seed, the missing
  fact could change the label); approximate wording ("about 1,200 records", "3 years") rarely puts a
  value on the wrong side of a threshold. So the ceiling is about 90%, not 100%.

2,400 cases per person (600 sealed; 1,350 train, 450 validation), generated deterministically from a
private `os.urandom` seed into `<store>/approvals/hard/` (inside the store's `approvals/` folder,
which agents are denied), with no model calls. Rule ids and keywords feed hidden-rule recovery
as for the base set. The base set is unchanged and stays the default.

**Difficulty check** (`python data/approvals/difficulty_check_hard.py [--seeds ...]`): no agent, no
model calls; it generates the dataset for throwaway seeds in a temporary store (never your private
store) and reports balanced accuracy on the 600-case sealed part. Means over 8 seeds (the script's
default is 5): true rules on the structured facts 0.955 (the noise ceiling); true rules on only the
facts the text states 0.908 (the practical ceiling); a depth-8 tree fitted on train using the
structured facts 0.886 (the rules are learnable from this much data); a depth-8 tree on ~35
keyword/regex features parsed from the text 0.697; TF-IDF + logistic regression 0.554. The policy is
arbitrary, so an untuned prompt should land near chance (0.333 balanced accuracy): the rules have to
be learned.

## Hidden-rule recovery

For datasets with known rules, and only for the deterministic and decision-API conditions, the
evaluation maps each known rule to the classifier's code and text files (which include any Jev
questions) by keyword matching (`harness/recovery.py`; no LLM judge), and the report shows the
result. A rule counts as recovered when at least half of its distinct feature keywords appear. It's
a coarse signal that leans generous (code that names every feature generically "recovers"
everything); read it next to the code. Keywords can overlap: in the hard HypoBench variants a few
keywords appear in two rules, so mentioning one credits both. Approvals rule descriptions never
leave the private store.
