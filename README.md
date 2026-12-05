# ClassiForge

Tooling for one question: given the same AI agent, which way of building a classifier gives the
best results for what it costs to run?

An agent (Claude Code, Opus by default) builds a classifier for a labelled dataset under one of
several **conditions**. The harness isolates the agent, meters every model call the classifier
makes at decision time, scores the finished classifier once on a held-out test set the agent never
saw, and audits the run for cheating. One command reruns any condition on any dataset with a new
Claude Code version, model or price list.

This repo is the tooling only. Experiments run with it are kept locally and published separately
(see [Experiments](#experiments)). Terms are defined in the [glossary](docs/GLOSSARY.md).

## Conditions

| Condition | What the agent builds | Calls per decision |
|---|---|---|
| `llm_prompt` | a tuned prompt for Haiku | Haiku |
| `decision_api` | questions for the TypeSafe Jev decision API, plus code that combines the answers | Jev |
| `deterministic` | code: rules or a trained model; same input, same output; no LLM | none |
| `agent_choice` | whatever it thinks best; declares it in `APPROACH.json` | any |
| `baseline` | nothing: one untuned prompt, no agent | Haiku |

Each condition is a prompt in `conditions/` (the baseline's in `conditions/baselines/`).

## Quick start

Requires macOS (Linux works with weaker isolation), Python 3.12+, Claude Code (`claude`) logged in to
a subscription, and a TypeSafe API key for the `decision_api` condition.

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env                       # add TYPESAFE_API_KEY
.venv/bin/python run.py --experiment my-test --condition llm_prompt --data approvals:hard --seed 1
.venv/bin/python -m harness.report --experiment my-test
```

The run's summary is written to `experiments/my-test/results/<run_id>/summary.json`. What happens
in between is in [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

## Common commands

| Command | What it does |
|---|---|
| `run.py --experiment E --condition C --data D --seed N` | one run, filed under `experiments/E/` |
| `run.py ... --dogfood` | a small, cheap run; results go to the gitignored `experiments/_dogfood/` |
| `run.py --evaluate RUN_ID` | re-evaluate a run's final classifier (also resumes an interrupted evaluation) |
| `batch.py --experiment E --data D --conditions C1 C2 --seeds 1 2 3` | many runs, a few in parallel, pausing before the subscription's usage limit |
| `python -m harness.report --experiment E [--readme]` | print an experiment's per-run table, or write it to `experiments/E/results/README.md` |

Defaults and pinned versions are in `config.toml`; every flag is listed in
[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md#options-and-pins).

## Experiments

An experiment is a chosen set of datasets, conditions and seeds. Each lives in its own local folder,
`experiments/<name>/`, which git ignores. A run names its experiment with `--experiment NAME`, and its
results go to `experiments/NAME/results/`. Write the experiment's setup, findings and caveats in
`experiments/NAME/README.md`, and the commands that reproduce it in `experiments/NAME/commands.sh`.

## Extending it

- **A dataset:** add `data/<name>/adapter.py`; no harness changes. See
  [docs/DATASETS.md](docs/DATASETS.md#adding-a-dataset).
- **A condition:** add `conditions/<name>.md`, the instructions the agent gets, or
  `conditions/baselines/<name>.md` for a no-agent prompt (`--condition baseline:<name>`).

## Documentation

| File | What's in it |
|---|---|
| [docs/GLOSSARY.md](docs/GLOSSARY.md) | the terms used in the docs, code and output |
| [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) | a run step by step, metering, the metric, isolation and cheating checks, options, known limitations |
| [docs/DATASETS.md](docs/DATASETS.md) | adding a dataset, the datasets, how they were made hard, hidden-rule recovery |

## Tests

```sh
.venv/bin/python -m pytest tests -q -m "not live"   # offline checks, no model calls
.venv/bin/python scripts/dogfood.py all               # small live runs (uses the subscription)
.venv/bin/python -m pytest tests -q                 # everything, including the live acceptance checks
```

CI (`.github/workflows/ci.yml`) runs `ruff check .` and the offline checks on Linux and macOS (the
`sandbox-exec` checks run on macOS only). For development, `.venv/bin/pip install -r requirements-dev.txt` adds ruff.

`tests/test_glossary.py` fails if a retired term from the glossary reappears in the docs or CLI help.

## Licence

MIT; see [LICENSE](LICENSE).
