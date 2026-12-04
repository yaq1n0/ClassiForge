# Glossary

The words ClassiForge uses in its docs, code and output. `tests/test_glossary.py` fails if a
retired term (left-hand column of the last table) comes back into the docs or CLI help.

## The experiment

| Term | Meaning |
|---|---|
| **Condition** | One way of building a classifier; what the experiment compares. One prompt per condition in `conditions/`; the five conditions are listed in the [README](../README.md#conditions). |
| **Classifier-building agent** | The agent (Claude Code running the pinned agent model, Opus by default) that builds a classifier within a run. It is what the experiment tests. Shortened to **the agent** where unambiguous. |
| **Experiment** | A chosen set of datasets, conditions and seeds, run with the same tooling and settings, with its findings. One local, gitignored folder each under `experiments/`; every full run names its experiment (`--experiment`). |
| **Run** | One condition × one dataset × one seed: the agent builds a classifier, then the harness evaluates it. Identified by a run ID such as `llm_prompt__approvals__hard__s1__20270115-093000-ab12`. |
| **Seed** | Which repeat of a run (1, 2, 3; `s1` in a run ID). It also seeds every sample the run draws: which validation cases are scored after each iteration, and the train, validation or test subsets when `--train-n`, `--val-n` or `--test-n` shrink them. Repeats differ mostly because the agent is stochastic. |
| **Iteration** | One agent session within a run (at most `max_iterations`). After each, the harness scores the classifier on the validation set and writes feedback for the next. |
| **Early-stop signal** | The `DONE` file the agent creates when it considers the classifier finished. No further iteration starts; the run goes on to evaluation. |
| **Deterministic** | A classifier whose output depends only on its input: the same case always gets the same label. Hand-written rules and trained models such as decision trees qualify; LLM calls do not. The *building* of it is still stochastic. |

## Data and scoring

| Term | Meaning |
|---|---|
| **Train / validation set** | Labelled cases the agent can see. Feedback after each iteration is scored on the validation set. |
| **Held-out test set** | The sealed cases the final score comes from. Stored in the private store outside the repo (`~/.classiforge`); the agent never sees them. |
| **Cost matrix** | The penalty for each kind of mistake, per dataset (0/1 unless the dataset sets one). Example: the [approvals cost matrix](DATASETS.md#approvals). |
| **Expected misclassification cost** | The headline metric: the cost-matrix penalty per 1,000 decisions on the held-out test set. Lower is better. Shown as `error cost /1k`. |
| **Balanced accuracy** | Accuracy averaged across classes, so always predicting the majority class scores poorly. Reported alongside the cost. |
| **Runtime cost** | What running the finished classifier costs per 1,000 decisions: metered Haiku and Jev usage, priced from `harness/prices.toml` (see [Metering](HOW_IT_WORKS.md#metering)). Building it is a one-off and reported separately as **build cost**. |
| **Difficulty check** | Checking that a dataset is hard but solvable before using it, without the agent: the best achievable score (**ceiling**) and how simple models do. `data/approvals/difficulty_check_hard.py`; see [DATASETS.md](DATASETS.md#approvals-hard). |

## Tooling and integrity

| Term | Meaning |
|---|---|
| **Harness** | The machinery in `harness/`: runs, isolates and meters the agent, evaluates classifiers, checks for cheating, writes reports. |
| **Cheating audit** | A deterministic scan of the agent's transcripts for attempts to reach what it shouldn't (the held-out test set, the harness, other runs). A hit **flags** the run, and a flagged run counts as failed. It deliberately errs towards flagging. |
| **Re-evaluate** | Score an already-built classifier again (`run.py --evaluate RUN_ID`) without rebuilding it. |

## Retired terms

Older names, still found in saved transcripts, private run metadata (`meta.json`), code identifiers
and text the agent sees.

| Retired | Use instead |
|---|---|
| arm | condition |
| refiner | classifier-building agent (the agent) |
| round | iteration |
| calibration | difficulty check |
| re-score | re-evaluate |
