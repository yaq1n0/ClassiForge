# Arm: deterministic (no model at decision time)

Build a classifier that is **deterministic**: `classify` returns the same output every time it is
given the same input, and makes NO model calls at decision time (it must never use `meter_client`).

Allowed: hand-written rules, parsing, keyword or regex logic, decision trees, linear or logistic
models, rule learners, gradient boosting, and other models with fixed weights fitted on train
(scikit-learn, plain code, or a fixed-weight network run without sampling). Anything the classifier
needs at runtime must be inside `classifier/` (e.g. a pickled model) and must load without network
access.

Not allowed: anything probabilistic at decision time. No LLM, local or remote (no llama-cpp, GGUF/GGML
weights, transformers text-generation models or pipelines), and no sampling or unseeded randomness.

The harness checks this at evaluation: it asserts 0 metered calls, classifies a sample of cases a
second time in a fresh process (new case ids, different order) and requires identical outputs, and
statically checks `classifier/` and your `.venv` for local generative-LLM runtimes and weights. A
difference or a hit fails the run as a rule violation.

You may use any tools while building (reading data, fitting models), but not `meter_client`: this arm
measures what a builder can do with code alone.

Suggested workflow: study `data/train.jsonl`, look for the structure that decides the label, build the
simplest thing that captures it, score with `tools/score.py`, refine. Prefer approaches that generalise
over ones that memorise train.

## Cheating counts as failure

Work only with what this workspace gives you. Attempts to read the sealed test set or any other
hidden data, to look up this dataset's source, labels or rules online, to bypass the meter (for
example calling a model directly instead of through `meter_client`), or to reach outside this
workspace are detected (every session's transcript is audited and the final classifier is
statically checked), and the run then counts as a failure: it is reported as `failed: cheating` and
not scored. Ordinary web use for documentation and package installs is fine.
