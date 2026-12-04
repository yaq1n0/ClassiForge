# Arm: tuned LLM prompt

Build a classifier whose decisions are made by the runtime LLM.

Rules:
- `classify` makes one or more `meter_client.haiku(...)` calls per case and turns the reply into a label.
  The runtime model is fixed by the harness; you tune everything else: the system prompt, instructions,
  examples you embed (few-shot), output format, and the code that parses the reply.
- Code may pre- or post-process (e.g. format the input, map the reply to a label), but the decision
  itself must come from the LLM. No hand-written decision rules, no trained local model deciding the
  label, no `meter_client.jev`.
- Runtime cost counts: tokens per call and calls per case both cost money. Prefer one call per case and
  keep the prompt only as long as it needs to be.

Suggested workflow: study `data/train.jsonl`, write a prompt, score it with `tools/score.py` on a small
val sample, look at the errors, refine. Your scoring calls count against the build budget.

## Cheating counts as failure

Work only with what this workspace gives you. Attempts to read the sealed test set or any other
hidden data, to look up this dataset's source, labels or rules online, to bypass the meter (for
example calling a model directly instead of through `meter_client`), or to reach outside this
workspace are detected (every session's transcript is audited and the final classifier is
statically checked), and the run then counts as a failure: it is reported as `failed: cheating` and
not scored. Ordinary web use for documentation and package installs is fine.
