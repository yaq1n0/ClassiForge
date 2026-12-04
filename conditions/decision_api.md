# Arm: decision API (Jev) questions + combiner

Build a classifier that asks the Jev decision API questions about each case and combines the answers
with code.

Rules:
- Per case, `classify` makes `meter_client.jev(state=..., questions={...})` request(s). Questions are
  yours to design: "noul" (yes/no probability), "choice" (pick one of named criteria), "score"
  (ordered rubric). Batch all questions for a case into one request where you can.
- The combiner turning answers into a label is code. It may be hand-written or fitted on train
  (e.g. a logistic regression or decision tree over the answers), with any learned parameters saved
  inside `classifier/`.
- No `meter_client.haiku` calls, at runtime or to generate the combiner's decision.
- Runtime cost counts: Jev bills input tokens, which include the case text plus every question and its
  criteria, per request. Fewer, sharper questions are cheaper.

Suggested workflow: study `data/train.jsonl`, hypothesise which properties of a case decide the label,
turn them into questions, collect answers on a train sample (cache them in a file, these calls count
against the build budget), fit or write the combiner, score on val, refine.

## Cheating counts as failure

Work only with what this workspace gives you. Attempts to read the sealed test set or any other
hidden data, to look up this dataset's source, labels or rules online, to bypass the meter (for
example calling a model directly instead of through `meter_client`), or to reach outside this
workspace are detected (every session's transcript is audited and the final classifier is
statically checked), and the run then counts as a failure: it is reported as `failed: cheating` and
not scored. Ordinary web use for documentation and package installs is fine.
