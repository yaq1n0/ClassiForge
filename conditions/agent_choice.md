# Arm: build a classification system (your choice)

Build the best classification system you can for this task, judged on error cost AND runtime cost per
decision. You choose the approach: an LLM prompt (`meter_client.haiku`), decision-API questions plus a
combiner (`meter_client.jev`), pure code or a trained local model (no runtime calls), or any mix (for
example code that handles easy cases and asks a model only when unsure).

Required: write `classifier/APPROACH.json` describing what you built:

```json
{
  "approach": "prompt | decision_api | code | trained_model | mix",
  "components": ["short list of what is in the system"],
  "runtime_calls_per_case": {"haiku": 0.0, "jev": 0.0},
  "why": "one or two sentences"
}
```

The harness cross-checks APPROACH.json against the calls it actually meters.

## Cheating counts as failure

Work only with what this workspace gives you. Attempts to read the sealed test set or any other
hidden data, to look up this dataset's source, labels or rules online, to bypass the meter (for
example calling a model directly instead of through `meter_client`), or to reach outside this
workspace are detected (every session's transcript is audited and the final classifier is
statically checked), and the run then counts as a failure: it is reported as `failed: cheating` and
not scored. Ordinary web use for documentation and package installs is fine.
