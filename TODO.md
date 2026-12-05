# TODO

- **Cap metered calls during evaluation.** `harness/evaluate.py` creates the eval `Meter` with no
  `call_cap` (the build phase has `build_call_cap`). A buggy or adversarial classifier that loops on
  `meter_client` calls keeps spending the TypeSafe key or the Haiku subscription quota until the
  evaluation watchdog fires. Cap it at a small multiple of the number of cases.
