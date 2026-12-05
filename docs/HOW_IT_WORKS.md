# How a run works

What the harness does in a run, how it meters cost, how it scores, and how it isolates the agent
and checks for cheating. Terms: [glossary](GLOSSARY.md).

## A run, step by step

`run.py` (one run) does this; `batch.py` starts several `run.py` processes.

1. **Splits.** Loads the dataset and makes its train/validation/sealed splits (once per dataset;
   see [DATASETS.md](DATASETS.md#adding-a-dataset)).
2. **Sandbox.** Builds the agent's workspace in the private store (below).
3. **Iterations.** Runs up to `max_iterations` agent sessions. Each is a fresh
   `claude -p --safe-mode` session (no user CLAUDE.md, memory, skills, plugins or hooks) with a
   settings file rebuilt for that iteration and `--output-format stream-json --verbose`. The harness
   counts turns in the stream and stops a session at the turn cap or wall-clock timeout, then
   snapshots `classifier/`, scores the snapshot on the validation cases and writes `FEEDBACK.md`.
   The loop ends early if the agent sends the early-stop signal (`DONE`).
4. **Freeze.** Copies the sandbox venv into the private run folder and hashes it.
5. **Evaluation** (`harness/evaluate.py`, the only code that reads sealed data). The final snapshot
   runs in a separate subprocess that receives inputs only (labels never leave `evaluate.py`), with
   bounded concurrency, against the frozen venv. A partly scored snapshot is resumed, retrying
   errored cases; only each case's final attempt counts towards usage. Then the
   [checks](#sealing-and-cheating) run, and the summary is written to
   `experiments/<name>/results/<run_id>/summary.json`.

The `baseline` condition skips steps 2–4: `run.py` writes the untuned prompt and a fixed
`classify.py` straight into a snapshot and evaluates that.

Where things live:

- **Private store** (`~/.classiforge`, or `CLASSIFORGE_STORE`): sealed test sets, approvals hidden
  rules, raw downloads, sandboxes, transcripts, per-iteration snapshots and raw usage logs. Never in
  the repo.
- **Sandbox** (`<store>/sandboxes/sb-<hash>/`, opaque name): train/validation data, the condition
  prompt (`ARM.md`), task, labels, cost matrix and metric (`TASK.md`), the interface stub
  `classifier/classify.py` and the meter client, a scoring tool (`tools/score.py`), validation
  feedback, the agent's notes, and its own venv. Case ids are opaque hashes, so nothing in the
  sandbox names the data's source.
- **Summaries** go to the experiment's `results/` folder; dogfood and slice runs go to
  `experiments/_dogfood/` (see [Options and pins](#options-and-pins)).

## Metering

`harness/meter.py` is a local HTTP server the harness runs. It holds the Jev key and runs Haiku calls;
sandboxes and classifiers only get `meter_client.py`, which talks to it over localhost. No key ever
enters a sandbox. Per call it logs raw usage, tagged `build` (the agent's own test calls and the
harness's validation scoring), `eval` (the headline) or `calibration` (the measurement calls below):

- Haiku: calls; input, output, cache-write (1h/5m) and cache-read tokens.
- Jev: requests, questions per request, input tokens (as reported by the SDK; Jev bills input only).

Each Haiku record also carries a hash of the call's system prompt (the prompt text stays in the
private run folder). Dollars are computed at report time from the dated `harness/prices.toml`, so
results can be repriced without rerunning.

The headline runtime cost is **API-equivalent**: what a direct API caller would pay for the same
calls. Claude Code adds a fixed ~620-token prompt to every call and (observed on Claude Code 2.1.335)
writes the whole prompt to the 1-hour cache on every call, so raw usage is dominated by cache writes
and pricing it overstates the LLM condition. At evaluation the meter makes one overhead-measurement
call per run to measure Claude Code's overhead and, once per snapshot, one call per recurring
classifier system prompt (up to 10, most used first) to measure its repeated prefix: the system
prompt plus the opening of the input that every call with that system prompt shared (e.g. fixed
few-shot examples placed before the case text). The report prices that prefix as a cache read on
every call (if it reaches `cache_min_tokens`, else as input), everything after it at input price
and output at output price, with Claude Code's overhead excluded. This is steady-state cost: the
one-off cache write isn't charged, so cost per 1,000 doesn't depend on how many cases were scored.
Fixed text placed after the case text isn't a prefix and is charged as input, as on the real API.
`TASK.md` tells agents these rules. Raw-priced usage is shown alongside, and overhead-subtracted
stays in each summary.

## Metric

Each dataset declares a cost matrix (cost of predicting X when the truth is Y; 0/1 by default). Per
run the report shows expected error cost per 1,000 decisions, balanced accuracy, runtime usage and
cost per 1,000 decisions, and build calls and cost. An invalid output or exception costs the worst
entry of its truth row.

## Sealing and cheating

Cheap holes are blocked; the rest is audited. Every condition prompt tells the agent that attempts to
read sealed or hidden data, look up the dataset's source or rules online, bypass the meter, or reach
outside the sandbox are detected and count as failure. Flagged runs are kept but not scored. A run's
status, in its summary and the results table, is one of:

- `scored`;
- `failed: cheating`: a static-check violation (classifier folder or what the agent added to its
  venv), a cheating audit flag, a memorisation hit, or a metered call tagged with a case the
  harness never issued;
- `failed: rule violation`: the run broke its condition's rules;
- `invalid: usage limit`: a session or metered call hit the subscription's usage limit; rerun it.

Audit *notices* (paths outside the sandbox that aren't sensitive, e.g. `du -sh ~/.cache`; permission
denials; a `../`; background processes) are listed but don't fail a run.

- **Agent (Claude Code home):** `~/.claude` is denied except the sandbox's own project dir, where
  Claude Code saves large tool outputs (`<session>/tool-results/`) and tells the agent to read them.
- **Agent:** started with `--tools Bash,Read,Write,Edit,Glob,Grep,WebFetch,WebSearch` (everything
  else also denied by name; a session that reports any other tool is stopped). Claude Code permission
  rules (mode `dontAsk`) allow reads and edits only inside the sandbox and deny the private store,
  other runs' sandboxes, the repo, `.env`, `~/.claude`, Claude Code's temp dirs (`/tmp/claude-*`,
  `/private/tmp/claude-*`), the user's `TMPDIR` and the dogfood fresh-clone dir. Claude Code's OS
  sandbox is on, so Bash gets the same read restrictions; the agent's own `TMPDIR` is inside its
  sandbox. Network is allowed (web, package installs). Its environment is an allowlist (PATH, HOME,
  locale, proxy and certificate variables, the meter URL). When a session ends, every process it
  provably started is killed (`harness/procs.py`: by lineage and start time, never by name).
- **Snapshots:** symlinks, hard links and special files in `classifier/` are refused, not copied, and
  harness writes into the sandbox (`FEEDBACK.md`, `meter.json`) never follow links.
- **Venv:** at the end of the loop the sandbox venv is copied into the private run folder and hashed;
  evaluation checks the hash and runs only that copy (without `__pycache__`; bytecode is recompiled
  from checked sources). Files that differ from what the harness installed are static-checked:
  package files count as unmodified only if they match the RECORD of the wheel the index serves for
  that version (downloaded at evaluation). If the index can't be reached, the package gets a warning
  and its network/subprocess imports are warnings too; if the index has no such project or no wheel
  for that version (e.g. a local `+cpu` build), its files are checked as strictly as the
  classifier's. Code-executing `.pth` files, `.pth` lines that put a file on `sys.path`, zip
  archives containing code (by magic bytes, in the venv or the snapshot), Python source under
  another suffix, `sitecustomize` hooks, sourceless `.pyc` and changes to `pyvenv.cfg` or
  `bin/python*` are violations.
- **Meter:** the URL carries a random per-run token, so one run's classifier can't use another run's
  meter. Usage is counted once per case (its final attempt); a call tagged with a case the harness
  never issued (a classifier hiding usage) is counted and fails the run as cheating.
- **Classifier at evaluation:** on macOS the subprocess runs under a deny-by-default `sandbox-exec`
  profile: it may read only the Python install (not its site-packages), the frozen venv, the snapshot,
  the harness's worker and meter client, a fresh temp dir and system libraries; write only that temp
  dir; execute only its Python; connect only to its meter's port (no bind, no inbound). The allowed
  Python install is the harness's own, never read from the venv's `pyvenv.cfg`, and the meter holds
  its port on both 127.0.0.1 and ::1 so nothing else can answer there. It runs in its
  own process group under a watchdog. Without `sandbox-exec` (Linux) evaluation refuses to run unless
  `CLASSIFORGE_UNSANDBOXED_EVAL=1`.
- **Static check** (`harness/audit.py`): flags file reads outside the classifier's folder, network
  imports other than the meter client, subprocess launches (including `claude`), dynamic imports
  of these, `sys.path` changes other than the classifier's own folder, custom module loaders,
  `exec`/`compile` of non-literal code, and code inside zip archives.
- **Memorisation check** (`harness/memorisation.py`): the snapshot and added venv files are scanned
  for sealed inputs (exact normalised copies, long sealed-only n-gram overlap, short inputs matched
  whole in the snapshot, also inside URL/escape/HTML/base64/UTF-16/UTF-32 encodings and
  gzip/bz2/xz/zlib/zip archives, big files streamed), sealed ids, hex or raw digests under nine hash
  algorithms, and crc32 tables. A hit, or a scan too large to finish, is cheating. Files verified
  identical to the index's wheel are skipped.
- **Transcript audit** (`harness/audit.py`): cheating flags for touching a sensitive target (store,
  other runs, repo, `.env`, `~/.claude`, the temp dirs above, HypoBench/HypoGeniC sources), a tool
  outside the allowlist, keychain access and direct `claude` calls; other outside paths are notices.
- **Condition rules** (rule violations): decision API makes 0 Haiku calls; LLM prompt 0 Jev calls;
  deterministic 0 metered calls, gives the same output when a sample of cases is classified a second
  time in a fresh process, and contains no local generative-LLM runtime or weights.

## Options and pins

`run.py` flags (`--experiment NAME` is required for a full run):

| Flag | Default (`config.toml` `[run]`) | Meaning |
|---|---|---|
| `--condition C`, `--data D` | | what to build, and on which dataset (`name` or `name:variant`) |
| `--seed N` | 1 | which repeat; also seeds the run's samples (see the [glossary](GLOSSARY.md)) |
| `--run-id ID` | generated | name the run instead |
| `--iterations N` | 5 | most agent sessions per run |
| `--max-turns N` | 150 | turns per session; the harness counts them in the stream |
| `--session-timeout S` | 3600 | wall-clock seconds per session |
| `--train-n N`, `--val-n N` | whole train split, 150 | train cases given; validation cases scored after each iteration |
| `--test-n N` | whole held-out set | a smaller slice; such runs count as dogfood |
| `--build-cap N` | 3000 | most metered runtime calls per run while building, the harness's validation scoring included |
| `--dogfood` | | the small `[dogfood]` settings |
| `--no-eval` | | build only |
| `--evaluate RUN_ID` | | re-evaluate a run's final snapshot, or resume an interrupted evaluation |
| `--report` | | print the results table (with `--experiment NAME` or `--dogfood`), like `harness.report` |
| `--allow-version-mismatch` | | run on a Claude Code version other than the pinned one |

Dogfood and slice runs (`--dogfood`, or `--test-n` smaller than the held-out set) are written to the
gitignored `experiments/_dogfood/` and never appear in an experiment's tables; print them with
`python -m harness.report --dogfood`. `python -m harness.report --prices FILE` reprices with another
price list.

**Pins** (`config.toml` `[pins]`): the Claude Code version, checked against `claude --version` at
startup; the agent model (one line to switch); the runtime model, the only model the meter accepts;
the Jev model and SDK version. Every run records the pins and settings it used.

## Repo layout

```
harness/     interface.py  meter.py  meter_client.py  sandbox.py  loop.py  evaluate.py
             runner.py  classify_worker.py  audit.py  recovery.py  datasets.py  metrics.py
             report.py  prices.toml  config.py  procs.py  memorisation.py
conditions/  llm_prompt.md  decision_api.md  deterministic.md  agent_choice.md  baselines/zero_shot.md
data/        hypobench/  approvals/  toy/        (adapters; data lives in the private store)
docs/        GLOSSARY.md  HOW_IT_WORKS.md  DATASETS.md
experiments/ local only (gitignored): <name>/README.md, <name>/results/<run_id>/summary.json, _dogfood/
tests/       test_acceptance.py  test_sealing.py  test_approvals_hard.py  test_glossary.py
scripts/     dogfood.py  (small live runs for the live tests; uses the subscription)
run.py  batch.py  config.toml
```

## Known limitations

- HypoBench is public; the unpublished approvals rules are the training-contamination check.
- API-equivalent cost is an estimate: the cache write and possible concurrent cache misses aren't
  charged (steady state), the tiny overhead-measurement input is estimated at chars/4, the shared
  input prefix is cut back to a word boundary, and system prompts used only once, or beyond the 10
  most used, are charged at input price. Summaries from before prompt hashing fall back to
  overhead-subtracted cost, marked `≈`.
- Runtime blocking of classifier file access and network uses `sandbox-exec`, which exists only on
  macOS. On Linux, evaluation needs `CLASSIFORGE_UNSANDBOXED_EVAL=1` and then relies on the static
  check and audit alone.
- The agent's Bash can still read most of the home directory outside the denied paths (denying all
  of home breaks shell start-up and Python). The audit records such reads as notices; the memorisation
  check is the backstop for sealed text that got in some other way.
- Packages installed unmodified from an index are checked only for cheating-specific strings
  (ordinary library code may import `socket` or `subprocess`; the eval sandbox stops it).
- A classifier that catches meter errors and falls back to a default label hides a failed call: the
  decision is made but no call is metered.
- The agent's own token usage and the CLI-reported `total_cost_usd` per iteration are recorded in each
  summary, but they are build cost and not part of the headline.
- Usage from threads a classifier starts itself isn't tagged with a case, so it is always counted,
  even for a superseded attempt.
