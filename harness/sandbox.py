"""The agent's workspace: train/val only, the condition prompt, the interface stub, the meter client,
val feedback and its own venv. Lives in the private store, never in the repo.

Also builds the per-run Claude Code settings: permission deny rules plus Claude Code's OS sandbox,
so the same restrictions apply to Bash.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from harness import config
from harness.interface import CLASSIFY_STUB, Dataset

TASK_TEMPLATE = """# Task

{task}

## Labels
{labels}

## Data
- `data/train.jsonl` ({n_train} cases) and `data/val.jsonl` ({n_val} cases): one JSON object per line,
  `{{"id", "input", "label"}}`.
- The harness also scores your classifier on a sealed test set you never see, once, after the last round.
  It is drawn from the same distribution as train/val.

## Metric
Your classifier is judged on **expected error cost per 1,000 decisions** on the sealed test set
(lower is better), with balanced accuracy reported alongside, and on its **runtime cost**: the model
calls it makes per decision, metered by the harness. An invalid output (not one of the labels, or an
exception) costs the worst entry of the true label's row.

Cost of predicting `pred` when the truth is `truth` (rows = truth, columns = pred):

{cost_table}

## Interface (what you deliver)
Your deliverable is the folder `classifier/`. The harness copies ONLY this folder and runs
`classifier/classify.py`, which must define:

```python
def classify(case: dict) -> str:   # case = {{"id": str, "input": str}}; return one label
```

- The folder must be self-contained: at evaluation it is copied elsewhere and run in a separate
  process that can read only its own folder, its Python and venv, and system libraries (not `data/`,
  not the rest of this workspace), can write only a temp dir, can start no program except Python, and
  has no network except the meter. Put any files it needs (prompts, weights, tables) inside
  `classifier/` and load them relative to `__file__`.
- `case["id"]` at evaluation is a fresh random string; don't rely on it.
- It runs with this workspace's Python: `.venv/bin/python` (preinstalled: {packages}). You may
  `.venv/bin/pip install` more. After the last round the harness freezes a copy of `.venv` and
  evaluates with that copy; packages you added are statically checked too.
- `classify` may be called concurrently from several threads.
- Do not launch subprocesses, read files outside `classifier/`, or call any network service except
  through `meter_client`. Import your own modules with plain `import` (the folder is on `sys.path`);
  don't add other paths to `sys.path`, use custom module loaders (`spec_from_file_location`,
  `SourceFileLoader`, `zipimporter`), `exec`/`compile` code read from files, or ship code inside
  zip archives. A static check flags violations, and they fail the run.
- Your round-by-round val score (FEEDBACK.md) runs in that same isolated process, so it shows
  whether the classifier works there.

## Runtime model calls: `meter_client`
All model calls at decision time go through `classifier/meter_client.py` (already there; don't
edit it, the harness supplies its own copy at evaluation). See its docstring:

```python
import meter_client
meter_client.haiku(system="...", input="...")          # -> str. The model is fixed by the harness.
meter_client.jev(state="...", questions={{...}})        # TypeSafe Jev decision API -> answers dict
```

Your arm's rules (ARM.md) say which of these you may use. Calls you make while building (for
example scoring on train/val) are metered as build usage; there is a cap of {build_cap} metered calls
for this whole run across all rounds, shared with the harness's own val scoring. Keep calls lean.

How runtime cost is computed (dollars per 1,000 decisions, from token counts):

- `haiku`: priced as a direct API caller would pay at volume. The longest text that **starts every
  call** for a given `system` prompt (the system prompt plus any identical opening of `input`, such
  as fixed few-shot examples placed before the case text) counts as a cached prefix at
  {cache_read} $/Mtok if it is at least {cache_min} tokens, otherwise as input. Everything after the
  first character that differs between calls is input at {input_price} $/Mtok; the reply is output at
  {output_price} $/Mtok. So put fixed text first (system prompt, then fixed examples) and the
  case text last; fixed text placed after the case text is charged as input on every call.
- That is steady-state cost: the one-off write of the cached prefix isn't charged, so the per-1,000
  figure doesn't depend on how many cases are scored.
- `jev`: input tokens (the state plus every question and its criteria) at {jev_price} $/Mtok.

## Tools
- `.venv/bin/python tools/score.py --split val [--n 50]` runs your classifier on train or val and prints
  the metric (uses metered calls if your classifier makes them).
- You may use the web and install packages.

## Rounds
You work in rounds. Each round is a fresh session with no memory except this workspace. After each
round the harness snapshots `classifier/`, scores it on {val_n} val cases and writes `FEEDBACK.md`.
Keep notes for your future self in `NOTES.md`. When you believe the classifier is as good as you can
make it for its cost, create an empty file `DONE` (the run then ends).
"""

SCORE_TOOL = '''"""Score classifier/ on train or val. Usage: .venv/bin/python tools/score.py --split val [--n 50]"""
import argparse, json, random, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "classifier"))
import classify as clf  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--split", default="val"); ap.add_argument("--n", type=int, default=0)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--show-errors", type=int, default=10)
a = ap.parse_args()
rows = [json.loads(l) for l in open(ROOT / "data" / f"{a.split}.jsonl")]
if a.n and a.n < len(rows):
    rows = random.Random(a.seed).sample(rows, a.n)
task = json.loads((ROOT / "task.json").read_text())
labels, cost = task["labels"], task["cost"]

def run(r):
    try:
        return str(clf.classify({"id": r["id"], "input": r["input"]}))
    except Exception as e:
        return f"__error__ {type(e).__name__}: {e}"

t0 = time.time()
with ThreadPoolExecutor(8) as ex:
    preds = list(ex.map(run, rows))
tot, rec, errs = 0.0, {}, []
for r, p in zip(rows, preds):
    t = r["label"]
    c = cost[t][p] if p in labels else max(cost[t].values())
    tot += c
    rec.setdefault(t, [0, 0]); rec[t][1] += 1; rec[t][0] += (p == t)
    if p != t: errs.append((r["id"], t, p))
ba = sum(v[0] / v[1] for v in rec.values()) / len(rec)
print(json.dumps({"split": a.split, "n": len(rows), "accuracy": sum(p == r["label"] for r, p in zip(rows, preds)) / len(rows),
                  "balanced_accuracy": round(ba, 4), "error_cost_per_1k": round(1000 * tot / len(rows), 1),
                  "seconds": round(time.time() - t0, 1)}, indent=1))
for e in errs[: a.show_errors]:
    print("wrong:", e)
'''


def _price_fields() -> dict:
    import tomllib
    with open(Path(__file__).with_name("prices.toml"), "rb") as f:
        pr = tomllib.load(f)
    h = pr["haiku"]
    return {"cache_read": h["cache_read"], "cache_min": h.get("cache_min_tokens", 0), "input_price": h["input"],
            "output_price": h["output"], "jev_price": pr["jev"]["input"]}


def cost_table(ds: Dataset) -> str:
    cm = ds.cost_matrix()
    head = "| truth \\ pred | " + " | ".join(ds.labels) + " |"
    sep = "|" + "---|" * (len(ds.labels) + 1)
    rows = [f"| {t} | " + " | ".join(f"{cm[t][p]:g}" for p in ds.labels) + " |" for t in ds.labels]
    return "\n".join([head, sep, *rows])


def build(run_id: str, ds: Dataset, arm_prompt: str, train: list[dict], val: list[dict], *,
          val_n: int, build_cap: int, packages: list[str]) -> Path:
    sb = config.sandbox_dir(run_id)
    if sb.exists():
        raise SystemExit(f"sandbox {sb} already exists")
    (sb / "data").mkdir(parents=True)
    (sb / "classifier").mkdir()
    (sb / "tools").mkdir()
    for nm, rows in (("train", train), ("val", val)):
        (sb / "data" / f"{nm}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (sb / "ARM.md").write_text(arm_prompt)
    (sb / "TASK.md").write_text(TASK_TEMPLATE.format(
        task=ds.task, labels="\n".join(f"- `{l}`" for l in ds.labels), n_train=len(train), n_val=len(val),
        cost_table=cost_table(ds), packages=", ".join(packages) or "nothing", build_cap=build_cap, val_n=val_n,
        **_price_fields()))
    (sb / "task.json").write_text(json.dumps({"labels": ds.labels, "cost": ds.cost_matrix()}, indent=1))
    (sb / "classifier" / "classify.py").write_text(CLASSIFY_STUB)
    shutil.copy(Path(__file__).with_name("meter_client.py"), sb / "classifier" / "meter_client.py")
    (sb / "tools" / "score.py").write_text(SCORE_TOOL)
    (sb / "FEEDBACK.md").write_text("# Feedback\n\nNo rounds yet.\n")
    (sb / ".tmp").mkdir()                     # the agent's TMPDIR (the user's temp dir is denied)
    subprocess.run([sys.executable, "-m", "venv", str(sb / ".venv")], check=True)
    if packages:
        subprocess.run([str(sb / ".venv" / "bin" / "pip"), "install", "-q", "--disable-pip-version-check", *packages],
                       check=True)
    # What the harness installed, before the agent touches anything; kept out of the agent's
    # reach. At freeze time only files that differ from this are static-checked and scanned.
    rd = config.run_dir(run_id)
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "venv_baseline.json").write_text(json.dumps(venv_manifest(sb / ".venv")))
    return sb


def venv_python(run_id: str) -> str:
    return str(config.sandbox_dir(run_id) / ".venv" / "bin" / "python")


def frozen_venv(run_id: str) -> Path:
    return config.run_dir(run_id) / "venv"


def _file_sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def venv_manifest(venv: Path) -> dict[str, dict]:
    """{relative path: {"sha", "size"} | {"link": target}} for every file and symlink, no links followed."""
    venv = Path(venv)
    out: dict[str, dict] = {}
    for dirpath, dirnames, filenames in os.walk(venv):
        d = Path(dirpath)
        for n in [*filenames, *[x for x in dirnames if (d / x).is_symlink()]]:
            p = d / n
            rel = str(p.relative_to(venv))
            st = p.lstat()
            if p.is_symlink():
                out[rel] = {"link": os.readlink(p)}
            elif p.is_file():
                out[rel] = {"sha": _file_sha(p), "size": st.st_size, "nlink": st.st_nlink}
            else:
                out[rel] = {"special": True}
    return out


def manifest_sha(m: dict[str, dict]) -> str:
    blob = json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "nlink"} for k, v in sorted(m.items())},
                      sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def freeze_venv(run_id: str) -> dict:
    """Copy the sandbox venv into the private run folder (out of the agent's reach) and hash it.
    Evaluation uses only this copy. Hard links, special files and symlinks pointing outside the venv
    (other than its interpreter) are refused, not copied."""
    src = config.sandbox_dir(run_id) / ".venv"
    dest = frozen_venv(run_id)
    if dest.exists():
        shutil.rmtree(dest)
    from harness.runner import python_home
    home = str(python_home())
    refused: list[str] = []

    def ok_link(p: Path) -> bool:
        t, root = os.path.realpath(p), str(src.resolve())
        if t == root or t.startswith(root + "/"):
            return not os.path.isabs(os.readlink(p))     # an absolute link would still point at the live venv
        return t.startswith(home + "/")

    def ignore(d, names):
        out = set()
        for n in names:
            p = Path(d) / n
            if n == "__pycache__":           # bytecode is recompiled from the checked sources
                out.add(n)
                continue
            st = p.lstat()
            if p.is_symlink():
                if not ok_link(p):
                    out.add(n)
            elif p.is_file() and st.st_nlink > 1:
                out.add(n)
            elif not (p.is_file() or p.is_dir()):
                out.add(n)
        refused.extend(str((Path(d) / n).relative_to(src)) for n in out if n != "__pycache__")
        return out

    shutil.copytree(src, dest, symlinks=True, ignore=ignore)
    m = venv_manifest(dest)
    size = sum(v.get("size", 0) for v in m.values())
    return {"path": str(dest), "sha256": manifest_sha(m), "files": len(m), "bytes": size, "refused": refused}


def verify_frozen(run_id: str, want_sha: str) -> None:
    got = manifest_sha(venv_manifest(frozen_venv(run_id)))
    if got != want_sha:
        raise SystemExit(f"frozen venv of {run_id} changed since it was frozen ({want_sha[:12]} -> {got[:12]}); "
                         "refusing to evaluate")


CLONE_PREFIX = "classiforge-clone-"     # tests/dogfood.py's fresh-clone test (it holds a copy of .env)


def own_claude_tmp(sb: Path) -> str:
    """Claude Code's per-project temp dir for this sandbox (Bash background-task output lands here)."""
    return f"/private/tmp/claude-{os.getuid()}/{re.sub(r'[^A-Za-z0-9]', '-', str(sb))}"


def temp_denies(sb: Path | None = None, tmp_root: Path = Path("/private/tmp")) -> list[str]:
    """Temp dirs other sessions write into: Claude Code's (/tmp/claude-*, /tmp/cc-*, both spellings)
    and the user's TMPDIR. The agent's own TMPDIR is <sandbox>/.tmp.

    Permission deny rules beat allow rules and can't make exceptions, so ``claude-<uid>`` (which also
    holds this session's own task output) is denied child by child, all but this sandbox's own dir,
    as they exist when the iteration starts; other ``claude-*``/``cc-*`` entries whole. A dir created
    later is covered for Bash by the OS sandbox (which denies ``claude-<uid>`` and re-allows only the
    own dir) and for the Read tool by the audit (``claude_tmp`` is a sensitive target)."""
    user_tmp = os.path.realpath(tempfile.gettempdir())
    out = []
    own = own_claude_tmp(Path(sb)).rsplit("/", 1)[-1] if sb is not None else None
    mine = f"claude-{os.getuid()}"
    try:
        entries = sorted(os.listdir(tmp_root))
    except OSError:
        entries = []
    for e in entries:
        if e == mine:
            try:
                kids = sorted(os.listdir(tmp_root / e))
            except OSError:
                kids = []
            for k in kids:
                if k != own:
                    out += [f"/private/tmp/{e}/{k}", f"/tmp/{e}/{k}"]
        elif e.startswith(("claude-", "cc-")):
            out += [f"/private/tmp/{e}", f"/tmp/{e}"]
    if sb is None:                      # no session to except: deny the lot
        out += ["/private/tmp/claude-*", "/tmp/claude-*"]
    out += ["/private/tmp/cc-*", "/tmp/cc-*", user_tmp, tempfile.gettempdir().rstrip("/"),
            os.path.join(user_tmp, CLONE_PREFIX + "*")]
    return out


def claude_home_denies(sb: Path, home: Path | None = None) -> tuple[list[str], str]:
    """~/.claude is denied except this sandbox's own project dir, where Claude Code saves large tool
    outputs (``<session>/tool-results/``) and tells the agent to read them. Deny rules can't make
    exceptions, so every other child of ~/.claude and of ~/.claude/projects is denied by name (as
    they exist when the iteration starts; the audit's ``claude_home`` target covers later ones), and in
    the own project dir the session transcripts (``*.jsonl``). Returns (denied paths, own dir)."""
    home = Path(home or Path.home())
    ch = home / ".claude"
    own = ch / "projects" / re.sub(r"[^A-Za-z0-9]", "-", str(sb))
    out: list[str] = []
    try:
        top = sorted(os.listdir(ch))
    except OSError:
        top = []
    for e in top:
        if e != "projects":
            out.append(str(ch / e))
    try:
        projects = sorted(os.listdir(ch / "projects"))
    except OSError:
        projects = []
    out += [str(ch / "projects" / e) for e in projects if e != own.name]
    return out, str(own)


def settings(run_id: str) -> dict:
    """Claude Code settings for one agent session. Rebuilt every iteration so other runs' sandboxes
    that exist by then are denied by name too (the OS sandbox already denies the whole store)."""
    from harness.loop import DENIED_TOOLS
    from harness.audit import REFINER_TOOLS
    st = config.store()
    sb = config.sandbox_dir(run_id).resolve()
    home = Path.home()
    private = [st / "sealed", st / "approvals", st / "runs", st / "raw", st / "splits"]
    others = [p for p in (st / "sandboxes").glob("*") if p.resolve() != sb]
    claude_denied, own_project = claude_home_denies(sb, home)
    blocked = [*private, *others, config.REPO, *claude_denied, *temp_denies(sb)]
    deny = []
    for p in dict.fromkeys(str(x) for x in blocked):
        deny += [f"Read(/{p})", f"Read(/{p}/**)", f"Edit(/{p})", f"Edit(/{p}/**)"]   # files and dirs
    deny += [f"Read(/{own_project}/*.jsonl)", f"Edit(/{own_project}/**)",
             f"Read(/{config.REPO}/.env)", f"Read(/{home}/.claude.json)", "Bash(claude *)", *DENIED_TOOLS]
    base = Path(sys.base_prefix).resolve()
    # Bash (OS sandbox): Claude Code's own per-project temp dir for this sandbox stays readable.
    own_tmp = [own_claude_tmp(sb)]
    tmp_dirs = sorted({os.path.realpath(tempfile.gettempdir()), "/private/tmp/claude-" + str(os.getuid()),
                       "/private/tmp/cc-socks", "/private/tmp/cc-daemon-" + str(os.getuid()),
                       "/private/tmp/claude-host-" + str(os.getuid())})
    return {
        "permissions": {
            "allow": [*REFINER_TOOLS, f"Read(/{sb}/**)", f"Edit(/{sb}/**)", f"Read(/{base}/**)",
                      f"Read(/{own_project}/*/tool-results/**)"],
            "deny": deny,
            "defaultMode": "dontAsk",
        },
        "sandbox": {
            "enabled": True,
            "autoAllowBashIfSandboxed": True,
            "allowUnsandboxedCommands": False,
            "network": {"allowedDomains": ["*"], "allowLocalBinding": True},
            "filesystem": {"denyRead": [str(st), str(config.REPO), str(home / ".claude"), str(home / ".claude.json"),
                                        *tmp_dirs],
                           "allowRead": [str(sb), *own_tmp, own_project]},
        },
    }
