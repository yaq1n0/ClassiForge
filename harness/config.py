"""Config, paths, pins and the clean environment for child `claude` processes."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tomllib
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
EXPERIMENTS = REPO / "experiments"          # one folder per experiment: its README, commands and results
DOGFOOD_RESULTS = EXPERIMENTS / "_dogfood" / "results"   # dogfood and slice runs: gitignored
EXPERIMENT_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


def experiment_results(name: str) -> Path:
    """Where an experiment's full runs are written: experiments/<name>/results/."""
    if not EXPERIMENT_NAME.match(name or "") or name.startswith("_"):
        raise SystemExit(f"bad experiment name {name!r}: lower-case letters, digits, . _ - (e.g. 2027-01-sonnet)")
    return EXPERIMENTS / name / "results"


@lru_cache
def load() -> dict:
    with open(REPO / "config.toml", "rb") as f:
        return tomllib.load(f)


def pins() -> dict:
    return load()["pins"]


def store() -> Path:
    p = os.environ.get("CLASSIFORGE_STORE") or load()["store"]["path"]
    path = Path(p).expanduser().resolve()
    if path == REPO or REPO in path.parents:
        raise SystemExit(f"private store {path} must be outside the repo")
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_dir(run_id: str) -> Path:
    """Private per-run data (transcripts, snapshots, usage logs, settings). Never visible to the agent."""
    return store() / "runs" / run_id


def sandbox_dir(run_id: str) -> Path:
    """The agent's workspace for one run. Opaque name, so the path reveals neither the condition nor the
    dataset (the run id does) to the agent."""
    import hashlib
    return store() / "sandboxes" / ("sb-" + hashlib.sha256(run_id.encode()).hexdigest()[:12])


def summary_path(run_id: str) -> Path:
    """Where a run's existing summary.json lives (an experiment's results/, or the dogfood folder).
    Raises FileNotFoundError if the run has no summary yet."""
    for f in [DOGFOOD_RESULTS / run_id / "summary.json", *EXPERIMENTS.glob(f"*/results/{run_id}/summary.json")]:
        if f.exists():
            return f
    raise FileNotFoundError(f"no summary.json for {run_id} under {EXPERIMENTS.relative_to(REPO)}/")


def load_env_file() -> dict[str, str]:
    """Parse the repo's .env without exporting it. Values never leave meter.py."""
    out: dict[str, str] = {}
    f = REPO / ".env"
    if not f.exists():
        return out
    for line in f.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


# Variables Claude Code sets in its own sessions; a child must not inherit them.
_SESSION_PREFIXES = ("CLAUDE", "ANTHROPIC_", "MCP_")
_SECRET_NAMES = ("TYPESAFE_API_KEY",)


def clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {
        k: v for k, v in os.environ.items()
        if not k.startswith(_SESSION_PREFIXES) and k not in _SECRET_NAMES
        and not k.startswith("CLASSIFORGE_")
    }
    env.update(extra or {})
    return env


def claude_bin() -> str:
    b = shutil.which("claude")
    if not b:
        raise SystemExit("`claude` not found on PATH")
    return b


@lru_cache
def claude_version() -> str:
    out = subprocess.run([claude_bin(), "--version"], capture_output=True, text=True,
                         env=clean_env(), timeout=60, check=False).stdout.strip()
    return out.split()[0] if out else "unknown"


def check_claude_version(strict: bool = True) -> str:
    v = claude_version()
    want = pins()["claude_code_version"]
    if v != want:
        msg = f"claude --version is {v}, config pins {want}. Update config.toml [pins] to rerun on a new version."
        if strict:
            raise SystemExit(msg)
        print("WARNING:", msg)
    return v
