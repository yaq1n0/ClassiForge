"""Run many condition × seed runs on one dataset, a few at a time, without running into the plan's
usage limits.

    .venv/bin/python batch.py --experiment my-experiment --data hypobench:election_hard --conditions llm_prompt decision_api \
        deterministic agent_choice --seeds 1 2 3 --parallel 4

Before each launch it reads the plan's usage (one tiny Haiku call reports the 5-hour and weekly
windows). At ``--pause-at`` of the 5-hour window it waits for the reset; at ``--stop-at`` of the
weekly window it stops launching and lets running runs finish. A run that still hits a limit is
reported "invalid: usage limit" by the evaluation and can simply be rerun.

It only ever starts ``run.py`` processes and waits on them; it never signals any process.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
PROBE = ["claude", "-p", "Say OK.", "--model", "claude-haiku-5-5", "--safe-mode", "--tools", "",
         "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence",
         "--output-format", "stream-json", "--verbose"]


def usage() -> dict | None:
    """{"five_hour": (utilization, resets_at), "seven_day": (...)} or None if unreadable."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDECODE", "CLAUDE_CODE_"))}
    env["MAX_THINKING_TOKENS"] = "0"
    try:
        out = subprocess.run(PROBE, capture_output=True, text=True, timeout=120, env=env, cwd="/tmp", check=False).stdout
    except (subprocess.TimeoutExpired, OSError):
        return None
    for line in out.splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "rate_limit_event":
            w = (ev.get("rate_limit_info") or {}).get("unifiedWindows") or {}
            return {k: (float(v.get("utilization", 0)), int(v.get("resetsAt", 0))) for k, v in w.items()}
        if "usage_limit_reached" in line or "hit your" in line:
            return {"five_hour": (1.0, int(time.time()) + 600)}
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True, metavar="NAME", help="results go to experiments/NAME/results/")
    ap.add_argument("--data", required=True)
    ap.add_argument("--conditions", nargs="+", default=[])
    ap.add_argument("--runs", nargs="+", default=[], help="explicit condition:seed pairs, e.g. llm_prompt:2")
    ap.add_argument("--seeds", nargs="+", type=int, default=[1])
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--pause-at", type=float, default=0.85, help="5-hour window utilisation to pause at")
    ap.add_argument("--stop-at", type=float, default=0.80, help="weekly utilisation to stop launching at")
    a = ap.parse_args()

    logs = Path(os.environ.get("CLASSIFORGE_STORE", "~/.classiforge")).expanduser() / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    queue = [(arm, s) for s in a.seeds for arm in a.conditions]
    queue += [(r.split(":")[0], int(r.split(":")[1])) for r in a.runs]
    running: dict[tuple[str, int], subprocess.Popen] = {}
    done: list[str] = []

    while queue or running:
        for key, p in list(running.items()):
            if p.poll() is not None:
                del running[key]
                done.append(f"{key[0]} s{key[1]}: exit {p.returncode}")
                print(f"finished {key[0]} seed {key[1]} (exit {p.returncode})", flush=True)
        if queue and len(running) < a.parallel:
            u = usage()
            if u is None:
                print("usage unreadable; waiting 60 s", flush=True)
                time.sleep(60)
                continue
            fh, fh_reset = u.get("five_hour", (0.0, 0))
            wk, _ = u.get("seven_day", (0.0, 0))
            if wk >= a.stop_at:
                print(f"weekly usage {wk:.0%} ≥ {a.stop_at:.0%}: not launching {len(queue)} queued runs", flush=True)
                queue.clear()
                continue
            if fh >= a.pause_at:
                wait = max(60, fh_reset - int(time.time()) + 60) if not running else 60
                print(f"5-hour usage {fh:.0%} ≥ {a.pause_at:.0%}: waiting {wait} s", flush=True)
                time.sleep(wait)
                continue
            arm, seed = queue.pop(0)
            log = logs / f"batch_{a.data.replace(':', '_')}_{arm}_s{seed}.log"
            print(f"launch {arm} seed {seed} (5h {fh:.0%}, week {wk:.0%}) → {log}", flush=True)
            with open(log, "w") as out:   # the child keeps its own copy of the descriptor
                running[(arm, seed)] = subprocess.Popen(
                    [sys.executable, str(REPO / "run.py"), "--condition", arm, "--data", a.data, "--seed", str(seed), "--experiment", a.experiment],
                    cwd=REPO, stdout=out, stderr=subprocess.STDOUT)
            time.sleep(3)
            continue
        time.sleep(10)
    print("\n".join(done))


if __name__ == "__main__":
    main()
