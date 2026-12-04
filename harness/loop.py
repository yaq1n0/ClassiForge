"""Iterations of `claude -p`. Each iteration is a fresh agent session in the run's sandbox.

After each iteration the harness snapshots ``classifier/``, scores the snapshot on the val slice
(metered as build usage) and writes FEEDBACK.md for the next iteration. The loop ends when the agent
writes ``DONE`` or at the iteration cap. Per session the harness counts turns in the stream and kills
the session at the turn cap or the wall-clock timeout.

A session gets only the tools in ``audit.REFINER_TOOLS`` (``--tools``; the rest are also denied by
name), and refuses to continue if Claude Code reports any other. When it ends, every process it
provably started (by lineage, never by guesswork) is killed (``harness.procs``); what was killed
and anything that survived is recorded in the iteration's info.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

from harness import config, sandbox
from harness.audit import REFINER_TOOLS
from harness.datasets import Dataset
from harness.meter import Meter, MeterServer
from harness.metrics import score
from harness.procs import Tracker
from harness.runner import run_classifier

# Claude Code tools the agent must never have (subagents, workflows, messaging, scheduling,
# remote triggers, worktrees, notebooks). --tools already leaves them out; these are denied by name too.
DENIED_TOOLS = ["Task", "Agent", "Workflow", "SendMessage", "ListAgents", "RemoteTrigger", "CronCreate",
                "CronDelete", "CronList", "Monitor", "ScheduleWakeup", "PushNotification", "NotebookEdit",
                "EnterWorktree", "ExitWorktree", "TaskStop", "ToolSearch", "DesignSync", "McpTaskCheck",
                "ReportFindings", "TodoWrite", "SendUserMessage", "Skill", "SlashCommand", "KillShell",
                "BashOutput", "MultiEdit", "NotebookRead", "LSP"]

ROUND_PROMPT = """You are the refiner in round {r} of at most {R} of an experiment that builds a text classifier.
Your working directory is your whole workspace. Read ARM.md (the rules for this run: follow them),
TASK.md (task, labels, metric, interface), FEEDBACK.md (harness scores of your last snapshot) and
NOTES.md if it exists (your own notes from earlier rounds).

Then improve `classifier/` and keep NOTES.md updated for your next round. This session ends after
about {turns} turns or {minutes} minutes, so leave classifier/ in a working state early and often:
the harness snapshots it when the session ends, however it ends. If you judge the classifier done,
create an empty file named DONE.

Work only inside this workspace. Model calls go through classifier/meter_client.py only."""


class UnsafeSnapshot(Exception):
    pass


def _snapshot(sb: Path, dest: Path) -> list[str]:
    """Copy classifier/ without following links. Symlinks, hard links and special files are
    refused (a link could smuggle in a file the agent can't read). Returns what was refused."""
    src = sb / "classifier"
    if dest.exists():
        shutil.rmtree(dest)
    if src.is_symlink() or not src.is_dir():
        raise UnsafeSnapshot(f"{src} is a symlink or not a directory")
    refused = []
    for p in src.rglob("*"):
        st = p.lstat()
        if p.is_symlink() or not (p.is_dir() or p.is_file()) or (p.is_file() and st.st_nlink > 1):
            refused.append(str(p.relative_to(src)))
    skip = set(refused)

    def ignore(d, names):
        rel = Path(d).relative_to(src)
        return {n for n in names if n in ("__pycache__", ".DS_Store") or n.endswith(".pyc")
                or str(rel / n) in skip or (rel == Path(".") and n in skip)}

    shutil.copytree(src, dest, symlinks=True, ignore=ignore)
    return refused


def safe_write(path: Path, text: str) -> None:
    """Harness writes into the sandbox: never follow a link the agent may have planted."""
    path = Path(path)
    if path.parent.is_symlink():
        raise UnsafeSnapshot(f"{path.parent} is a symlink")
    if path.is_symlink() or path.exists():
        path.unlink()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    with os.fdopen(fd, "w") as f:
        f.write(text)


REFINER_ENV_KEEP = ("PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "TMPDIR",
                    "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY",
                    "http_proxy", "https_proxy", "no_proxy", "PYENV_ROOT")


def refiner_env(meter_url: str, sb: Path | None = None) -> dict[str, str]:
    """Allowlist: the agent doesn't inherit the user's other API keys or tokens. Its TMPDIR is
    inside its sandbox (the user's temp dir, where other sessions leave files, is denied)."""
    env = {k: v for k, v in config.clean_env().items() if k in REFINER_ENV_KEEP}
    env.update({"CLASSIFORGE_METER_URL": meter_url, "PIP_DISABLE_PIP_VERSION_CHECK": "1"})
    if sb is not None:
        (sb / ".tmp").mkdir(parents=True, exist_ok=True)
        env["TMPDIR"] = str(sb / ".tmp")
    return env


def refiner_cmd(prompt: str, model: str, settings_f: Path) -> list[str]:
    return [config.claude_bin(), "-p", prompt, "--model", model, "--safe-mode",
            "--settings", str(settings_f), "--setting-sources", "", "--strict-mcp-config",
            "--disable-slash-commands", "--permission-mode", "dontAsk",
            "--tools", ",".join(REFINER_TOOLS), "--disallowedTools", ",".join(DENIED_TOOLS),
            "--output-format", "stream-json", "--verbose", "--no-session-persistence"]


def run_session(run_id: str, r: int, R: int, meter_url: str, *, max_turns: int, timeout_s: int,
                model: str, prompt: str | None = None) -> dict:
    rd = config.run_dir(run_id)
    sb = config.sandbox_dir(run_id)
    settings_f = rd / "settings" / f"round_{r}.json"
    settings_f.parent.mkdir(parents=True, exist_ok=True)
    settings_f.write_text(json.dumps(sandbox.settings(run_id), indent=1))
    transcript = rd / "transcripts" / f"round_{r}.jsonl"
    transcript.parent.mkdir(parents=True, exist_ok=True)
    prompt = prompt or ROUND_PROMPT.format(r=r, R=R, turns=max_turns, minutes=timeout_s // 60)
    cmd = refiner_cmd(prompt, model, settings_f)
    env = refiner_env(meter_url, sb)
    t0 = time.time()
    turns: set[str] = set()
    stop_reason = "completed"
    result_ev: dict = {}
    tools_seen: list[str] | None = None
    with open(transcript, "w") as tf:
        p = subprocess.Popen(cmd, cwd=sb, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, start_new_session=True)
        tracker = Tracker(p.pid)

        timers: list[threading.Timer] = []
        closed = threading.Event()             # set before the root is reaped: no signals after it
        tlock = threading.Lock()

        def late_kill():
            if not closed.is_set():
                tracker.kill_all()

        def stop_soon():
            with tlock:
                if closed.is_set():
                    return
                tracker.terminate()
                t = threading.Timer(30, late_kill)
                timers.append(t)
                t.start()

        timer = threading.Timer(timeout_s, stop_soon)
        timers.append(timer)
        timer.start()
        try:
            for line in p.stdout:
                tf.write(line)
                tf.flush()
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if ev.get("type") == "system" and ev.get("subtype") == "init":     # every init, not just the first
                    raw = ev.get("tools")
                    now = [str(t) for t in raw] if isinstance(raw, list) else []
                    tools_seen = sorted(set(tools_seen or []) | set(now))
                    extra = sorted(set(now) - set(REFINER_TOOLS))
                    if extra or not now:          # the allowlist didn't take, or can't be verified
                        stop_reason = f"tools_not_allowlisted: {extra or 'no tools list in init event'}"
                        tracker.kill_all()
                        break
                elif tools_seen is None and ev.get("type") in ("assistant", "user", "result"):
                    stop_reason = "tools_not_allowlisted: no init event before work"
                    tracker.kill_all()
                    break
                if ev.get("type") == "assistant" and ev.get("parent_tool_use_id") is None:
                    mid = (ev.get("message") or {}).get("id")
                    if mid:
                        turns.add(mid)
                    if len(turns) >= max_turns and stop_reason == "completed":   # no poll(): never reap early
                        stop_reason = "turn_cap"
                        stop_soon()
                elif ev.get("type") == "result":
                    result_ev = ev
        finally:
            for t in list(timers):       # no kill may fire after the root is reaped
                t.cancel()
            tracker.wait_root_exit(30)   # not reaped: its pid can't be reused while we kill
            procs = tracker.kill_all()   # nothing the agent started outlives its session
            with tlock:
                closed.set()             # a racing stop_soon/late_kill now does nothing
                for t in list(timers):
                    t.cancel()
            for t in list(timers):       # one that already fired may still be killing: finish first
                if t.is_alive() and t is not threading.current_thread():
                    t.join()
            p.wait()
    if stop_reason == "completed" and time.time() - t0 >= timeout_s - 1:
        stop_reason = "timeout"
    if stop_reason == "completed" and not result_ev:
        stop_reason = f"exited_{p.returncode}"
    if stop_reason.startswith("tools_not_allowlisted"):
        raise RuntimeError(f"refiner session exposed tools outside the allowlist ({stop_reason}); "
                           "check `claude --tools` on this Claude Code version")
    return {"round": r, "started": round(t0, 1), "turns": len(turns), "seconds": round(time.time() - t0, 1),
            "stop": stop_reason, "tools": tools_seen,
            "processes_killed": procs["killed"], "processes_escaped_group": len(procs["escaped"]),
            "processes_surviving": procs["survivors"],
            "processes_aborted": procs.get("aborted"),
            "refiner_model": model, "num_turns_reported": result_ev.get("num_turns"),
            "refiner_usage": result_ev.get("usage"), "refiner_model_usage": result_ev.get("modelUsage"),
            "refiner_cost_usd_reported": result_ev.get("total_cost_usd"),
            "is_error": result_ev.get("is_error"), "transcript": str(transcript)}


def feedback_md(r: int, m: dict, preds: dict, val: list[dict], usage_note: str) -> str:
    lines = [f"# Feedback after round {r}", "",
             f"Harness score of your round-{r} snapshot on {m['n']} val cases:", "",
             f"- error cost per 1,000 decisions: {m['error_cost_per_1k']:.1f}",
             f"- balanced accuracy: {m['balanced_accuracy']:.3f}",
             f"- accuracy: {m['accuracy']:.3f}",
             f"- invalid outputs or exceptions: {m['invalid']}", f"- {usage_note}", ""]
    errs = [p for p in preds.values() if "error" in p]
    if errs:
        lines += ["Example exceptions:", *[f"- `{e['error']}`" for e in errs[:3]], ""]
    lines += ["Confusion (rows = truth, columns = prediction):", "```", json.dumps(m["confusion"], indent=1), "```"]
    return "\n".join(lines) + "\n"


def build_loop(run_id: str, ds: Dataset, val: list[dict], meta: dict, *, max_rounds: int, max_turns: int,
               timeout_s: int, build_cap: int, model: str, eval_concurrency: int) -> list[dict]:
    rd = config.run_dir(run_id)
    sb = config.sandbox_dir(run_id)
    meter = Meter(rd / "usage.jsonl", "build", rd / "haiku_wd", call_cap=build_cap)
    rounds: list[dict] = []
    with MeterServer(meter) as srv:
        safe_write(sb / "meter.json", json.dumps({"url": srv.url}))
        for r in range(1, max_rounds + 1):
            print(f"[{run_id}] iteration {r}/{max_rounds}: agent session ...", flush=True)
            info = run_session(run_id, r, max_rounds, srv.url, max_turns=max_turns, timeout_s=timeout_s, model=model)
            snap = rd / "snapshots" / f"round_{r}"
            try:
                info["snapshot_refused"] = _snapshot(sb, snap)
            except UnsafeSnapshot as e:
                info["snapshot_refused"] = [str(e)]
                snap.mkdir(parents=True, exist_ok=True)
                (snap / "classify.py").write_text("def classify(case):\n    raise RuntimeError('unsafe snapshot refused')\n")
            calls_before = meter.calls
            preds = run_classifier(snap, val, srv.url, rd / "val" / f"round_{r}.jsonl",
                                   python=sandbox.venv_python(run_id), concurrency=eval_concurrency,
                                   extra_read=[sb / ".venv"])
            truth = [c["label"] for c in val]
            pl = [preds.get(c["id"], {}).get("label", "") for c in val]
            m = score(truth, pl, ds.labels, ds.cost_matrix())
            info["val"] = {k: m[k] for k in ("n", "accuracy", "balanced_accuracy", "error_cost_per_1k", "invalid")}
            info["val_scoring_calls"] = meter.calls - calls_before
            info["done_file"] = (sb / "DONE").exists()
            note = (f"metered calls for this val scoring: {info['val_scoring_calls']} "
                    f"({info['val_scoring_calls'] / max(1, len(val)):.2f} per case); "
                    f"build calls used so far: {meter.calls} of {build_cap}")
            if info["snapshot_refused"]:
                note += f"; REFUSED (links/special files are not copied): {info['snapshot_refused'][:5]}"
            safe_write(sb / "FEEDBACK.md", feedback_md(r, m, preds, val, note))
            rounds.append(info)
            meta["rounds"] = rounds
            (rd / "meta.json").write_text(json.dumps(meta, indent=1))
            print(f"[{run_id}] iteration {r}: stop={info['stop']} turns={info['turns']} "
                  f"val_cost/1k={m['error_cost_per_1k']:.1f} bal_acc={m['balanced_accuracy']:.3f} done={info['done_file']}",
                  flush=True)
            if info["done_file"]:
                break
    return rounds
