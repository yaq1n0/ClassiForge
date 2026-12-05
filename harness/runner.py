"""Run a classifier folder over cases in an isolated subprocess.

The subprocess receives inputs only, under fresh random case ids (so a classifier can't look up a
known id). On macOS it runs under ``sandbox-exec`` with a deny-by-default profile:

- **reads**: only the Python install (for a venv Python, not the base install's site-packages,
  whose packages were never checked), the classifier's venv (at evaluation, the frozen copy in the
  run folder), the classifier folder, the worker and trusted meter client, a fresh temp dir, and
  system libraries the interpreter needs (``SYSTEM_READ``). File *metadata* (stat) stays allowed,
  contents don't: not the store, not ``~/.claude`` transcripts, not the repo, not other temp dirs;
- **writes**: only the fresh temp dir;
- **exec**: only the venv's Python (multiprocessing may re-exec it), and for a framework build the
  interpreter inside the trusted install that its stub re-execs; never ``claude`` or a shell;
- **network**: outbound only to the run's own meter port; no bind, no inbound connections, so no
  outside helper can feed it answers;
- **mach services**: only the few libc needs (user lookup, notifications, logging).

Elsewhere it refuses to run unless CLASSIFORGE_UNSANDBOXED_EVAL=1. Every process the classifier
started is killed when it ends (``harness.procs``).
"""
from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from urllib.parse import urlparse

from harness.procs import Tracker

WORKER = Path(__file__).with_name("classify_worker.py")
ISSUED = "issued_tokens.jsonl"     # next to the predictions file
TRUSTED_CLIENT = Path(__file__).with_name("meter_client.py")
# System software the interpreter and common wheels load (dyld cache, libSystem, Homebrew/pyenv
# shared libraries, time zones, /dev/urandom). No user data lives here.
SYSTEM_READ = ["/usr/lib", "/usr/share", "/System", "/Library/Apple", "/private/var/db/dyld",
               "/private/var/db/timezone", "/private/preboot", "/System/Volumes/Preboot", "/dev",
               "/opt/homebrew/Cellar", "/opt/homebrew/opt", "/opt/homebrew/lib",
               "/usr/local/lib", "/usr/local/opt", "/usr/local/Cellar", "/Library/Frameworks/Python.framework"]
SYSTEM_READ_LITERALS = ["/", "/private/etc/localtime", "/etc/localtime"]
MACH_ALLOW = ["com.apple.system.opendirectoryd.libinfo", "com.apple.system.notification_center",
              "com.apple.system.logger", "com.apple.logd", "com.apple.diagnosticd"]


def venv_root(python: str) -> Path | None:
    """The venv a python executable belongs to (its pyvenv.cfg), not following the symlink."""
    p = Path(os.path.abspath(python))
    root = p.parent.parent
    return root if (root / "pyvenv.cfg").is_file() else None


def python_home(python: str | None = None) -> Path:
    """The Python install the classifier may read: the harness's own (``sys.base_prefix``; sandbox
    venvs are created from the harness's interpreter). Never derived from venv content such as
    ``pyvenv.cfg``, which the agent can edit (pointing ``home`` at ~/bin would open all of ~)."""
    return Path(os.path.realpath(sys.base_prefix))


def check_python(python: str) -> None:
    """Refuse an interpreter that isn't the trusted install (e.g. a venv whose bin/python the agent
    relinked elsewhere): the sandbox profile allows reading and executing only that install."""
    real, home = os.path.realpath(python), str(python_home())
    if not real.startswith(home + "/"):
        raise SystemExit(f"interpreter {python} resolves to {real}, outside the trusted Python install {home}")


def _q(p) -> str:
    return str(p).replace("\\", "\\\\").replace('"', '\\"')


def _profile(allow_read: list[Path], tmp: Path, meter_port: int, python: str) -> str:
    lines = ["(version 1)", "(allow default)",
             "(deny file-read*)", "(allow file-read-metadata)"]
    reads = [*SYSTEM_READ, python_home(python), *allow_read, tmp]
    for a in reads:
        for form in {str(a), os.path.realpath(a)}:
            lines.append(f'(allow file-read* (subpath "{_q(form)}"))')
    if venv_root(python) is not None:
        # A venv Python needs none of the base installs' site-packages (pyenv, Homebrew, framework):
        # packages there were never checked, so only the (frozen) venv's own are readable.
        # The deny is scoped to the base installs only. (A broad site-packages deny also caught the
        # frozen venv's own packages: macOS gives the file-read-data rule precedence over a later
        # file-read* allow, so every classifier importing numpy/sklearn failed at evaluation.)
        bases = {str(python_home(python)), os.path.realpath(python_home(python)),
                 "/opt/homebrew", "/usr/local", "/Library/Frameworks/Python.framework"}
        for base in sorted(bases):
            lines.append(f'(deny file-read-data (regex #"^{re.escape(base)}/.*site-packages(/|$)"))')
        for a in [*allow_read, tmp]:
            for form in {str(a), os.path.realpath(a)}:
                lines.append(f'(allow file-read* (subpath "{_q(form)}"))')
                lines.append(f'(allow file-read-data (subpath "{_q(form)}"))')
    for lit in [*SYSTEM_READ_LITERALS, WORKER, TRUSTED_CLIENT]:
        for form in {str(lit), os.path.realpath(lit)}:
            lines.append(f'(allow file-read* (literal "{_q(form)}"))')
    lines.append("(deny file-write*)")
    for form in {str(tmp), os.path.realpath(tmp)}:
        lines.append(f'(allow file-write* (subpath "{_q(form)}"))')
    lines.append('(allow file-write* (literal "/dev/null") (literal "/dev/tty") (literal "/dev/dtracehelper"))')
    lines.append("(deny process-exec)")
    execs = {os.path.abspath(python), os.path.realpath(python)}
    # A framework build (python.org, actions/setup-python) re-execs the real interpreter inside the
    # trusted install: bin/python3.x is a stub that spawns Resources/Python.app/Contents/MacOS/Python.
    app = python_home(python) / "Resources" / "Python.app" / "Contents" / "MacOS" / "Python"
    if app.exists():
        execs |= {str(app), os.path.realpath(app)}
    for form in sorted(execs):
        lines.append(f'(allow process-exec (literal "{_q(form)}"))')
    lines.append("(deny network-bind)")
    lines.append("(deny network-inbound)")
    lines.append("(deny network-outbound)")
    lines.append(f'(allow network-outbound (remote ip "localhost:{meter_port}"))')
    lines.append("(deny mach-lookup)")
    lines.append("(allow mach-lookup " + " ".join(f'(global-name "{m}")' for m in MACH_ALLOW) + ")")
    return "\n".join(lines) + "\n"


def run_classifier(folder: Path, cases: list[dict], meter_url: str, out_path: Path, *,
                   python: str | None = None, concurrency: int = 8, extra_read: list[Path] = (),
                   timeout_s: int = 7200) -> dict[str, dict]:
    """Classify ``cases`` ({id, input}) with ``folder/classify.py``. Resumable: rows already in
    ``out_path`` with a label are kept and not re-run; errored rows are retried. Returns
    {id: {"label" | "error", "attempt", "tok"}}: ``attempt`` names this invocation and ``tok`` the
    random id the classifier saw, which the meter logs with each call it made for that case."""
    folder = Path(folder).resolve()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: dict[str, dict] = {}
    if out_path.exists():
        for l in out_path.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                if "label" in r:              # retry errored cases on resume
                    done[r["id"]] = r
        out_path.write_text("".join(json.dumps(r) + "\n" for r in done.values()))
    todo = [c for c in cases if c["id"] not in done]
    if not todo:
        return done
    attempt = secrets.token_hex(6)
    tok = {c["id"]: "k" + secrets.token_hex(8) for c in todo}
    # every (attempt, token) the harness hands out, so usage accounting can tell a superseded
    # attempt's calls from calls a classifier tagged with a made-up case
    with open(out_path.parent / ISSUED, "a") as f:
        f.write("".join(json.dumps({"attempt": attempt, "tok": t}) + "\n" for t in tok.values()))
    back = {t: i for i, t in tok.items()}
    py = python or sys.executable
    check_python(py)
    cmd = [py, "-I", str(WORKER), str(folder), str(TRUSTED_CLIENT), str(concurrency), attempt]
    tmp = Path(tempfile.mkdtemp(prefix="cf-eval-")).resolve()
    if sys.platform == "darwin" and shutil.which("sandbox-exec"):
        prof = out_path.parent / "eval.sb"
        reads = [folder, *extra_read]
        vr = venv_root(py)
        if vr is not None:
            reads.append(vr)
        prof.write_text(_profile(reads, tmp, urlparse(meter_url).port or 80, py))
        cmd = ["sandbox-exec", "-f", str(prof), *cmd]
    elif os.environ.get("CLASSIFORGE_UNSANDBOXED_EVAL") != "1":
        raise SystemExit("no OS sandbox for the classifier on this platform (sandbox-exec is macOS-only); "
                         "set CLASSIFORGE_UNSANDBOXED_EVAL=1 to run with only the static check and audit")
    # The worker runs with -I, which ignores PYTHON* variables: str hashes are randomised per process,
    # so a table keyed by hash() of sealed inputs can't be precomputed.
    env = {"PATH": "/usr/bin:/bin", "HOME": os.environ.get("HOME", ""),
           "TMPDIR": str(tmp),
           "CLASSIFORGE_METER_URL": meter_url, "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1",
           "OMP_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false"}
    err_f = out_path.with_suffix(".stderr.txt")
    with open(out_path, "a") as out, open(err_f, "a") as err:
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
                             text=True, errors="replace", cwd=folder, env=env, start_new_session=True)
        tracker = Tracker(p.pid)
        closed = threading.Event()

        def on_timeout():
            if not closed.is_set():            # never after the root has been reaped
                tracker.kill_all()
        watchdog = threading.Timer(timeout_s, on_timeout)
        watchdog.start()
        try:
            try:
                p.stdin.write("".join(json.dumps({"id": tok[c["id"]], "input": c["input"]}) + "\n" for c in todo))
                p.stdin.close()
            except BrokenPipeError:
                pass
            for line in p.stdout:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                # the classifier shares the worker's stdout fd: accept only well-formed rows
                if not isinstance(r, dict) or not isinstance(r.get("id"), str):
                    continue
                cid = back.get(r["id"])
                if cid is None or cid in done:
                    continue
                row = {"id": cid, **{k: str(v) for k, v in r.items() if k in ("label", "error", "trace")},
                       "attempt": attempt, "tok": r["id"]}
                out.write(json.dumps(row) + "\n")
                out.flush()
                done[cid] = row
        finally:
            watchdog.cancel()
            tracker.wait_root_exit(30)          # not reaped: its pid can't be reused while we kill
            procs = tracker.kill_all()          # nothing the classifier started outlives it
            closed.set()
            if watchdog.is_alive():             # it fired and may still be killing: let it finish first
                watchdog.join()
            p.wait()
            p.stdout.close()
        for c in todo:                      # worker died before answering (e.g. import error)
            if c["id"] not in done:
                row = {"id": c["id"], "error": f"no output (worker exit {p.returncode}); see {err_f.name}",
                       "attempt": attempt, "tok": tok[c["id"]]}
                out.write(json.dumps(row) + "\n")
                done[c["id"]] = row
    if procs["escaped"] or procs["survivors"] or procs.get("aborted"):
        with open(err_f, "a") as err:
            err.write(f"harness: classifier processes outside its group killed {procs['escaped']}, "
                      f"survivors {procs['survivors']}, aborted {procs.get('aborted')}\n")
    shutil.rmtree(tmp, ignore_errors=True)
    return done
