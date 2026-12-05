"""The meter: a local HTTP server that makes every runtime model call and records its usage.

Sandboxes and classifiers never hold keys. They get ``meter_client.py``, which talks to this
server over localhost. The server:

- runs Haiku calls through ``claude -p`` (subscription auth), pinned to ``pins.runtime_model``;
  any other model is rejected;
- runs Jev (TypeSafe decision API) calls with ``TYPESAFE_API_KEY`` from ``.env`` (the SDK's own
  variable name), pinned to ``pins.jev_model``;
- appends one JSON line of raw usage per call to the run's usage log, tagged with a phase
  ("calibration", "build", "eval"), the evaluation attempt and case it was made for (when the
  harness's worker set them), plus a hash of each Haiku call's system prompt. At evaluation it also
  keeps, per system prompt, the longest input prefix every call shared, so the report can price the
  whole repeated prefix (system prompt plus fixed start of the input) as cacheable. Prompt text and
  prefixes stay in the private run folder;
- enforces an optional call cap (the agent's build budget).

Dollars are never stored; ``harness/report.py`` prices raw usage from ``harness/prices.toml``.
"""
from __future__ import annotations

import errno
import hashlib
import json
import secrets
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Self

from harness import config

RATE_LIMIT_MARKERS = ("rate limit", "rate_limit", "429", "529", "overloaded", "too many requests")
CALIBRATION_SYSTEM = "Be."
CALIBRATION_INPUT = "Say OK."
MAX_SAVED_PROMPTS = 200          # distinct system prompts kept per run for calibration
MAX_PROMPT_CALIBRATIONS = 10     # calibration calls per evaluation, most-used prompts first


class MeterError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def est_tokens(text: str) -> int:
    """Local token estimate (chars/4). Used only where no usage is reported; marked as an estimate."""
    return max(1, round(len(text) / 4))


def prompt_sha(system: str) -> str:
    return hashlib.sha256(system.encode()).hexdigest()[:16]


def common_prefix(a: str, b: str) -> str:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return a[:n]


def word_boundary_prefix(prefix: str) -> str:
    """Cut a shared input prefix back to the last whitespace, so it doesn't end mid-token."""
    if not prefix or prefix[-1].isspace():
        return prefix
    cut = max(prefix.rfind(c) for c in " \n\t")
    return prefix[:cut + 1] if cut >= 0 else ""


class Meter:
    def __init__(self, usage_log: Path, phase: str, workdir: Path, call_cap: int | None = None,
                 haiku_concurrency: int = 8):
        self.usage_log = Path(usage_log)
        self.usage_log.parent.mkdir(parents=True, exist_ok=True)
        self.phase = phase
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.call_cap = call_cap
        self.calls = 0
        self._lock = threading.Lock()
        self._haiku_slots = threading.BoundedSemaphore(haiku_concurrency)
        self._jev = None
        self.pins = config.pins()
        self.prompt_dir = self.usage_log.parent / "system_prompts"

    def _save_prompt(self, sha: str, system: str, text: str) -> None:
        """Keep each distinct system prompt and the input prefix all its calls shared so far
        (private run folder), so the repeated prefix can be calibrated later."""
        if self.phase != "eval":                    # only the final classifier's prompts are calibrated
            return
        f = self.prompt_dir / f"{sha}.txt"
        pf = self.prompt_dir / f"{sha}.prefix.txt"
        with self._lock:
            self.prompt_dir.mkdir(parents=True, exist_ok=True)
            if not f.exists():
                if len(list(self.prompt_dir.glob("*[0-9a-f].txt"))) >= MAX_SAVED_PROMPTS:
                    return
                f.write_text(system)
                pf.write_text(text)
                return
            old = pf.read_text() if pf.exists() else ""
            new = common_prefix(old, text)
            if new != old:
                pf.write_text(new)

    # ---- bookkeeping -------------------------------------------------------------------------
    def _reserve(self) -> None:
        with self._lock:
            if self.call_cap is not None and self.calls >= self.call_cap:
                raise MeterError(429, f"metered call cap reached ({self.call_cap} calls in phase {self.phase})")
            self.calls += 1

    def _log(self, rec: dict) -> None:
        rec = {"ts": time.time(), "phase": self.phase, **rec}
        with self._lock, open(self.usage_log, "a") as f:
            f.write(json.dumps(rec) + "\n")

    # ---- Haiku ---------------------------------------------------------------------------------
    def haiku(self, system: str, text: str, model: str | None = None, *, reserve: bool = True,
              tag: dict | None = None) -> dict:
        pinned = self.pins["runtime_model"]
        if model not in (None, pinned):
            self._log({"kind": "haiku", "ok": False, "rejected": True, "requested_model": model})
            raise MeterError(400, f"model {model!r} rejected: runtime LLM calls are pinned to {pinned!r}")
        if not isinstance(system, str) or not isinstance(text, str):
            raise MeterError(400, "system and input must be strings")
        if reserve:
            self._reserve()
        sha = prompt_sha(system)
        self._save_prompt(sha, system, text)
        tag = tag or {}
        cmd = [config.claude_bin(), "-p", "--model", pinned, "--safe-mode",
               "--system-prompt", system, "--tools", "", "--strict-mcp-config",
               "--setting-sources", "", "--disable-slash-commands", "--no-session-persistence",
               "--output-format", "json"]
        env = config.clean_env({"MAX_THINKING_TOKENS": "0"})
        t0 = time.time()
        last = ""
        for attempt in range(7):
            with self._haiku_slots:
                p = subprocess.run(cmd, input=text, capture_output=True, text=True, env=env,
                                   cwd=self.workdir, timeout=300, check=False)
            try:
                res = json.loads(p.stdout)
            except json.JSONDecodeError:
                res = None
            if res and not res.get("is_error"):
                u = res.get("usage", {})
                models = list((res.get("modelUsage") or {}).keys())
                if models and any(m != pinned for m in models):
                    self._log({"kind": "haiku", "ok": False, "error": f"unexpected models {models}",
                               "input_tokens": u.get("input_tokens", 0), "output_tokens": u.get("output_tokens", 0),
                               "cache_write_tokens": u.get("cache_creation_input_tokens", 0),
                               "cache_read_tokens": u.get("cache_read_input_tokens", 0), **tag})
                    raise MeterError(500, f"claude reported models {models}, expected {pinned}")
                rec = {"kind": "haiku", "ok": True, "model": pinned,
                       "input_tokens": u.get("input_tokens", 0),
                       "output_tokens": u.get("output_tokens", 0),
                       "cache_write_tokens": u.get("cache_creation_input_tokens", 0),
                       "cache_read_tokens": u.get("cache_read_input_tokens", 0),
                       "cache_write_1h_tokens": (u.get("cache_creation") or {}).get("ephemeral_1h_input_tokens", 0),
                       "cache_write_5m_tokens": (u.get("cache_creation") or {}).get("ephemeral_5m_input_tokens", 0),
                       "system_sha": sha, "system_chars": len(system), "input_chars": len(text),
                       "attempts": attempt + 1, "seconds": round(time.time() - t0, 3), **tag}
                self._log(rec)
                return {"text": res.get("result", ""), "usage": rec}
            last = (p.stdout[-500:] + p.stderr[-500:])
            if any(m in last.lower() for m in RATE_LIMIT_MARKERS) or (res and res.get("api_error_status") in (429, 529)):
                time.sleep(min(60, 2 ** (attempt + 1)))
                continue
            break
        self._log({"kind": "haiku", "ok": False, "error": last[-300:], "seconds": round(time.time() - t0, 3), **tag})
        raise MeterError(502, f"haiku call failed: {last[-300:]}")

    # ---- Jev -----------------------------------------------------------------------------------
    def _jev_client(self):
        if self._jev is None:
            from typesafe_sdk import TypeSafeClient
            from typesafe_sdk.constants import API_KEY_ENV  # "TYPESAFE_API_KEY"
            # .env is read without exporting it (children must never inherit the key); with no
            # value there, api_key=None lets the SDK read its own variable from the environment.
            key = config.load_env_file().get(API_KEY_ENV) or None
            try:
                self._jev = TypeSafeClient(api_key=key, model=self.pins["jev_model"], timeout=60.0)
            except Exception as e:  # noqa: BLE001 - SDK raises its own error type when no key is set
                raise MeterError(503, f"Jev client unavailable ({type(e).__name__}): set {API_KEY_ENV} in .env")
        return self._jev

    def jev(self, state, questions: dict, model: str | None = None, *, tag: dict | None = None) -> dict:
        pinned = self.pins["jev_model"]
        if model not in (None, pinned):
            self._log({"kind": "jev", "ok": False, "rejected": True, "requested_model": model})
            raise MeterError(400, f"model {model!r} rejected: Jev is pinned to {pinned!r}")
        if not isinstance(questions, dict) or not questions:
            raise MeterError(400, "questions must be a non-empty object")
        self._reserve()
        tag = tag or {}
        t0 = time.time()
        try:
            r = self._jev_client().system_one(state=state, questions=questions)
            reported, out_tok, got_model = r.usage.input_tokens, r.usage.output_tokens, r.model
            answers = {k: v.model_dump() for k, v in r.answers.items()}
        except Exception as e:  # noqa: BLE001 - report any SDK failure to the caller
            self._log({"kind": "jev", "ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}", **tag})
            raise MeterError(502, f"jev call failed: {type(e).__name__}: {str(e)[:300]}")
        q_text = json.dumps(questions)
        s_text = state if isinstance(state, str) else json.dumps(state)
        rec = {"kind": "jev", "ok": got_model == pinned, "model": got_model, "questions": len(questions),
               "input_tokens": reported if reported is not None else est_tokens(s_text + q_text),
               "input_tokens_estimated": reported is None,
               "output_tokens": out_tok or 0,
               "seconds": round(time.time() - t0, 3), **tag}
        self._log(rec)
        if got_model != pinned:
            raise MeterError(500, f"Jev answered with {got_model!r}, expected {pinned!r}")
        return {"answers": answers, "model": got_model, "usage": rec}

    # ---- calibration ---------------------------------------------------------------------------
    def calibrate(self) -> dict:
        """One tiny Haiku call to measure Claude Code's fixed per-call input overhead."""
        phase, self.phase = self.phase, "calibration"
        try:
            out = self.haiku(CALIBRATION_SYSTEM, CALIBRATION_INPUT, reserve=False)
        finally:
            self.phase = phase
        u = out["usage"]
        total = u["input_tokens"] + u["cache_write_tokens"] + u["cache_read_tokens"]
        own = est_tokens(CALIBRATION_SYSTEM) + est_tokens(CALIBRATION_INPUT)
        return {"calibration_total_input": total, "overhead_tokens": max(0, total - own),
                "note": "overhead = calibration input tokens minus a chars/4 estimate of its own text"}

    def calibrate_prompt(self, system: str, overhead_tokens: int, input_prefix: str = "") -> dict:
        """One Haiku call with a classifier's own system prompt and, as input, the prefix every one
        of its calls shared plus a fixed tiny input, to measure the repeated prefix's token count:
        probe total - Claude Code overhead - the tiny input. ``system_tokens`` is that whole
        cacheable prefix (system prompt plus shared input prefix)."""
        phase, self.phase = self.phase, "calibration"
        try:
            out = self.haiku(system, input_prefix + CALIBRATION_INPUT, reserve=False)
        finally:
            self.phase = phase
        u = out["usage"]
        total = u["input_tokens"] + u["cache_write_tokens"] + u["cache_read_tokens"]
        return {"probe_total_input": total,
                "system_tokens": max(0, total - overhead_tokens - est_tokens(CALIBRATION_INPUT)),
                "input_prefix_chars": len(input_prefix), "input_prefix_sha": prompt_sha(input_prefix)}

    def input_prefix(self, sha: str) -> str:
        pf = self.prompt_dir / f"{sha}.prefix.txt"
        return word_boundary_prefix(pf.read_text()) if pf.is_file() else ""

    def calibrate_prompts(self, recs: list[dict], overhead_tokens: int, done: dict | None = None,
                          limit: int = MAX_PROMPT_CALIBRATIONS, on_progress=None) -> dict:
        """Calibrate the system prompts that recur in ``recs`` (2+ calls; a prompt used once has
        nothing to cache), most-used first, skipping those already in ``done`` unless their shared input
        prefix has since shrunk (e.g. after a resume). Returns {sha: {"probe_total_input",
        "system_tokens", ...}} including ``done``. ``on_progress(out)`` runs
        after each probe so a resumed evaluation doesn't pay twice; a failed probe leaves that prompt
        uncalibrated (priced as plain input)."""
        out = {k: v for k, v in (done or {}).items()
               if v.get("input_prefix_sha", prompt_sha("")) == prompt_sha(self.input_prefix(k))}
        counts: dict[str, int] = {}
        for r in recs:
            if r.get("kind") == "haiku" and r.get("ok") and r.get("system_sha"):
                counts[r["system_sha"]] = counts.get(r["system_sha"], 0) + 1
        todo = [s for s, c in sorted(counts.items(), key=lambda kv: -kv[1]) if c >= 2 and s not in out]
        for sha in todo[:max(0, limit - len(out))]:
            f = self.prompt_dir / f"{sha}.txt"
            if f.is_file():
                try:
                    out[sha] = self.calibrate_prompt(f.read_text(), overhead_tokens, self.input_prefix(sha))
                except MeterError:
                    continue
                if on_progress:
                    on_progress(out)
        return out


class _Handler(BaseHTTPRequestHandler):
    meter: Meter  # set on the subclass
    prefix: str   # "/t/<token>": a random per-server secret; other runs can't use this meter

    def _route(self) -> str | None:
        if not self.path.startswith(self.prefix + "/"):
            self._send(403, {"error": "bad meter token"})
            return None
        return self.path[len(self.prefix):]

    def log_message(self, *a):  # keep stdout clean
        pass

    def _send(self, status: int, obj: dict) -> None:
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self._route()
        if path is None:
            return
        if path == "/v1/health":
            return self._send(200, {"ok": True, "phase": self.meter.phase,
                                    "runtime_model": self.meter.pins["runtime_model"],
                                    "jev_model": self.meter.pins["jev_model"],
                                    "calls": self.meter.calls, "call_cap": self.meter.call_cap})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        path = self._route()
        if path is None:
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n) or b"{}")
            tag = {}
            if self.headers.get("X-CF-Case"):
                tag = {"attempt": str(self.headers.get("X-CF-Attempt", ""))[:40],
                       "case": str(self.headers.get("X-CF-Case"))[:40]}
            if path == "/v1/haiku":
                out = self.meter.haiku(req.get("system", ""), req.get("input", ""), req.get("model"), tag=tag)
                return self._send(200, {"text": out["text"]})
            if path == "/v1/jev":
                out = self.meter.jev(req.get("state"), req.get("questions"), req.get("model"), tag=tag)
                return self._send(200, {"answers": out["answers"], "model": out["model"]})
            self._send(404, {"error": "not found"})
        except MeterError as e:
            self._send(e.status, {"error": str(e)})
        except Exception as e:  # noqa: BLE001
            self._send(500, {"error": f"{type(e).__name__}: {e}"})


class MeterServer:
    """Runs a Meter on 127.0.0.1 (and the same port on ::1) in background threads. Use as a context manager."""

    def __init__(self, meter: Meter):
        self.meter = meter
        token = secrets.token_urlsafe(18)
        handler = type("H", (_Handler,), {"meter": meter, "prefix": f"/t/{token}"})
        server_cls = type("S", (ThreadingHTTPServer,), {"request_queue_size": 128})
        server6_cls = type("S6", (server_cls,), {"address_family": socket.AF_INET6})
        # The eval sandbox can only say "localhost:<port>", which is IPv4 AND IPv6 loopback. So the
        # meter holds the port on both: otherwise a leftover process could listen on [::1]:<port>
        # and feed the classifier answers.
        self.servers = []
        for _ in range(50):
            v4 = server_cls(("127.0.0.1", 0), handler)
            port = v4.server_address[1]
            try:
                v6 = server6_cls(("::1", port), handler)
            except OSError as e:
                if e.errno == errno.EADDRNOTAVAIL:        # no IPv6 loopback: nobody can listen there
                    self.servers = [v4]
                    break
                v4.server_close()                         # [::1]:port is taken: try another port
                continue
            self.servers = [v4, v6]
            break
        if not self.servers:
            raise RuntimeError("could not reserve a meter port on both 127.0.0.1 and ::1")
        for srv in self.servers:
            srv.daemon_threads = True
        self.httpd = self.servers[0]
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/t/{token}"
        self._ts = [threading.Thread(target=srv.serve_forever, daemon=True) for srv in self.servers]

    def __enter__(self) -> Self:
        for t in self._ts:
            t.start()
        return self

    def __exit__(self, *exc) -> None:
        for srv in self.servers:
            srv.shutdown()
            srv.server_close()


# ---- usage summaries ---------------------------------------------------------------------------
def read_usage(path: Path, phase: str | None = None) -> list[dict]:
    if not Path(path).exists():
        return []
    recs = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    return [r for r in recs if phase is None or r.get("phase") == phase]


def api_equivalent_parts(h: list[dict], overhead_tokens: int, prompts: dict | None) -> dict | None:
    """Split Haiku usage into what a direct API caller would be billed for (priced at report time):
    each calibrated system prompt's tokens and call count (cacheable), the per-case text, any
    uncalibrated fixed prompt (charged as plain input), and output. Claude Code's overhead is dropped.
    None when a record predates system-prompt hashing (then only overhead-subtracted is available)."""
    if any(not r.get("system_sha") for r in h):
        return None
    prompts = prompts or {}
    case = uncached = 0
    used: dict[str, int] = {}
    for r in h:
        total = r.get("input_tokens", 0) + r.get("cache_write_tokens", 0) + r.get("cache_read_tokens", 0)
        p = prompts.get(r["system_sha"])
        if p:
            # total - probe total = this case's text minus the probe's tiny input
            case += max(0, total - p["probe_total_input"] + est_tokens(CALIBRATION_INPUT))
            used[r["system_sha"]] = used.get(r["system_sha"], 0) + 1
        else:
            uncached += max(0, total - overhead_tokens)
    return {"case_input_tokens": case, "uncached_prompt_input_tokens": uncached,
            "output_tokens": sum(r.get("output_tokens", 0) for r in h),
            "prompts": [{"system_tokens": prompts[s]["system_tokens"], "calls": n} for s, n in sorted(used.items())]}


def summarize(recs: list[dict], overhead_tokens: int = 0, prompts: dict | None = None) -> dict:
    """Raw totals, approximate overhead-subtracted Haiku input (overhead removed from the cached
    prefix first, since Claude Code's fixed prompt is the cached part), and the API-equivalent parts
    (see ``api_equivalent_parts``; needs ``prompts`` from ``Meter.calibrate_prompts``)."""
    h = [r for r in recs if r.get("kind") == "haiku" and r.get("ok")]
    j = [r for r in recs if r.get("kind") == "jev" and r.get("ok")]
    raw = {k: sum(r.get(k, 0) for r in h) for k in
           ("input_tokens", "output_tokens", "cache_write_tokens", "cache_read_tokens",
            "cache_write_1h_tokens", "cache_write_5m_tokens")}
    adj = {"input_tokens": 0, "cache_write_tokens": 0, "cache_read_tokens": 0,
           "cache_write_1h_tokens": 0, "cache_write_5m_tokens": 0, "output_tokens": raw["output_tokens"]}
    for r in h:
        left = overhead_tokens
        cr = r.get("cache_read_tokens", 0); take = min(cr, left); cr -= take; left -= take
        cw = r.get("cache_write_tokens", 0); take = min(cw, left); cw -= take; left -= take
        it = r.get("input_tokens", 0); take = min(it, left); it -= take
        w1h = r.get("cache_write_1h_tokens", 0)
        frac_1h = (w1h / r["cache_write_tokens"]) if r.get("cache_write_tokens") else 1.0
        adj["input_tokens"] += it; adj["cache_read_tokens"] += cr; adj["cache_write_tokens"] += cw
        adj["cache_write_1h_tokens"] += round(cw * frac_1h); adj["cache_write_5m_tokens"] += cw - round(cw * frac_1h)
    return {
        "haiku": {"calls": len(h), "raw": raw, "overhead_subtracted": adj, "overhead_tokens_per_call": overhead_tokens,
                  "api_equivalent": api_equivalent_parts(h, overhead_tokens, prompts)},
        "jev": {"requests": len(j), "questions": sum(r.get("questions", 0) for r in j),
                "input_tokens": sum(r.get("input_tokens", 0) for r in j),
                "input_tokens_estimated": any(r.get("input_tokens_estimated") for r in j)},
        "metered_calls": len(h) + len(j),
        "failed_calls": sum(1 for r in recs if not r.get("ok") and not r.get("rejected")),
        "rejected_calls": sum(1 for r in recs if r.get("rejected")),
    }
