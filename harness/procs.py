"""Kill the processes a classifier-building agent session or a classifier started, and nothing else.

SAFETY FIRST. An earlier version also matched processes by "sandbox signature" (asking the kernel
whether a pid could read certain paths). On macOS that check matched unrelated processes and one
test run SIGKILLed 209 of the user's processes, including Firefox and Terminal. Never identify kill
targets by anything but provable lineage. Every target must pass ALL of:

1. **Lineage:** the tracked root itself, or a process whose parent chain (pid + start time, so a
   reused pid never matches) leads to the root, as seen by the poller; or a member of the root's
   own process group, used only when the root really leads its own group (``start_new_session``)
   AND the root is still in the process table with the start time recorded for it (once the root
   is gone its pid, and so the group id, can be reused by an unrelated job). Callers kill before
   reaping the root, so its pid stays reserved (zombie) while they do.
2. **Start time:** started no earlier than the tracker was created (minus a small clock margin).
   Anything older than the session cannot belong to it.
3. **Not us:** never this process or any of its ancestors.

And a circuit breaker: if a sweep would kill more than ``MAX_TARGETS`` processes, it kills nothing,
and reports ``aborted``. A session legitimately has a handful of processes; hundreds means a bug.

Known gap, accepted: a process that double-forks and is reparented to launchd before the poller
sees it escapes. The eval OS sandbox (no network, deny-by-default reads) and the audit cover that;
killing it is not worth any risk to the user's other processes.
"""
from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import threading
import time
from collections.abc import Callable

MAX_TARGETS = 64
START_MARGIN_S = 2.0


def _parse_lstart(s: str) -> float | None:
    s = " ".join(s.split())
    for fmt in ("%a %b %d %H:%M:%S %Y", "%a %d %b %H:%M:%S %Y"):
        try:
            return time.mktime(time.strptime(s, fmt))
        except ValueError:
            pass
    return None   # unparseable start time: the process is never a target


def process_table() -> dict[int, dict]:
    """{pid: {ppid, pgid, start, start_ts, zombie}} for this user's processes. Zombies are kept
    (marked) because an exited-but-unreaped root still reserves its pid and group id."""
    out = subprocess.run(["ps", "-axo", "pid=,ppid=,pgid=,uid=,stat=,lstart="], capture_output=True, text=True,
                         env={**os.environ, "LC_ALL": "C", "LANG": "C"}, check=False).stdout
    uid = os.getuid()
    table = {}
    for line in out.splitlines():
        parts = line.split(None, 5)
        if len(parts) < 6:
            continue
        try:
            pid, ppid, pgid, u = (int(x) for x in parts[:4])
        except ValueError:
            continue
        if u == uid:
            start = parts[5].strip()
            table[pid] = {"ppid": ppid, "pgid": pgid, "start": start, "start_ts": _parse_lstart(start),
                          "zombie": parts[4].startswith("Z")}
    return table


def _protected(table: dict[int, dict]) -> set[int]:
    """This process and all its ancestors."""
    out = {0, 1, os.getpid(), os.getppid()}
    pid = os.getppid()
    while pid in table and table[pid]["ppid"] not in out:
        pid = table[pid]["ppid"]
        out.add(pid)
    return out


class Tracker:
    """Track a process started with ``start_new_session=True`` and everything descended from it."""

    def __init__(self, root_pid: int, poll_s: float = 0.2, *,
                 table_fn: Callable[[], dict] = process_table,
                 kill_fn: Callable[[int, int], None] = os.kill,
                 killpg_fn: Callable[[int, int], None] | None = None,   # unused: no group-wide signals
                 now: float | None = None):
        self.root = root_pid
        self.poll_s = poll_s
        self._table = table_fn
        self._kill = kill_fn
        self.created = (time.time() if now is None else now) - START_MARGIN_S
        try:
            self.root_leads_group = os.getpgid(root_pid) == root_pid
        except (ProcessLookupError, PermissionError, OSError):
            self.root_leads_group = False
        self.seen: dict[int, str] = {}           # pid -> start time
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._scan()
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def _new_enough(self, info: dict) -> bool:
        ts = info.get("start_ts")
        return ts is not None and ts >= self.created

    def _scan(self) -> dict:
        table = self._table()
        with self._lock:
            if self.root in table and self._new_enough(table[self.root]):
                self.seen.setdefault(self.root, table[self.root]["start"])
            changed = True
            while changed:
                changed = False
                for pid, info in table.items():
                    if pid in self.seen or not self._new_enough(info):
                        continue
                    ppid = info["ppid"]
                    if ppid in self.seen and table.get(ppid, {}).get("start") == self.seen[ppid]:
                        self.seen[pid] = info["start"]
                        changed = True
        return table

    def _loop(self) -> None:
        while not self._stop.wait(self.poll_s):
            with contextlib.suppress(Exception):   # polling must never kill the session
                self._scan()

    def _root_alive(self, table: dict[int, dict]) -> bool:
        """The original root (same pid AND start time) still holds its pid: running, or exited but
        not yet reaped (a zombie), so its process group id can't belong to anyone else."""
        with self._lock:
            want = self.seen.get(self.root)
        info = table.get(self.root)
        return want is not None and info is not None and info["start"] == want

    def wait_root_exit(self, timeout_s: float) -> bool:
        """Wait (without reaping it, so its pid stays reserved) until the root has exited."""
        end = time.time() + timeout_s
        while time.time() < end:
            table = self._table()
            if not self._root_alive(table) or table[self.root].get("zombie"):
                return True
            time.sleep(0.2)
        return False

    def targets(self) -> dict[int, dict]:
        table = self._scan()
        protected = _protected(table)
        out = {}
        with self._lock:
            for pid, start in self.seen.items():
                info = table.get(pid)
                if info and info["start"] == start:
                    out[pid] = info
        if self.root_leads_group and self._root_alive(table):
            for pid, info in table.items():
                if info["pgid"] == self.root and self._new_enough(info):
                    out[pid] = info
        return {p: i for p, i in out.items()
                if p not in protected and self._new_enough(i) and not i.get("zombie")}   # zombies are dead

    def kill_all(self, rounds: int = 20) -> dict:
        """SIGKILL this session's processes until a sweep finds none. Never more than MAX_TARGETS."""
        self._stop.set()
        killed: dict[int, dict] = {}
        for _ in range(rounds):
            tg = self.targets()
            if not tg:
                break
            if len(tg) > MAX_TARGETS:
                return {"killed": len(killed), "escaped": [], "survivors": sorted(tg),
                        "aborted": f"refused to kill {len(tg)} processes (limit {MAX_TARGETS})"}
            for pid, info in tg.items():
                try:
                    self._kill(pid, signal.SIGKILL)
                    killed[pid] = info
                except (ProcessLookupError, PermissionError):
                    pass
            time.sleep(0.1)
        survivors = self.targets()
        return {"killed": len(killed),
                "escaped": sorted(p for p, i in killed.items() if i["pgid"] != self.root),
                "survivors": sorted(survivors)}

    def terminate(self) -> None:
        """Polite stop: SIGTERM to each current target (the same checks as ``kill_all``; no
        group-wide signal, so nothing outside the verified targets can be reached)."""
        tg = self.targets()
        if len(tg) > MAX_TARGETS:
            return
        for pid in tg:
            try:
                self._kill(pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
