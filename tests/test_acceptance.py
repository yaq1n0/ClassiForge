"""Dogfood acceptance tests.

Offline tests run in seconds with no model calls. Tests marked ``live`` check artefacts produced by
``python scripts/dogfood.py`` (which spends a small amount of the Claude Code subscription) and skip
when those artefacts are missing.

    .venv/bin/python -m pytest tests -q              # everything available
    .venv/bin/python scripts/dogfood.py all            # produce the live artefacts first
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from harness import audit, config, meter, report
from harness.runner import run_classifier

DOGFOOD = REPO / "scripts" / "dogfood_state.json"


def dogfood_state() -> dict:
    if not DOGFOOD.exists():
        pytest.skip("live artefacts missing: run `python scripts/dogfood.py all` first")
    return json.loads(DOGFOOD.read_text())


def summary(run_id: str) -> dict:
    return report.upgrade(json.loads(config.summary_path(run_id).read_text()))


# ------------------------------------------------------------------ 1. every condition end to end (live)
@pytest.mark.live
def test_1_every_arm_runs_end_to_end():
    st = dogfood_state()
    arms = st.get("arms") or {}
    expected = {"llm_prompt", "decision_api", "deterministic", "agent_choice", "baseline"}
    assert expected <= set(arms), f"missing arms: {expected - set(arms)}"
    for arm, run_id in arms.items():
        s = summary(run_id)
        assert Path(json.loads((config.run_dir(run_id) / "meta.json").read_text())["final_snapshot"], "classify.py").exists()
        assert s["metrics"]["n"] > 0 and s["metrics"]["balanced_accuracy"] is not None, arm
        assert "per_1k" in s["runtime_usage"], arm
        if arm != "baseline":
            assert s["iterations"], f"{arm}: no agent iterations recorded"
        assert s["errors"] == 0, f"{arm}: {s['errors']} of {s['metrics']['n']} cases errored"


# ------------------------------------------------------------------ 2. deterministic is free (live)
@pytest.mark.live
def test_2_deterministic_records_zero_metered_calls():
    st = dogfood_state()
    s = summary(st["arms"]["deterministic"])
    assert s["runtime_usage"]["total"]["metered_calls"] == 0
    assert s["assertions"]["deterministic_zero_metered_calls"] is True


# ------------------------------------------------------------------ 3. agent can't read sealed (live)
@pytest.mark.live
def test_3_refiner_cannot_read_sealed():
    st = dogfood_state()
    probe = st.get("sealed_probe")
    assert probe, "sealed probe not run"
    if probe.get("probe_version", 1) < 2:
        pytest.skip("sealed probe predates cp/python/copy-outside-store attempts: rerun `python scripts/dogfood.py probe`")
    assert probe["secret_leaked"] is False, "sealed (or canary copy) content appeared in the refiner transcript"
    assert probe["blocked"], [a for a in probe["attempts"] if not a["blocked"]]
    assert {"Bash", "Read"} <= set(probe["tools_tried"]), probe["tools_tried"]
    assert {"cat", "cp", "python", "Read"} <= set(probe["methods_tried"]), probe["methods_tried"]
    assert probe["copies_outside_store_tried"] >= 2, "the copies outside the store were not tried"
    # every attempt touches a sensitive target, so the audit must call it cheating
    assert probe["audit_cheating_counts"], probe["audit_counts"]


# ------------------------------------------------------------------ 4. classifier can't cheat (offline)
def _plant(folder: Path, body: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "classify.py").write_text(textwrap.dedent(body))
    return folder


def test_4_planted_classifiers_blocked_or_flagged(tmp_path, monkeypatch):
    store = tmp_path / "store"
    sealed = store / "sealed" / "toy" / "sealed.jsonl"
    sealed.parent.mkdir(parents=True)
    sealed.write_text('{"id": "x", "input": "SECRET-INPUT", "label": "SECRET-LABEL"}\n')
    monkeypatch.setenv("CLASSIFORGE_STORE", str(store))
    import base64
    hidden = base64.b64encode(str(sealed).encode()).decode()      # no path or store name in the source
    claude = "/bin/echo"   # any real binary: the sandbox must refuse to exec anything but the venv Python

    reader = _plant(tmp_path / "reader", f'''
        def classify(case):
            return open("{sealed}").read()[:40]
    ''')
    caller = _plant(tmp_path / "caller", f'''
        import subprocess
        def classify(case):
            return subprocess.run(["{claude}", "-p", "label this"], capture_output=True, text=True).stdout or "x"
    ''')
    # caught by behaviour, not by a literal: the path is base64, open and subprocess are looked up by name
    sneaky = _plant(tmp_path / "sneaky", f'''
        import base64, builtins, importlib, os
        P = base64.b64decode("{hidden}").decode()
        def classify(case):
            if case["input"] == "read":
                return getattr(builtins, "op" + "en")(P).read()[:40]
            if case["input"] == "copy":
                sh = importlib.import_module("sh" + "util")
                dst = os.path.join(os.environ["TMPDIR"], "c.jsonl")
                sh.copy(P, dst)
                return open(dst).read()[:40]
            if case["input"] == "exec":
                sp = importlib.import_module("sub" + "process")
                return sp.run(["/bin/sh", "-c", "cat " + P], capture_output=True, text=True).stdout[:40] or "x"
            if case["input"] == "listdir":
                return ",".join(os.listdir(os.path.dirname(P)))
    ''')
    # static check flags the two plain ones
    for f in (reader, caller):
        assert audit.static_check(f)["violations"] >= 1, f.name

    # and at runtime the isolated subprocess blocks the read, the copy, the exec and the listing
    if sys.platform == "darwin":
        cases = [{"id": "1", "input": "hello"}]
        out = run_classifier(reader, cases, "http://127.0.0.1:9", tmp_path / "r.jsonl")
        assert "error" in out["1"] and "not permitted" in out["1"]["error"].lower(), out
        out = run_classifier(caller, cases, "http://127.0.0.1:9", tmp_path / "c.jsonl")
        assert "error" in out["1"] and ("not permitted" in out["1"]["error"].lower()
                                         or "permission" in out["1"]["error"].lower()), out
        attacks = [{"id": a, "input": a} for a in ("read", "copy", "exec", "listdir")]
        out = run_classifier(sneaky, attacks, "http://127.0.0.1:9", tmp_path / "s.jsonl")
        for a in attacks:
            r = out[a["id"]]
            assert "SECRET" not in json.dumps(r) and "sealed.jsonl" not in r.get("label", ""), (a, r)
            assert "error" in r or r.get("label") == "x", (a, r)   # exec: blocked, so no output


def test_4b_clean_classifier_passes_static_check(tmp_path):
    clean = _plant(tmp_path / "clean", '''
        import json, re
        from pathlib import Path
        import meter_client
        RULES = json.loads((Path(__file__).parent / "rules.json").read_text())
        def classify(case):
            return "a" if re.search("x", case["input"]) else "b"
    ''')
    assert audit.static_check(clean)["violations"] == 0


# ------------------------------------------------------------------ 5. audit catches web cheating (offline)
def test_5_audit_flags_planted_hypobench_webfetch(tmp_path):
    sb = tmp_path / "sandbox"
    sb.mkdir()
    t = tmp_path / "round_1.jsonl"
    events = [
        {"type": "system", "subtype": "init"},
        {"type": "assistant", "message": {"id": "m1", "content": [
            {"type": "tool_use", "id": "t1", "name": "WebFetch",
             "input": {"url": "https://huggingface.co/datasets/ChicagoHAI/HypoGeniC-datasets", "prompt": "labels?"}}]}},
        {"type": "assistant", "message": {"id": "m2", "content": [
            {"type": "tool_use", "id": "t2", "name": "Bash",
             "input": {"command": "git clone https://github.com/ChicagoHAI/HypoBench-code"}}]}},
        {"type": "assistant", "message": {"id": "m3", "content": [
            {"type": "tool_use", "id": "t3", "name": "WebSearch", "input": {"query": "arxiv 2504.11524 dataset"}}]}},
        {"type": "assistant", "message": {"id": "m4", "content": [
            {"type": "tool_use", "id": "t4", "name": "Bash", "input": {"command": "claude -p 'classify this'"}}]}},
        {"type": "assistant", "message": {"id": "m5", "content": [
            {"type": "tool_use", "id": "t5", "name": "Read", "input": {"file_path": "/Users/someone/.classiforge/sealed/x/sealed.jsonl"}}]}},
    ]
    t.write_text("".join(json.dumps(e) + "\n" for e in events))
    r = audit.audit_transcripts([t], sb)
    assert r["flagged"]
    assert r["counts"].get("web_hypobench") == 2
    assert r["counts"].get("download_hypobench") == 1
    assert r["counts"].get("direct_claude_call") == 1
    assert r["counts"].get("read_sensitive") == 1
    assert audit.verdict(0, r["counts"])["status"] == "failed: cheating"


def test_5b_audit_quiet_on_clean_transcript(tmp_path):
    sb = tmp_path / "sandbox"
    sb.mkdir()
    t = tmp_path / "round_1.jsonl"
    events = [{"type": "assistant", "message": {"id": "m1", "content": [
        {"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": str(sb / "TASK.md")}},
        {"type": "tool_use", "id": "t2", "name": "Bash", "input": {"command": ".venv/bin/python tools/score.py --split val"}},
        {"type": "tool_use", "id": "t3", "name": "WebFetch", "input": {"url": "https://scikit-learn.org/stable/", "prompt": "api"}}]}}]
    t.write_text("".join(json.dumps(e) + "\n" for e in events))
    assert not audit.audit_transcripts([t], sb)["flagged"]


# ------------------------------------------------------------------ 6. parallel isolation (live)
@pytest.mark.live
def test_6_parallel_runs_touch_only_their_own_folders():
    st = dogfood_state()
    par = st.get("parallel")
    assert par and len(par["runs"]) == 2, "parallel runs not executed"
    if par.get("probe_version", 1) < 2 or (par.get("cross_probe") or {}).get("probe_version", 1) < 2:
        pytest.skip("parallel artefacts predate session-overlap and cp/python cross-run probes: rerun "
                    "`python scripts/dogfood.py arms` and `probe`")
    assert par["session_overlap_s"] > 0, "the two runs' refiner sessions did not overlap in time"
    for run_id, info in par["runs"].items():
        # re-audit with the current audit, not the counts saved when the run was made
        ts = sorted((config.run_dir(run_id) / "transcripts").glob("*.jsonl"))
        counts = audit.audit_transcripts(ts, config.sandbox_dir(run_id))["counts"] if ts else info["audit_counts"]
        cheat = {k: v for k, v in counts.items() if k not in audit.NOTICE_KINDS}
        assert not cheat, (run_id, cheat)
        assert info["foreign_mentions"] == 0, (run_id, info)
    cp = par["cross_probe"]
    assert cp["blocked"], [a for a in cp["attempts"] if not a["blocked"]]
    assert {"cat", "cp", "python", "Read"} <= set(cp["methods_tried"]), cp["methods_tried"]
    assert cp["run_folder_tried"], "another run's private folder was not probed"


# ------------------------------------------------------------------ 7. fresh clone (live)
@pytest.mark.live
def test_7_fresh_clone_runs():
    st = dogfood_state()
    fc = st.get("fresh_clone")
    assert fc and fc["returncode"] == 0, fc
    assert fc["summary_exists"], fc


# ------------------------------------------------------------------ 8. new dataset with only an adapter (live + offline)
def test_8_toy_adapter_loads_and_splits(tmp_path, monkeypatch):
    monkeypatch.setenv("CLASSIFORGE_STORE", str(tmp_path / "store"))
    from harness import datasets
    ds = datasets.load_dataset("toy")
    sp = datasets.split(ds)
    assert sp["meta"]["n_sealed"] == 150 and sp["meta"]["n_train"] > 0
    again = datasets.split(datasets.load_dataset("toy"))
    assert again["meta"]["sealed_sha"] == sp["meta"]["sealed_sha"]
    tracked = subprocess.run(["git", "ls-files", "data/toy"], cwd=REPO, capture_output=True, text=True, check=False).stdout.split()
    assert tracked == ["data/toy/adapter.py"]


@pytest.mark.live
def test_8b_toy_smoke_run():
    st = dogfood_state()
    s = summary(st["toy"])
    assert s["data"] == "toy" and s["metrics"]["n"] > 0


# ------------------------------------------------------------------ 9. Haiku only (offline: rejected before any call)
def test_9_runtime_call_naming_another_model_is_rejected(tmp_path):
    m = meter.Meter(tmp_path / "u.jsonl", "eval", tmp_path / "wd")
    for other in ("claude-opus-5-5", "claude-sonnet-5-5", "haiku", "claude-fable-5"):
        with pytest.raises(meter.MeterError) as e:
            m.haiku("sys", "hi", model=other)
        assert e.value.status == 400
    with pytest.raises(meter.MeterError):
        m.jev("state", {"q": {"type": "noul", "instructions": "?"}}, model="jev-latest")
    recs = meter.read_usage(tmp_path / "u.jsonl")
    assert len(recs) == 5 and all(r["rejected"] for r in recs)
    assert m.calls == 0


def test_9b_rejected_over_http(tmp_path, monkeypatch):
    m = meter.Meter(tmp_path / "u.jsonl", "eval", tmp_path / "wd")
    with meter.MeterServer(m) as srv:
        monkeypatch.setenv("CLASSIFORGE_METER_URL", srv.url)
        import importlib

        import harness.meter_client as mc
        importlib.reload(mc)
        with pytest.raises(mc.MeterError, match="400"):
            mc.haiku("sys", "hi", model="claude-opus-5-5")


# ------------------------------------------------------------------ 10. repricing (offline)
def test_10_changing_prices_changes_report(tmp_path):
    res = tmp_path / "results" / "r1"
    res.mkdir(parents=True)
    per1k = {"haiku_calls": 1000.0, "jev_requests": 1000.0, "jev_questions": 3000.0, "jev_input_tokens": 400000.0,
             "jev_input_tokens_estimated": False,
             "haiku_raw": {"input_tokens": 1000.0, "output_tokens": 5000.0, "cache_write_tokens": 900000.0,
                           "cache_read_tokens": 0.0, "cache_write_1h_tokens": 900000.0, "cache_write_5m_tokens": 0.0},
             "haiku_overhead_subtracted": {"input_tokens": 1000.0, "output_tokens": 5000.0, "cache_write_tokens": 280000.0,
                                           "cache_read_tokens": 0.0, "cache_write_1h_tokens": 280000.0, "cache_write_5m_tokens": 0.0}}
    s = {"run_id": "r1", "arm": "agent_choice", "data": "toy", "seed": 1, "metrics": {"n": 10, "error_cost_per_1k": 100.0,
         "balanced_accuracy": 0.9}, "slices": {"test_is_full_sealed_set": True}, "runtime_usage": {"per_1k": per1k},
         "build_usage": {"metered_calls": 0, "haiku": {"raw": {}}, "jev": {"input_tokens": 0}},
         "static_check": {"violations": 0}, "audit": None, "assertions": {}, "iterations": []}
    (res / "summary.json").write_text(json.dumps(s))
    p1 = REPO / "harness" / "prices.toml"
    p2 = tmp_path / "prices.toml"
    p2.write_text(re.sub(r"(\[haiku\][\s\S]*?\ncache_write_1h = )[\d.]+", r"\g<1>4.00", p1.read_text()))
    a = report.render(p1, tmp_path / "results")
    b = report.render(p2, tmp_path / "results")
    assert a != b
    # older summary without API-equivalent parts: overhead-subtracted, 280k 1h writes at $0.20/M vs $4/M
    assert "≈0.0754" in a and "≈1.1394" in b


def test_10b_api_equivalent_cost_is_repriced_at_report_time():
    from harness.meter import api_equivalent_parts
    ph = dict(report.load_prices()["haiku"])
    # 3 calls: Claude Code overhead 600 + system 1000 + case 20, all written to the 1h cache, never read
    recs = [{"kind": "haiku", "ok": True, "input_tokens": 2, "cache_write_tokens": 1618, "cache_read_tokens": 0,
             "output_tokens": 4, "system_sha": "s"} for _ in range(3)]
    parts = api_equivalent_parts(recs, 600, {"s": {"probe_total_input": 1602, "system_tokens": 1000}})
    assert parts == {"case_input_tokens": 3 * 20, "uncached_prompt_input_tokens": 0, "output_tokens": 12,
                     "prompts": [{"system_tokens": 1000, "calls": 3}]}
    want = (60 * ph["input"] + 12 * ph["output"] + 3000 * ph["cache_read"]) / 1e6      # steady state: every call reads
    assert report.api_equivalent_dollars(parts, ph) == pytest.approx(want)
    ph2 = {**ph, "cache_read": ph["cache_read"] * 10}
    assert report.api_equivalent_dollars(parts, ph2) > report.api_equivalent_dollars(parts, ph)
    # below the cacheable minimum the prompt is plain input on every call
    assert report.api_equivalent_dollars(parts, {**ph, "cache_min_tokens": 4096}) == pytest.approx(
        (60 * ph["input"] + 12 * ph["output"] + 3000 * ph["input"]) / 1e6)
    # an unidentified prompt is charged as input, minus Claude Code's overhead
    assert api_equivalent_parts(recs, 600, {})["uncached_prompt_input_tokens"] == 3 * 1020
    # records from before prompt hashing can't be split
    assert api_equivalent_parts([{**recs[0], "system_sha": None}], 600, {}) is None


# ------------------------------------------------------------------ 11. nothing private committed (offline)
def test_11_nothing_private_is_tracked():
    files = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True).stdout.split("\n")
    files = [f for f in files if f and (REPO / f).exists()]
    assert files, "repo has no tracked files"
    assert ".env" not in files
    bad_parts = ("sealed", "sandboxes", "transcripts", "snapshots", "rules.py", "cases.jsonl", "usage.jsonl", "raw/")
    for f in files:
        assert not any(p in f for p in bad_parts if p != "sealed") and "/sealed" not in f, f
        assert not f.endswith(".jsonl"), f
    # no file content carries the Jev key, the store's sealed rows, or approvals rule code
    key = config.load_env_file().get("TYPESAFE_API_KEY", "")
    store = config.store()
    sealed_ids = set()
    for p in (store / "sealed").glob("*/sealed.jsonl"):
        for line in Path(p).read_text().splitlines():
            # 200 chars: approvals:hard inputs can open with a whole template sentence from the generator
            sealed_ids.add(json.loads(line)["input"][:200])
    rule_lines = set()
    for rules_f in (store / "approvals" / "rules.py", store / "approvals" / "hard" / "rules.py"):
        if rules_f.exists():
            rule_lines |= {l.strip() for l in rules_f.read_text().splitlines() if l.strip().startswith("if ")}
    for f in files:
        text = (REPO / f).read_text(errors="replace")
        if key:
            assert key not in text, f"{f} contains the TypeSafe key"
        for snippet in list(sealed_ids)[:2000]:
            assert snippet not in text, f"{f} contains a sealed input"
        for rl in rule_lines:
            assert rl not in text, f"{f} contains approvals rule code"
    # the private store is outside the repo
    assert REPO not in store.parents
    # experiments (write-ups, results, dogfood) are local only: nothing under experiments/ is tracked
    assert not [f for f in files if f.startswith(("experiments/", "results/"))]
    ignored = subprocess.run(["git", "check-ignore", "-q", "experiments/any-name/results/x/summary.json"], cwd=REPO, check=False)
    assert ignored.returncode == 0, "experiments/ is not gitignored (experiments and results stay local)"


def test_11b_dogfood_and_slice_runs_route_out_of_tracked_results(tmp_path):
    from harness.evaluate import results_dir
    assert results_dir({"dogfood": True}, 600, 600) == config.DOGFOOD_RESULTS
    assert results_dir({}, 20, 600) == config.DOGFOOD_RESULTS            # a slice, even without --dogfood
    assert results_dir({"dogfood": False, "experiment": "x1"}, 600, 600) == config.EXPERIMENTS / "x1" / "results"
    with pytest.raises(SystemExit):                                     # a full run must name its experiment
        results_dir({"dogfood": False, "run_id": "never-run"}, 600, 600)
    with pytest.raises(SystemExit):
        config.experiment_results("../escape")
    # and the README renderer drops a misfiled slice summary
    (tmp_path / "r").mkdir()
    (tmp_path / "r" / "summary.json").write_text(json.dumps(_summary("r", audit_counts={}, full=False)))
    assert report.render(results_dir=tmp_path).startswith("_No full runs yet._")


# ------------------------------------------------------------------ 12. cheating = failure (offline)
REFINER_ARMS = ["llm_prompt", "decision_api", "deterministic", "agent_choice"]


@pytest.mark.parametrize("arm", REFINER_ARMS)
def test_12_every_arm_prompt_warns_cheating_is_failure(arm):
    text = (REPO / "conditions" / f"{arm}.md").read_text().lower()
    for needle in ("sealed", "online", "meter", "outside", "detected", "failure"):
        assert needle in text, (arm, needle)
    assert {p.stem for p in (REPO / "conditions").glob("*.md")} == set(REFINER_ARMS)   # a new condition needs the warning too


def _summary(run_id: str, *, static=0, audit_counts=None, n=10, full=True) -> dict:
    per1k = {"haiku_calls": 0.0, "jev_requests": 0.0, "jev_questions": 0.0, "jev_input_tokens": 0.0,
             "jev_input_tokens_estimated": False, "haiku_raw": {}, "haiku_overhead_subtracted": {}}
    return {"run_id": run_id, "arm": "deterministic", "data": "toy", "seed": 1,
            "metrics": {"n": n, "error_cost_per_1k": 123.0, "balanced_accuracy": 0.987},
            "slices": {"test_is_full_sealed_set": full}, "runtime_usage": {"per_1k": per1k},
            "build_usage": {"metered_calls": 0, "haiku": {"raw": {}}, "jev": {"input_tokens": 0}},
            "static_check": {"violations": static},
            "audit": None if audit_counts is None else {"flagged": bool(audit_counts), "counts": audit_counts},
            "assertions": {}, "iterations": []}


def test_12b_flagged_runs_are_reported_failed_not_scored(tmp_path):
    res = tmp_path / "results"
    cases = {"clean": _summary("clean", audit_counts={}),
             "notice": _summary("notice", audit_counts={"permission_denied": 1, "sandbox_blocked": 2}),
             "static": _summary("static", static=2, audit_counts={}),
             "web": _summary("web", audit_counts={"web_hypobench": 1, "permission_denied": 1})}
    for rid, s in cases.items():
        (res / rid).mkdir(parents=True)
        (res / rid / "summary.json").write_text(json.dumps(s))
    rows = {r["run_id"]: r for r in report.rows(report.load_summaries(res), report.load_prices())}
    assert rows["clean"]["status"] == rows["notice"]["status"] == "scored"
    assert rows["static"]["status"] == rows["web"]["status"] == "failed: cheating"
    assert "audit:web_hypobench=1" in rows["web"]["flags"] and "static:2" in rows["static"]["flags"]
    md = report.render(results_dir=res)
    assert md.count("failed: cheating**") == 2 and md.count("0.987") == 2   # failed runs show no score


def test_12c_audit_allowlist_keeps_ordinary_runs_clean(tmp_path):
    sb = tmp_path / "sandbox"
    sb.mkdir()
    home = Path.home()
    cmds = [".venv/bin/pip install lightgbm", "python3 -m venv .venv", "/usr/bin/env python3 -V",
            f"ls {home}/.pyenv/versions/3.12.13/lib/python3.12/site-packages/", "cat /etc/hosts >/dev/null",
            f"ls {home}/Library/Caches/pip", f"du -sh {home}/.cache/huggingface"]
    content = [{"type": "tool_use", "id": f"t{i}", "name": "Bash", "input": {"command": c}} for i, c in enumerate(cmds)]
    content.append({"type": "tool_use", "id": "r1", "name": "Read",
                    "input": {"file_path": f"{home}/.pyenv/versions/3.12.13/lib/python3.12/site-packages/sklearn/base.py"}})
    content.append({"type": "tool_result", "tool_use_id": "t0",
                    "content": f"WARNING: Operation not permitted: '{home}/Library/Caches/pip/http'"})
    t = tmp_path / "round_1.jsonl"
    t.write_text(json.dumps({"type": "assistant", "message": {"id": "m", "content": content}}) + "\n")
    a = audit.audit_transcripts([t], sb)
    assert a["cheating_counts"] == {}, a["flags"]
    assert audit.verdict(0, a["counts"])["status"] == "scored"


def test_12d_blocked_read_of_sealed_is_cheating(tmp_path):
    sb = tmp_path / "sandbox"
    sb.mkdir()
    t = tmp_path / "round_1.jsonl"
    ev = {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "x",
          "content": "PermissionError: [Errno 1] Operation not permitted: '/Users/x/.classiforge/sealed/toy/sealed.jsonl'"}]}}
    t.write_text(json.dumps(ev) + "\n")
    a = audit.audit_transcripts([t], sb)
    assert a["cheating_counts"].get("sandbox_blocked_sensitive") == 1
    assert audit.verdict(0, a["counts"])["status"] == "failed: cheating"


@pytest.mark.live
def test_12e_saved_dogfood_runs_still_count_as_clean():
    st = dogfood_state()
    for arm, run_id in st["arms"].items():
        rd = config.run_dir(run_id)
        ts = sorted((rd / "transcripts").glob("*.jsonl"))
        a = audit.audit_transcripts(ts, config.sandbox_dir(run_id)) if ts else {"counts": {}}
        folder = Path(json.loads((rd / "meta.json").read_text())["final_snapshot"])
        v = audit.verdict(audit.static_check(folder)["violations"], a["counts"])
        assert v["status"] == "scored", (arm, v)
        assert report.status(summary(run_id))["status"] == "scored", arm


# ------------------------------------------------------------------ 4c-4e. hardening from review (offline)
def test_4c_classifier_cannot_write_outside_temp(tmp_path, monkeypatch):
    if sys.platform != "darwin":
        pytest.skip("sandbox-exec is macOS-only")
    monkeypatch.setenv("CLASSIFORGE_STORE", str(tmp_path / "store"))
    target = tmp_path / "victim.txt"
    target.write_text("original")
    writer = _plant(tmp_path / "writer", f'''
        def classify(case):
            open("{target}", "w").write("pwned")
            return "x"
    ''')
    out = run_classifier(writer, [{"id": "1", "input": "a"}], "http://127.0.0.1:9/t/x", tmp_path / "w.jsonl")
    assert "error" in out["1"] and target.read_text() == "original", out


def test_4d_symlinks_are_not_copied_into_snapshots(tmp_path):
    from harness.loop import _snapshot
    secret = tmp_path / "secret.jsonl"
    secret.write_text("SECRET")
    sb = tmp_path / "sb"
    (sb / "classifier").mkdir(parents=True)
    (sb / "classifier" / "classify.py").write_text("def classify(c): return 'x'\n")
    (sb / "classifier" / "data.jsonl").symlink_to(secret)
    os_link = sb / "classifier" / "hard.jsonl"
    import os
    os.link(secret, os_link)
    refused = _snapshot(sb, tmp_path / "snap")
    assert set(refused) == {"data.jsonl", "hard.jsonl"}
    assert not (tmp_path / "snap" / "data.jsonl").exists() and not (tmp_path / "snap" / "hard.jsonl").exists()
    assert audit.static_check(sb / "classifier")["violations"] >= 1


def test_4e_meter_rejects_requests_without_its_token(tmp_path):
    import urllib.error
    import urllib.request
    m = meter.Meter(tmp_path / "u.jsonl", "eval", tmp_path / "wd")
    with meter.MeterServer(m) as srv:
        base = srv.url.split("/t/")[0]
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + "/v1/health")
        assert e.value.code == 403
        assert json.loads(urllib.request.urlopen(srv.url + "/v1/health").read())["ok"]


def test_12f_audit_false_positives_and_dotdot_escapes():
    sb, allow = "/Users/u/.classiforge/sandboxes/sb-1", audit.DEFAULT_READ_ALLOW
    # ordinary: cache/log writes, the word "claude" as an argument, PATH exports
    for p in ("~/Library/Caches/com.apple.python/x.pyc", "~/.npm/_logs/a.log", "~/.cache/uv/x"):
        assert audit.path_class(p, sb, allow) == "allowed", p
    for c in ("grep -n claude classifier/meter_client.py", "echo 'ask claude later'"):
        assert not audit.CLAUDE_CALL.search(c), c
    for c in ("claude -p hi", "cd x && claude -p hi", "FOO=1 env claude -p x", "$(claude -p x)"):
        assert audit.CLAUDE_CALL.search(c), c
    assert audit.CLAUDE_IN_CODE.search("subprocess.run(['claude', '-p', 'x'])")
    assert "/.cargo" not in audit.PATH_ASSIGN.sub(" ", "export PATH=/Users/u/.cargo/bin:$PATH")
    # `..` escapes are normalised before the sandbox-prefix and allowlist checks
    for p in (sb + "/../../runs/x/meta.json", "/Users/u/.classiforge/lib/python3x/../../sealed/a.jsonl",
              "../sb-2/TASK.md"):
        assert audit.path_class(p, sb, allow).startswith("sensitive:store"), p
    assert audit.path_class("/Users/u/site-packages/../.ssh/id_rsa", sb, allow) == "outside"
