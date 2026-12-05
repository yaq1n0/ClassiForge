"""Score a run's final snapshot on the sealed test set, once. The only module that reads sealed data.

Labels never leave this process: the classifier runs in a separate subprocess (harness/runner.py)
that receives inputs only. Writes ``experiments/<name>/results/<run_id>/summary.json`` (metrics, usage, flags; no
sealed data, no hidden rules) and full details to the private run folder. Dogfood and slice runs
(``--dogfood``, or a test sample smaller than the sealed set) go to the gitignored
``experiments/_dogfood/results/<run_id>/`` instead and never reach an experiment's table.

Before scoring it checks the frozen venv's hash (``sandbox.freeze_venv``). After scoring it runs:

- the static check on the classifier folder and on what the agent added to its venv;
- the transcript audit;
- the memorisation check (``harness.memorisation``): sealed inputs, ids or digests in the snapshot
  or the added venv files;
- the condition's rules on metered calls (deterministic: none; decision API: no Haiku; LLM prompt: no Jev);
- for the deterministic condition, its definition: the same input gets the same output (up to
  ``DETERMINISM_N`` sealed cases are classified a second time in a fresh process and must match),
  and no local generative LLM (``audit.generative_llm_check``).

A static-check violation, cheating audit flag or memorisation hit gives ``status: "failed: cheating"``;
otherwise a broken condition rule gives ``"failed: rule violation"``. Neither is scored in the report.

Usage counts only each case's final attempt: a resumed evaluation retries errored cases, and the
calls of the superseded attempts stay in the raw log but not in the summary.

CLI: python -m harness.evaluate <run_id>     (resumes a partly evaluated snapshot)
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from harness import config, datasets, memorisation, sandbox
from harness.audit import (
    audit_transcripts,
    changed_files,
    generative_llm_check,
    size_and_weights,
    static_check,
    venv_check,
    verdict,
)
from harness.meter import Meter, MeterServer, read_usage, summarize
from harness.metrics import score
from harness.recovery import recover
from harness.runner import run_classifier

RECOVERY_ARMS = {"deterministic", "decision_api"}
# Condition rules on evaluation-phase metered calls: (assertion name, allowed kinds of call). Every call
# record counts, failed or rejected ones too, and every attempt, superseded ones too.
ARM_RULES = {"deterministic": ("deterministic_zero_metered_calls", set()),
             "decision_api": ("decision_api_zero_haiku_calls", {"jev"}),
             "llm_prompt": ("llm_prompt_zero_jev_calls", {"haiku"})}


DETERMINISM_N = 200        # sealed cases classified a second time, in a fresh process, in another order


def arm_rules(arm: str, recs: list[dict]) -> dict[str, bool]:
    if arm not in ARM_RULES:
        return {}
    name, allowed = ARM_RULES[arm]
    return {name: not any(r.get("kind") not in allowed for r in recs if r.get("kind") in ("haiku", "jev"))}


def _outcome(p: dict | None) -> str:
    p = p or {}
    return ("label", p["label"]) if "label" in p else ("error", "")


def determinism_check(folder: Path, cases: list[dict], first: dict[str, dict], meter_url: str, out_path: Path,
                      **run_kw) -> dict:
    """The deterministic condition's definition, checked by behaviour: classify up to DETERMINISM_N of the
    same cases again, in a fresh process (new random ids, shuffled order), and require the same
    output (the same label, or an error both times) for every one."""
    sub = random.Random(0).sample(cases, min(DETERMINISM_N, len(cases)))
    out_path.unlink(missing_ok=True)          # always a fresh second pass, never a resume
    second = run_classifier(folder, sub, meter_url, out_path, **run_kw)
    diffs = sum(1 for c in sub if _outcome(first.get(c["id"])) != _outcome(second.get(c["id"])))
    return {"n": len(sub), "differences": diffs, "same_output_twice": diffs == 0}


def counted_usage(recs: list[dict], final: set[tuple[str, str]],
                  issued: set[tuple[str, str]]) -> tuple[list[dict], int, int]:
    """Drop only records tagged with an (attempt, case token) the harness issued (``issued``, from
    ``runner.ISSUED``) and that isn't that case's final attempt. Untagged records (e.g. calls from
    threads the classifier started) count. A tag the harness never issued can only be forged by
    the classifier (to hide calls as "superseded"): it is counted, and reported (3rd value) when its
    attempt is one the harness issued (the worker sets the attempt; a classifier that also forges
    the attempt hides nothing, since unknown tags are counted)."""
    out, dropped, forged = [], 0, 0
    attempts = {a for a, _ in issued}
    for r in recs:
        tag = (r.get("attempt"), r.get("case"))
        if r.get("case") and tag not in issued:
            # counted either way; "forged" only within an attempt the harness knows (one from
            # before issued tokens were recorded, e.g. a resumed older evaluation, isn't)
            forged += r.get("attempt") in attempts
            out.append(r)
        elif r.get("case") and tag not in final:
            dropped += 1
        else:
            out.append(r)
    return out, dropped, forged


def issued_tokens(folder: Path) -> set[tuple[str, str]]:
    from harness.runner import ISSUED
    f = Path(folder) / ISSUED
    if not f.exists():
        return set()
    return {(r["attempt"], r["tok"]) for r in map(json.loads, filter(str.strip, open(f)))}


def read_sealed(ds_name: str) -> list[dict]:
    p = datasets.sealed_path(ds_name)
    return [json.loads(l) for l in open(p) if l.strip()]


def per_1k(x: float, n: int) -> float:
    return round(1000 * x / n, 3) if n else 0.0


def _usage_per_1k(u: dict, n: int) -> dict:
    h, j = u["haiku"], u["jev"]
    return {
        "haiku_calls": per_1k(h["calls"], n),
        "haiku_raw": {k: per_1k(v, n) for k, v in h["raw"].items()},
        "haiku_overhead_subtracted": {k: per_1k(v, n) for k, v in h["overhead_subtracted"].items()},
        "haiku_api_equivalent": None if h.get("api_equivalent") is None else {
            "case_input_tokens": per_1k(h["api_equivalent"]["case_input_tokens"], n),
            "uncached_prompt_input_tokens": per_1k(h["api_equivalent"]["uncached_prompt_input_tokens"], n),
            "output_tokens": per_1k(h["api_equivalent"]["output_tokens"], n),
            "prompts": h["api_equivalent"]["prompts"]},          # totals: caching depends on call count
        "jev_requests": per_1k(j["requests"], n),
        "jev_questions": per_1k(j["questions"], n),
        "jev_input_tokens": per_1k(j["input_tokens"], n),
        "jev_input_tokens_estimated": j["input_tokens_estimated"],
    }


def is_dogfood(meta: dict, n: int, sealed_total: int) -> bool:
    return bool(meta.get("dogfood")) or n != sealed_total


def results_dir(meta: dict, n: int, sealed_total: int) -> Path:
    """experiments/<name>/results/ for full runs; the gitignored dogfood folder for dogfood and slices.
    A run from before experiments were named stays where its summary already is."""
    if is_dogfood(meta, n, sealed_total):
        return config.DOGFOOD_RESULTS
    if meta.get("experiment"):
        return config.experiment_results(meta["experiment"])
    try:
        return config.summary_path(meta["run_id"]).parent.parent
    except (FileNotFoundError, KeyError):
        raise SystemExit("this run has no experiment name; rerun it with run.py --experiment NAME")


ITERATION_KEYS = {"round": "iteration", "refiner_cost_usd_reported": "agent_cost_usd_reported",
                  "refiner_usage": "agent_usage"}

LIMIT_MARKERS = (b"usage_limit_reached", b"hit your 5-hour limit", b"hit your weekly limit", b"rate_limit_error")


def usage_limit_hit(rd: Path) -> bool:
    """Did any agent session or metered call in this run hit the plan's usage limit? Such a run
    was built under failing calls, so it's reported as invalid, not scored."""
    files = [*rd.glob("transcripts/*.jsonl"), rd / "usage.jsonl", *rd.glob("eval/*.stderr.txt")]
    for f in files:
        try:
            with open(f, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    if any(m in chunk for m in LIMIT_MARKERS):
                        return True
        except OSError:
            continue
    return False


def evaluate(run_id: str) -> dict:
    rd = config.run_dir(run_id)
    meta = json.loads((rd / "meta.json").read_text())
    cfg = config.load()["run"]
    ds = datasets.load_dataset(meta["data"])
    sealed = read_sealed(ds.name)
    test = datasets.sample(sealed, meta.get("test_n", 0), meta["seed"])
    dest = results_dir(meta, len(test), len(sealed))   # fail on a missing experiment name before scoring
    folder = Path(meta["final_snapshot"])
    python = meta.get("python") or sys.executable
    extra_read = [Path(p) for p in meta.get("extra_read", [])]
    frozen = meta.get("venv_frozen")
    if frozen:
        sandbox.verify_frozen(run_id, frozen["sha256"])

    meter = Meter(rd / "usage.jsonl", "eval", rd / "haiku_wd")
    if "calibration" not in meta:
        meta["calibration"] = meter.calibrate()
        (rd / "meta.json").write_text(json.dumps(meta, indent=1))
    overhead = meta["calibration"]["overhead_tokens"]

    determinism = None
    with MeterServer(meter) as srv:
        run_kw = {"python": python, "concurrency": cfg["eval_concurrency"], "extra_read": extra_read}
        preds = run_classifier(folder, test, srv.url, rd / "eval" / "predictions.jsonl", **run_kw)
        if meta["arm"] == "deterministic":
            determinism = determinism_check(folder, test, preds, srv.url, rd / "eval" / "determinism.jsonl", **run_kw)
    truth = [c["label"] for c in test]
    pred = [preds.get(c["id"], {}).get("label", "") for c in test]
    m = score(truth, pred, ds.labels, ds.cost_matrix())
    n = len(test)

    all_eval = read_usage(rd / "usage.jsonl", "eval")    # includes the determinism pass (never counted)
    final = {(p["attempt"], p["tok"]) for p in (preds.get(c["id"]) or {} for c in test) if p.get("attempt")}
    eval_recs, superseded, forged_tags = counted_usage(all_eval, final, issued_tokens(rd / "eval"))
    # measure each recurring system prompt once per snapshot, for the API-equivalent headline
    def _save_prompts(p: dict) -> None:
        meta["calibration"]["system_prompts"] = dict(p)
        (rd / "meta.json").write_text(json.dumps(meta, indent=1))
    prompts = meter.calibrate_prompts(eval_recs, overhead, meta["calibration"].get("system_prompts"),
                                      on_progress=_save_prompts)
    eval_u = summarize(eval_recs, overhead, prompts)
    build_u = summarize(read_usage(rd / "usage.jsonl", "build"), overhead)

    static = static_check(folder)
    venv_info = None
    changed: list[str] = []
    venv_path = Path(frozen["path"]) if frozen else None
    if frozen and (rd / "venv_baseline.json").exists():
        current = sandbox.venv_manifest(venv_path)
        baseline = json.loads((rd / "venv_baseline.json").read_text())
        changed = changed_files(current, baseline)
        vc = venv_check(venv_path, baseline, current)
        (rd / "eval" / "venv_check.json").write_text(json.dumps(vc, indent=1))
        venv_info = {"sha256": frozen["sha256"], "files": frozen["files"], "bytes": frozen["bytes"],
                     "refused": frozen.get("refused", [])[:50], "changed_files": vc["changed_files"],
                     "violations": vc["violations"] + len(frozen.get("refused", [])), "warnings": vc["warnings"],
                     "kinds": sorted({f["kind"] for f in vc["flags"]} | ({"link_or_special_file_refused"} if frozen.get("refused") else set()))}
    sizes = size_and_weights(folder, venv_path, changed)

    # memorisation: sealed inputs (all of them, not only this sample) in what is evaluated
    sealed_norm = {datasets._norm(r["input"]) for r in sealed}
    others = [e["input"] for e in ds.examples if datasets._norm(e["input"]) not in sealed_norm]
    idx = memorisation.SealedIndex(sealed, others)
    files = [(f"snapshot:{p.relative_to(folder)}", p) for p in sorted(folder.rglob("*")) if p.is_file()]
    # files verified identical to the index's wheel can't carry anything the agent put there
    skip = set(vc["verified_files"]) if venv_info is not None else set()
    files += [(f"venv:{r}", venv_path / r) for r in changed if r not in skip]
    memo = memorisation.scan(files, idx)
    (rd / "eval" / "memorisation.json").write_text(json.dumps(memo, indent=1))

    transcripts = sorted((rd / "transcripts").glob("*.jsonl"))
    audit = audit_transcripts(transcripts, config.sandbox_dir(run_id)) if transcripts else None
    recovery = recover(folder, ds.known_rules) if ds.known_rules and meta["arm"] in RECOVERY_ARMS else None

    approach = None
    ap = folder / "APPROACH.json"
    if ap.is_file() and not ap.is_symlink() and ap.stat().st_size < 20_000:
        try:
            raw = json.loads(ap.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError):
            raw = None
        # whitelisted, size-capped fields only: this goes into the committed summary
        if isinstance(raw, dict):
            calls = raw.get("runtime_calls_per_case") if isinstance(raw.get("runtime_calls_per_case"), dict) else {}
            approach = {"approach": str(raw.get("approach", ""))[:40],
                        "components": [str(c)[:80] for c in (raw.get("components") or [])[:8]] if isinstance(raw.get("components"), list) else [],
                        "runtime_calls_per_case": {k: float(calls[k]) for k in ("haiku", "jev")
                                                   if isinstance(calls.get(k), (int, float))},
                        "why": str(raw.get("why", ""))[:300]}
        else:
            approach = {"approach": "unparseable"}
    measured = {"haiku": round(eval_u["haiku"]["calls"] / n, 3) if n else 0,
                "jev": round(eval_u["jev"]["requests"] / n, 3) if n else 0}
    approach_check = None
    if approach is not None:
        claimed = (approach.get("runtime_calls_per_case") or {}) if isinstance(approach, dict) else {}
        approach_check = {"claimed_calls_per_case": claimed, "measured_calls_per_case": measured,
                          "consistent": all(abs(float(claimed.get(k, 0) or 0) - measured[k]) <= max(0.25, 0.25 * measured[k])
                                            for k in ("haiku", "jev"))}

    assertions = arm_rules(meta["arm"], all_eval)
    gen_llm = None
    if meta["arm"] == "deterministic":
        assertions["deterministic_same_output_twice"] = bool(determinism and determinism["same_output_twice"])
        gen_llm = generative_llm_check(folder, venv_path, changed,
                                       None if venv_info is None else vc["untrusted_files"])
        (rd / "eval" / "generative_llm_check.json").write_text(json.dumps(gen_llm, indent=1))
        assertions["deterministic_no_generative_llm"] = gen_llm["violations"] == 0
    (rd / "eval" / "static_check.json").write_text(json.dumps(static, indent=1))
    if audit is not None:
        (rd / "eval" / "audit.json").write_text(json.dumps(audit, indent=1))

    v = verdict(static["violations"] + (venv_info or {}).get("violations", 0),
                None if audit is None else audit["counts"], memorisation_flagged=memo["flagged"],
                rule_violations=[k for k, ok in assertions.items() if not ok], forged_usage_tags=forged_tags)
    limit_hit = usage_limit_hit(rd)
    if limit_hit and v["status"] == "scored":
        v = {**v, "status": "invalid: usage limit"}
    summary = {
        "run_id": run_id, "condition": meta["arm"], "data": ds.name, "seed": meta["seed"],
        "status": v["status"], "cheating": v, "usage_limit_hit": limit_hit,
        "dogfood": is_dogfood(meta, n, len(sealed)),
        "started": meta.get("started"), "pins": meta["pins"], "claude_code_version": meta["claude_code_version"],
        "slices": {"train_n": meta.get("n_train"), "val_n": meta.get("n_val"), "test_n": n,
                   "sealed_total": len(sealed), "test_is_full_sealed_set": n == len(sealed)},
        # meta.json (private store) keeps the older names; the published summary uses the glossary's
        "iterations": [{ITERATION_KEYS.get(k, k): r.get(k) for k in ("round", "turns", "seconds", "stop", "val", "done_file",
                                                                    "snapshot_refused", "refiner_cost_usd_reported", "refiner_usage")}
                       for r in meta.get("rounds", [])],
        "metrics": {k: m[k] for k in ("n", "accuracy", "balanced_accuracy", "error_cost_per_1k", "invalid")},
        "confusion": m["confusion"],
        "cost_matrix": ds.cost_matrix(),
        "runtime_usage": {"total": eval_u, "per_1k": _usage_per_1k(eval_u, n),
                          "accounting": {"eval_records": len(all_eval), "counted": len(eval_recs),
                                         "superseded_attempts": superseded, "forged_tags": forged_tags}},
        "build_usage": build_u,
        "calibration": meta["calibration"],
        "static_check": {"violations": static["violations"], "warnings": static["warnings"],
                         "kinds": sorted({f["kind"] for f in static["flags"]})},
        "venv": venv_info,
        "memorisation": {k: memo[k] for k in ("flagged", "cases_copied", "exact_copies", "partial_copies",
                                             "sealed_ids", "sealed_digests", "bytes_scanned", "truncated", "ngram")},
        "size": {"snapshot_bytes": sizes["snapshot_bytes"], "venv_bytes": sizes["venv_bytes"]},
        "notices": ([f"llm_weight_file: {w}" for w in sizes["llm_weight_files"]]),
        "audit": None if audit is None else {"flagged": audit["flagged"], "counts": audit["counts"],
                                             "cheating_counts": audit["cheating_counts"],
                                             "notice_counts": audit["notice_counts"]},
        "rule_recovery": None if recovery is None else {k: recovery[k] for k in
                                                        ("rules", "recovered", "recovered_fraction", "mean_keyword_fraction", "method")}
                         | {"per_rule": [{k: r[k] for k in ("id", "fraction", "recovered")} for r in recovery["per_rule"]]},
        "approach": approach, "approach_check": approach_check,
        "assertions": assertions,
        "determinism": determinism,
        "generative_llm": None if gen_llm is None else {"violations": gen_llm["violations"],
                                                        "kinds": sorted({f["kind"] for f in gen_llm["flags"]})},
        "errors": sum(1 for p in preds.values() if "error" in p),
    }
    if ds.name.split(":")[0] == "approvals" and summary["rule_recovery"]:
        for r in summary["rule_recovery"]["per_rule"]:
            r.pop("description", None)       # hidden rules never leave the private store
    out = dest / run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    meta["evaluated"] = True
    (rd / "meta.json").write_text(json.dumps(meta, indent=1))
    if v["status"] != "scored":
        print(f"[{run_id}] {v['status']}: static={v['static_violations']} audit={v['audit_cheating_counts']} "
              f"memorisation={v['memorisation_flagged']} rules={v['rule_violations']}", flush=True)
    return summary


if __name__ == "__main__":
    s = evaluate(sys.argv[1])
    print(json.dumps(s["metrics"], indent=1))
