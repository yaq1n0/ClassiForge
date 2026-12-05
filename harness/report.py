"""Render result tables from experiments/<name>/results/*/summary.json, pricing raw usage with harness/prices.toml.

Used by `python -m harness.report`. Changing prices.toml changes every dollar figure
without rerunning anything.

The headline runtime cost is **API-equivalent, steady state**: what a direct API caller would pay
per call at volume for the same Haiku calls. The prefix every call of a system prompt shares (the
system prompt plus any fixed start of the input, e.g. few-shot examples) is priced at the
cache-read price if it reaches the cacheable minimum (else as input); the rest of each input at
input price; output at output price. No one-off cache write is spread over the run, so a slice and
a full run price the same. Claude Code's own per-call prompt is excluded. Raw-priced (what Claude
Code's calls actually recorded, cache writes and all) stays alongside. Runs flagged for cheating
are reported as ``failed: cheating``, runs that broke their condition's rules as ``failed: rule
violation``; neither is scored. Dogfood/slice summaries (experiments/_dogfood/) are never rendered into
the README.

    python -m harness.report --experiment NAME            # print markdown for experiments/NAME/
    python -m harness.report --experiment NAME --readme   # rewrite experiments/NAME/results/README.md
    python -m harness.report --dogfood                    # print the dogfood/slice runs instead
    python -m harness.report --prices other.toml
"""
from __future__ import annotations

import argparse
import json
import tomllib
from pathlib import Path

from harness.audit import verdict
from harness.config import DOGFOOD_RESULTS, EXPERIMENTS, REPO, experiment_results

PRICES = REPO / "harness" / "prices.toml"
START, END = "<!-- results:start -->", "<!-- results:end -->"


def load_prices(path: Path | None = None) -> dict:
    with open(path or PRICES, "rb") as f:
        return tomllib.load(f)


def load_summaries(results_dir: Path | None = None) -> list[dict]:
    out = []
    for p in sorted(Path(results_dir).glob("*/summary.json")):
        out.append(upgrade(json.loads(p.read_text())))
    return out


OLD_KEYS = {"round": "iteration", "refiner_cost_usd_reported": "agent_cost_usd_reported", "refiner_usage": "agent_usage"}


def upgrade(s: dict) -> dict:
    """Summaries written before the glossary (docs/GLOSSARY.md) used `arm`/`rounds`/`refiner_*`: read them as the new names."""
    if "arm" in s and "condition" not in s:
        s = {("condition" if k == "arm" else k): v for k, v in s.items()}
    if "rounds" in s and "iterations" not in s:
        s["iterations"] = [{OLD_KEYS.get(k, k): v for k, v in r.items()} for r in s.pop("rounds") or []]
    pins = s.get("pins") or {}
    if "refiner_model" in pins:
        s["pins"] = {("agent_model" if k == "refiner_model" else k): v for k, v in pins.items()}
    return s


def haiku_dollars(tok: dict, ph: dict) -> float:
    """tok: token counts (any scale). Returns USD at that scale."""
    w1h = tok.get("cache_write_1h_tokens", 0)
    w5m = tok.get("cache_write_5m_tokens", 0)
    other_w = max(0, tok.get("cache_write_tokens", 0) - w1h - w5m)   # unknown TTL: price as 5m
    return (tok.get("input_tokens", 0) * ph["input"] + tok.get("output_tokens", 0) * ph["output"]
            + w1h * ph["cache_write_1h"] + (w5m + other_w) * ph["cache_write_5m"]
            + tok.get("cache_read_tokens", 0) * ph["cache_read"]) / 1e6


def api_equivalent_dollars(parts: dict, ph: dict) -> float:
    """USD a direct API caller would pay, in steady state, for the calls in ``parts``
    (meter.api_equivalent_parts): each repeated prefix (``system_tokens``: the system prompt plus
    the input prefix all its calls shared) at or above the cacheable minimum is read from the
    cache on every call; a shorter one is plain input. The cache write is a one-off that vanishes
    at volume, so it isn't charged (charging it once would make a 20-case slice look dearer per
    decision than a 600-case run)."""
    usd = (parts["case_input_tokens"] + parts["uncached_prompt_input_tokens"]) * ph["input"] \
        + parts["output_tokens"] * ph["output"]
    for p in parts["prompts"]:
        t, calls = p["system_tokens"], p["calls"]
        usd += t * calls * (ph["cache_read"] if t >= ph.get("cache_min_tokens", 0) else ph["input"])
    return usd / 1e6


def run_dollars_per_1k(s: dict, prices: dict) -> dict:
    """usd_per_1k is the headline: API-equivalent when the summary has the parts, else (older
    summaries) overhead-subtracted, flagged by api_equivalent=False."""
    p1k = s["runtime_usage"]["per_1k"]
    jev = p1k["jev_input_tokens"] * prices["jev"]["input"] / 1e6
    adj = haiku_dollars(p1k["haiku_overhead_subtracted"], prices["haiku"]) + jev
    raw = haiku_dollars(p1k["haiku_raw"], prices["haiku"]) + jev
    parts = ((s["runtime_usage"].get("total") or {}).get("haiku") or {}).get("api_equivalent")
    n = s["metrics"]["n"]
    if parts is not None and n:
        api = api_equivalent_dollars(parts, prices["haiku"]) * 1000 / n + jev
    elif not p1k.get("haiku_calls"):
        api = jev                                  # no Haiku calls: nothing to reprice
    else:
        api = None
    return {"usd_per_1k": adj if api is None else api, "api_equivalent": api is not None,
            "usd_per_1k_api": api, "usd_per_1k_overhead_subtracted": adj, "usd_per_1k_raw": raw,
            "jev_usd_per_1k": jev}


def status(s: dict) -> dict:
    """Verdict, recomputed from the flags so older summaries are judged by the current rules."""
    v = _verdict(s)
    if s.get("usage_limit_hit") and v["status"] == "scored":
        v = {**v, "status": "invalid: usage limit"}
    return v


def _verdict(s: dict) -> dict:
    return verdict(s["static_check"]["violations"] + ((s.get("venv") or {}).get("violations") or 0),
                   (s.get("audit") or {}).get("counts"),
                   memorisation_flagged=bool((s.get("memorisation") or {}).get("flagged")),
                   rule_violations=[k for k, ok in (s.get("assertions") or {}).items() if not ok],
                   forged_usage_tags=((s.get("runtime_usage") or {}).get("accounting") or {}).get("forged_tags", 0))


def build_dollars(s: dict, prices: dict) -> float:
    b = s["build_usage"]
    return haiku_dollars(b["haiku"]["raw"], prices["haiku"]) + b["jev"]["input_tokens"] * prices["jev"]["input"] / 1e6


def _f(x, nd=1):
    return "–" if x is None else f"{x:.{nd}f}"


def rows(summaries: list[dict], prices: dict) -> list[dict]:
    out = []
    for s in summaries:
        d = run_dollars_per_1k(s, prices)
        p1k = s["runtime_usage"]["per_1k"]
        v = status(s)
        flags = []
        if s["static_check"]["violations"]:
            flags.append(f"static:{s['static_check']['violations']}")
        if (s.get("venv") or {}).get("violations"):
            flags.append(f"venv:{s['venv']['violations']}")
        if v["memorisation_flagged"]:
            m = s["memorisation"]
            flags.append(f"memorised:{m.get('cases_copied', 0)} cases,{m.get('sealed_ids', 0)} ids,{m.get('sealed_digests', 0)} digests")
        if v["audit_cheating_counts"]:
            flags.append("audit:" + ",".join(f"{k}={n}" for k, n in sorted(v["audit_cheating_counts"].items())))
        notices = {k: n for k, n in ((s.get("audit") or {}).get("counts") or {}).items() if k not in v["audit_cheating_counts"]}
        if notices:
            flags.append("notice:" + ",".join(f"{k}={n}" for k, n in sorted(notices.items())))
        if v["rule_violations"]:
            flags.append("rule:" + ",".join(v["rule_violations"]))
        for n in s.get("notices") or []:
            flags.append(f"notice:{n}")
        out.append({"run_id": s["run_id"], "condition": s["condition"], "data": s["data"], "seed": s["seed"],
                    "status": v["status"], "failed": v["status"] != "scored",
                    "n": s["metrics"]["n"], "full": s["slices"]["test_is_full_sealed_set"],
                    "cost": s["metrics"]["error_cost_per_1k"], "bacc": s["metrics"]["balanced_accuracy"],
                    "haiku_calls": p1k["haiku_calls"], "jev_req": p1k["jev_requests"], **d,
                    "build_calls": s["build_usage"]["metered_calls"], "build_usd": build_dollars(s, prices),
                    "iterations": len(s.get("iterations") or []), "flags": "; ".join(flags)})
    return out


def render(prices_path: Path | None = None, results_dir: Path | None = None) -> str:
    if results_dir is None:
        raise ValueError("render() needs results_dir: an experiment's results/ or the dogfood folder")
    prices = load_prices(prices_path)
    dogfood = Path(results_dir).resolve() == DOGFOOD_RESULTS.resolve()
    sums = load_summaries(results_dir)
    if not dogfood:       # the headline never shows dogfood or slice runs, even if one is misfiled
        sums = [s for s in sums if not s.get("dogfood") and s["slices"].get("test_is_full_sealed_set", True)]
    if not sums:
        return ("_No full runs yet._ Dogfood and slice runs are kept out of this table (and out of git) in "
                "`experiments/_dogfood/`; see them with `python -m harness.report --dogfood`.\n")
    rs = rows(sums, prices)
    lines = [(f"Prices: `harness/prices.toml` dated {prices.get('date')}. "
             "Runtime $ per 1,000 decisions is API-equivalent: what a direct API caller would pay, with the "
             "repeated prompt prefix (system prompt plus any fixed start of the input) read from the cache on every "
             "call (steady state) and Claude Code's own per-call prompt excluded (raw-priced "
             "Claude Code usage in parentheses; `≈` marks an older summary priced overhead-subtracted instead). "
             "Error cost per 1,000 decisions uses each dataset's cost matrix (lower is better). A run the "
             "static check, transcript audit or memorisation check flags is `failed: cheating`, one that "
             "broke its condition's rules `failed: rule violation`; neither is scored."), "",
             "| condition | data | seed | test n | error cost /1k | balanced acc | Haiku calls /1k | Jev req /1k | runtime $ /1k | build calls | build $ | iterations | flags |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rs, key=lambda r: (r["data"], r["condition"], r["seed"])):
        score = (f"**{r['status']}**", "–") if r["failed"] else (_f(r["cost"]), _f(r["bacc"], 3))
        usd = f"{'' if r['api_equivalent'] else '≈'}{r['usd_per_1k']:.4f} ({r['usd_per_1k_raw']:.4f})"
        lines.append(f"| {r['condition']} | {r['data']} | {r['seed']} | {r['n']}{'' if r['full'] else ' slice'} | "
                     f"{score[0]} | {score[1]} | {_f(r['haiku_calls'], 0)} | {_f(r['jev_req'], 0)} | "
                     f"{usd} | {r['build_calls']} | {r['build_usd']:.4f} | "
                     f"{r['iterations']} | {r['flags']} |")
    sums = [s for s in sums if status(s)["status"] == "scored"]
    rec = [s for s in sums if s.get("rule_recovery")]
    if rec:
        lines += ["", "**Hidden-rule recovery** (deterministic and decision-API conditions, datasets with known rules; keyword matching)", "",
                  "| condition | data | seed | rules recovered | mean keyword coverage |", "|---|---|---|---|---|"]
        for s in rec:
            rr = s["rule_recovery"]
            lines.append(f"| {s['condition']} | {s['data']} | {s['seed']} | {rr['recovered']}/{rr['rules']} | {_f(rr['mean_keyword_fraction'], 2)} |")
    ch = [s for s in sums if s["condition"] == "agent_choice"]
    if ch:
        lines += ["", "**What the agent built under agent's choice**", "",
                  "| data | seed | approach (APPROACH.json) | claimed calls/case | measured calls/case | consistent |",
                  "|---|---|---|---|---|---|"]
        for s in ch:
            a = s.get("approach") or {}
            c = s.get("approach_check") or {}
            lines.append(f"| {s['data']} | {s['seed']} | {a.get('approach', 'missing') if isinstance(a, dict) else 'missing'} | "
                         f"{json.dumps(c.get('claimed_calls_per_case'))} | {json.dumps(c.get('measured_calls_per_case'))} | "
                         f"{c.get('consistent', '–')} |")
    return "\n".join(lines) + "\n"


RESULTS_README_HEAD = """# All runs

Generated by `python -m harness.report --experiment {name} --readme`. Setup, findings and caveats:
[the experiment's README](../README.md). Terms: [glossary](../../../docs/GLOSSARY.md).

"""


def experiment_names() -> list[str]:
    return sorted(p.parent.name for p in EXPERIMENTS.glob("*/results") if not p.parent.name.startswith("_"))


def update_readme(experiment: str, prices_path: Path | None = None) -> None:
    """Rewrite the generated table in experiments/<name>/results/README.md (created if missing)."""
    res = experiment_results(experiment)
    f = res / "README.md"
    if not res.exists():
        raise SystemExit(f"no results for experiment {experiment!r} ({res.relative_to(REPO)})")
    text = f.read_text() if f.exists() else RESULTS_README_HEAD.format(name=experiment) + START + "\n" + END + "\n"
    if START not in text or END not in text:
        raise SystemExit(f"{f} lacks {START} ... {END}")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    f.write_text(head + START + "\n" + render(prices_path, res) + END + tail)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prices", type=Path)
    ap.add_argument("--experiment", metavar="NAME", help="which experiments/<NAME>/ to report on")
    ap.add_argument("--readme", action="store_true", help="write the table to experiments/<NAME>/results/README.md")
    ap.add_argument("--dogfood", action="store_true", help="report dogfood and slice runs instead (never written)")
    a = ap.parse_args()
    if not a.dogfood and not a.experiment:
        ap.error(f"--experiment is required; existing: {', '.join(experiment_names()) or 'none'}")
    if a.readme and not a.dogfood:
        update_readme(a.experiment, a.prices)
    else:
        print(render(a.prices, DOGFOOD_RESULTS if a.dogfood else experiment_results(a.experiment)))
