"""approvals:hard: determinism, split stability, no rules in the repo, noise rate and class balance.

Offline and quick: every test generates into a temporary store, never the private one.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
from collections import Counter
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


hg = _load("test_hard_generator", REPO / "data" / "approvals" / "hard_generator.py")
SEEDS = [11, 12, 13]


@pytest.fixture(scope="module")
def stores(tmp_path_factory):
    out = {}
    for s in SEEDS:
        d = tmp_path_factory.mktemp(f"hard{s}")
        hg.ensure(d, seed=s)
        out[s] = d
    return out


def _files(store: Path) -> dict[str, str]:
    d = hg.store_dir(store)
    return {n: (d / n).read_text() for n in ("rules.py", "cases.jsonl", "meta.json")}


def test_same_seed_same_data(stores, tmp_path):
    again = tmp_path / "again"
    hg.ensure(again, seed=SEEDS[0])
    assert _files(again) == _files(stores[SEEDS[0]])
    # and a second ensure() on an existing store reuses it rather than redrawing
    hg.ensure(again)
    assert _files(again) == _files(stores[SEEDS[0]])


def test_different_seeds_differ(stores):
    a, b = (_files(stores[s]) for s in SEEDS[:2])
    assert a["rules.py"] != b["rules.py"] and a["cases.jsonl"] != b["cases.jsonl"]


def test_noise_rate_exact_and_recorded(stores):
    for s, d in stores.items():
        cases = hg.load_cases(d)
        assert len(cases) == hg.N_CASES
        noisy = [c for c in cases if c["noisy"]]
        assert len(noisy) == round(hg.NOISE_RATE * hg.N_CASES), s
        assert all(c["label"] != c["clean_label"] for c in noisy)
        assert all(c["label"] == c["clean_label"] for c in cases if not c["noisy"])
        decide = hg.load_rules_module(hg.store_dir(d) / "rules.py").decide
        assert all(decide(c["features"]) == c["clean_label"] for c in cases)   # labels come from rules.py


def test_class_balance_and_omissions(stores):
    for s, d in stores.items():
        cases = hg.load_cases(d)
        n = len(cases)
        clean = Counter(c["clean_label"] for c in cases)
        noisy = Counter(c["label"] for c in cases)
        for lab in hg.LABELS:
            assert hg.MIN_LABEL_SHARE <= clean[lab] / n <= hg.MAX_LABEL_SHARE, (s, lab, clean)
            assert hg.MIN_LABEL_SHARE - 0.03 <= noisy[lab] / n <= hg.MAX_LABEL_SHARE + 0.03, (s, lab, noisy)
        omitted = sum(len(c["omitted"]) for c in cases) / (n * len(hg.OMISSIBLE))
        assert abs(omitted - hg.OMIT_P) < 0.02, (s, omitted)


def test_rules_mix_semantic_numeric_and_exceptions(stores):
    for s, d in stores.items():
        rules = hg.load_rules_module(hg.store_dir(d) / "rules.py").RULES
        feats = [set(r["features"]) for r in rules]
        assert sum(bool(f & hg.SEMANTIC) for f in feats) >= 2, s
        assert sum(bool(f & hg.NUMERIC_THRESH) for f in feats) >= 2, s
        assert sum(1 for r in rules if r["parent"]) == 2, s


def test_inputs_are_varied_text(stores):
    cases = hg.load_cases(stores[SEEDS[0]])
    inputs = [c["input"] for c in cases]
    assert len(set(inputs)) == len(inputs)
    assert not any("data_sensitivity" in t or "action_type" in t for t in inputs)   # no raw feature dumps
    openings = Counter(t.split("\n")[0][:25] for t in inputs)
    assert len(openings) > 100


def test_split_is_stable_and_base_variant_unchanged(tmp_path, monkeypatch):
    monkeypatch.setenv("CLASSIFORGE_STORE", str(tmp_path / "store"))
    from harness import datasets
    hg.ensure(tmp_path / "store", seed=SEEDS[0])
    ds = datasets.load_dataset("approvals:hard")
    assert ds.name == "approvals:hard" and ds.labels == hg.LABELS and len(ds.known_rules) >= 7
    first = datasets.split(ds)
    second = datasets.split(datasets.load_dataset("approvals:hard"))
    assert first["meta"]["sealed_sha"] == second["meta"]["sealed_sha"]
    assert [r["id"] for r in first["train"]] == [r["id"] for r in second["train"]]
    assert first["meta"]["n_sealed"] == 600
    assert datasets.sealed_path(ds.name).parent.name == "approvals__hard"
    # the hard store sits inside approvals/, which agent sessions are denied as a whole
    assert hg.store_dir(Path("/s")) == Path("/s/approvals/hard")
    # the default spec is still the base set under its old name, so its sealed set is untouched
    ap = _load("test_ap_adapter", REPO / "data" / "approvals" / "adapter.py")
    assert ap.INFO.default_variant == "base" and "hard" in ap.INFO.variants
    assert "labeled examples" in ap.HARD_TASK and "labeled examples" not in ap.HARD_BASELINE_TASK


def test_no_rule_text_in_committed_files(stores):
    files = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True).stdout.split("\n")
    texts = {f: (REPO / f).read_text(errors="replace") for f in files if f and (REPO / f).is_file()}
    for s, d in stores.items():
        mod = hg.load_rules_module(hg.store_dir(d) / "rules.py")
        src = (hg.store_dir(d) / "rules.py").read_text()
        needles = [l.strip() for l in src.splitlines() if l.strip().startswith("if case")]
        needles += [r["description"] for r in mod.RULES]
        sample = [json.loads(l)["input"][:200] for l in (hg.store_dir(d) / "cases.jsonl").read_text().splitlines()[:50]]
        for f, text in texts.items():
            for nd in needles + sample:
                assert nd not in text, f"{f} contains generated approvals:hard content"
