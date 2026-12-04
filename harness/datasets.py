"""Load dataset adapters and make stable train / val / sealed splits.

Splits depend only on the dataset's own split seed, so the sealed set is identical across runs.
This module writes the sealed set to the private store but never reads it back; only
evaluate.py reads sealed data.
"""
from __future__ import annotations

import fcntl
import hashlib
from contextlib import contextmanager
import importlib.util
import json
import random
import re
from pathlib import Path

from harness import config
from harness.interface import AdapterInfo, Dataset


def parse_spec(spec: str) -> tuple[str, str | None]:
    name, _, variant = spec.partition(":")
    return name, (variant or None)


def _adapter(name: str):
    path = config.REPO / "data" / name / "adapter.py"
    if not path.exists():
        raise SystemExit(f"no adapter at {path}")
    mod_spec = importlib.util.spec_from_file_location(f"classiforge_adapter_{name}", path)
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    return mod


@contextmanager
def _store_lock():
    """Store-wide lock, so concurrent first uses (approvals rule generation, downloads, sealing)
    don't race."""
    with open(config.store() / ".datasets.lock", "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def load_dataset(spec: str) -> Dataset:
    with _store_lock():
        return _load_dataset(spec)


def split(ds: Dataset) -> dict:
    """Make (or confirm) the dataset's fixed splits. Returns train/val rows and split metadata."""
    with _store_lock():
        return _split(ds)


def _load_dataset(spec: str) -> Dataset:
    name, variant = parse_spec(spec)
    mod = _adapter(name)
    info: AdapterInfo = getattr(mod, "INFO", AdapterInfo())
    if variant is None:
        variant = info.default_variant
    if info.variants and variant not in info.variants:
        raise SystemExit(f"unknown variant {variant!r} for {name}; choose from {info.variants}")
    ds = mod.load(variant, config.store())
    bad = [e for e in ds.examples if e["label"] not in ds.labels]
    if bad:
        raise SystemExit(f"{ds.name}: {len(bad)} examples have labels outside {ds.labels}")
    return ds


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "__", name)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _hash_rows(rows: list[dict]) -> str:
    """Hash of ids, inputs and labels: any change to the sealed set is caught, not only to ids."""
    blob = "\n".join(sorted(json.dumps([r["id"], r["input"], r["label"]]) for r in rows))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def opaque_id(ds_name: str, raw_id) -> str:
    """IDs shown to the agent and to classifiers carry no provenance (source split, dataset name)."""
    return "c" + hashlib.sha256(f"{ds_name}\x00{raw_id}".encode()).hexdigest()[:12]


def sealed_path(ds_name: str) -> Path:
    return config.store() / "sealed" / safe_name(ds_name) / "sealed.jsonl"


def _split(ds: Dataset) -> dict:
    seen, rows = set(), []
    for e in ds.examples:                       # dedupe identical inputs within the dataset
        k = _norm(e["input"])
        if k not in seen:
            seen.add(k)
            rows.append({"id": opaque_id(ds.name, e["id"]), "input": e["input"], "label": e["label"]})
    rng = random.Random(ds.split_seed)
    rng.shuffle(rows)
    n_sealed = min(ds.sealed_size, int(len(rows) * 0.6))
    sealed, rest = rows[:n_sealed], rows[n_sealed:]
    sealed_keys = {_norm(r["input"]) for r in sealed}
    rest = [r for r in rest if _norm(r["input"]) not in sealed_keys]   # dedupe train/val vs sealed
    n_val = int(len(rest) * ds.val_fraction)
    val, train = rest[:n_val], rest[n_val:]

    meta = {"dataset": ds.name, "split_seed": ds.split_seed, "n_total": len(rows),
            "n_train": len(train), "n_val": len(val), "n_sealed": len(sealed),
            "sealed_sha": _hash_rows(sealed), "labels": ds.labels}
    sdir = config.store() / "splits" / safe_name(ds.name)
    sdir.mkdir(parents=True, exist_ok=True)
    meta_f = sdir / "meta.json"
    sp = sealed_path(ds.name)
    if meta_f.exists() != sp.exists():
        raise SystemExit(f"{ds.name}: only one of {meta_f} and {sp} exists; refusing to silently reseal. "
                         "Delete both to reseal.")
    if meta_f.exists():
        old = json.loads(meta_f.read_text())
        if old.get("sealed_sha") != meta["sealed_sha"]:
            raise SystemExit(f"{ds.name}: sealed set changed since it was first made "
                             f"({old.get('sealed_sha')} -> {meta['sealed_sha']}). "
                             "Refusing to continue; delete the store's sealed/ and splits/ entries to reseal.")
    else:
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text("".join(json.dumps(r) + "\n" for r in sealed))
        meta_f.write_text(json.dumps(meta, indent=1))
    for nm, part in (("train", train), ("val", val)):
        (sdir / f"{nm}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in part))
    return {"train": train, "val": val, "meta": meta}


def sample(rows: list[dict], n: int, seed: int, balanced: bool = False) -> list[dict]:
    """Seeded sample of n rows (n <= 0 means all). balanced=True round-robins across labels."""
    if n <= 0 or n >= len(rows):
        return list(rows)
    rng = random.Random(seed)
    if not balanced:
        return rng.sample(rows, n)
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["label"], []).append(r)
    for v in by.values():
        rng.shuffle(v)
    out: list[dict] = []
    labels = sorted(by)
    i = 0
    while len(out) < n:                       # round-robin across labels
        lab = labels[i % len(labels)]
        if by[lab]:
            out.append(by[lab].pop())
        i += 1
        if not any(by.values()):
            break
    rng.shuffle(out)
    return out
