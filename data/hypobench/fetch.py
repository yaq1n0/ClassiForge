"""Download the HypoBench synthetic files this adapter uses into the private store.

Source: Hugging Face dataset ChicagoHAI/HypoGeniC-datasets (MIT), which hosts the data for
HypoBench (Liu et al. 2025, arXiv 2504.11524). Pinned to one commit so the data never shifts
under a sealed set. Only the 4 variants in VARIANTS are fetched (metadata + train/val/test).

Usage: python data/hypobench/fetch.py [--store DIR]     (default store: ~/.classiforge)
Data goes to <store>/raw/hypobench/ and is never committed to the repo.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

REPO_ID = "ChicagoHAI/HypoGeniC-datasets"
REVISION = "613860dcbcda9e522a6163ee9edf78c261ebe4bb"   # main as of 2025-04-23
BASE_URL = f"https://huggingface.co/datasets/{REPO_ID}/resolve/{REVISION}"

# variant -> (domain, HF directory under synthetic/). Controlled-grid directory names are
# <num ground-truth hypotheses>_<label flipping ratio>_<weight dropout ratio>.
VARIANTS: dict[str, tuple[str, str]] = {
    "election_easy": ("election", "election_controlled/5_0_0.1"),
    "election_hard": ("election", "election_controlled/20_0.1_0.1"),
    "preference_easy": ("preference", "preference_controlled/5_0_0.1"),
    "preference_hard": ("preference", "preference_controlled/20_0.1_0.1"),
}
SPLITS = ("train", "val", "test")


def variant_files(variant: str) -> list[str]:
    """Paths (relative to the HF repo root and to the raw dir) needed for one variant."""
    domain, sub = VARIANTS[variant]
    files = [f"synthetic/{sub}/metadata.json"]
    files += [f"synthetic/{sub}/synthetic_{domain}_{s}.json" for s in SPLITS]
    return files


def raw_dir(store: Path) -> Path:
    return Path(store).expanduser() / "raw" / "hypobench"


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "classiforge-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=".part-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, dest)                  # atomic: no half-written files on failure
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def fetch(store: Path, variants: list[str] | None = None) -> Path:
    """Download missing files for the given variants (default: all 4). Returns the raw dir."""
    out = raw_dir(store)
    for v in variants or list(VARIANTS):
        for rel in variant_files(v):
            dest = out / rel
            if dest.exists() and dest.stat().st_size > 0:
                continue
            print(f"[hypobench] downloading {rel}", file=sys.stderr)
            _download(f"{BASE_URL}/{rel}", dest)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--store", default=os.path.expanduser("~/.classiforge"),
                    help="private store root (default: ~/.classiforge)")
    args = ap.parse_args()
    print(fetch(Path(args.store)))


if __name__ == "__main__":
    main()
