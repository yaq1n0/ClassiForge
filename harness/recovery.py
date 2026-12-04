"""Hidden-rule recovery by keyword/feature matching. Deterministic; no LLM judge.

For each known rule, its feature keywords are normalised (lowercase, ``_`` and ``-`` -> space) and
searched with word boundaries in the classifier's code and text files (which include any
decision-API questions). Each rule scores the fraction of its distinct keywords found and counts as
recovered when at least half are found (adapters often list one feature under two names, a code
name and a display name). This is a coarse signal that leans generous: code that names every
feature generically "recovers" everything. Read it alongside the code.
"""
from __future__ import annotations

import re
from pathlib import Path

from harness.interface import KnownRule

TEXT_SUFFIXES = {".py", ".json", ".md", ".txt", ".yaml", ".yml", ".toml", ".csv"}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[_\-]+", " ", s.lower())).strip()


def corpus(folder: Path) -> str:
    parts = []
    for p in sorted(Path(folder).rglob("*")):
        if p.is_file() and p.suffix in TEXT_SUFFIXES and p.name != "meter_client.py" and "__pycache__" not in p.parts:
            parts.append(p.read_text(errors="replace")[:2_000_000])
    return _norm("\n".join(parts))


def recover(folder: Path, rules: list[KnownRule]) -> dict:
    text = corpus(folder)
    per_rule = []
    for rule in rules:
        kws = sorted({_norm(f) for f in rule.features if f.strip()})
        hits = [k for k in kws if re.search(r"(?<![a-z0-9])" + re.escape(k) + r"(?![a-z0-9])", text)]
        frac = len(hits) / len(kws) if kws else 0.0
        per_rule.append({"id": rule.id, "keywords": len(kws), "matched": len(hits), "fraction": round(frac, 3),
                         "recovered": frac >= 0.5})
    n = len(per_rule)
    return {"rules": n, "recovered": sum(r["recovered"] for r in per_rule),
            "recovered_fraction": round(sum(r["recovered"] for r in per_rule) / n, 3) if n else None,
            "mean_keyword_fraction": round(sum(r["fraction"] for r in per_rule) / n, 3) if n else None,
            "per_rule": per_rule, "method": "keyword match, >= half of a rule's distinct keywords"}
