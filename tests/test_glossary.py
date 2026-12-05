"""Docs and CLI help use docs/GLOSSARY.md's terms: a retired term (its "Retired terms" table) fails.

Checked: every Markdown file in the repo except
- docs/GLOSSARY.md (it names the retired terms),
- conditions/ (text the agent sees: changing it would change the experiment),
- any results/ folder (generated),
plus `run.py --help` and `batch.py --help`.
A line ending in `<!-- glossary-ok -->` is exempt, for the rare legitimate use.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
GLOSSARY = Path("docs") / "GLOSSARY.md"
EXEMPT_FILES = {str(GLOSSARY)}
EXEMPT_DIRS = {"conditions", "results", ".venv", ".git", ".pytest_cache", "node_modules"}


def retired_terms() -> list[str]:
    text = (REPO / GLOSSARY).read_text()
    section = text.split("## Retired terms", 1)[1]
    terms = []
    for line in section.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 2 and cells[0] and cells[0] not in ("Retired",) and not set(cells[0]) <= set("-"):
            terms.append(cells[0])
    assert terms, f"no retired terms parsed from {GLOSSARY}"
    return terms


def pattern(terms: list[str]) -> re.Pattern:
    # whole words, any case, simple plurals and -ed/-ing forms (arm, arms; round, rounds; re-score, re-scored)
    alts = "|".join(re.escape(t).replace(r"\-", "-?") + r"(?:s|d|ed|ing)?" for t in terms)
    return re.compile(rf"(?<![\w/.`-])(?:{alts})(?![\w-])", re.IGNORECASE)


def docs() -> list[Path]:
    out = []
    for p in REPO.rglob("*.md"):
        rel = p.relative_to(REPO)
        if rel.parts[0] in EXEMPT_DIRS or "results" in rel.parts or str(rel) in EXEMPT_FILES:
            continue
        out.append(p)
    return sorted(out)


def offences(text: str, rx: re.Pattern) -> list[str]:
    return [f"{i}: {line.strip()[:120]}" for i, line in enumerate(text.splitlines(), 1)
            if rx.search(line) and not line.rstrip().endswith("<!-- glossary-ok -->")]


def test_pattern_catches_forms_and_spares_other_words():
    rx = pattern(["arm", "round", "re-score", "calibration"])
    for bad in ("each arm", "Arms", "3 rounds", "re-scored", "rescore", "calibration"):
        assert rx.search(bad), bad
    for ok in ("alarm", "harmful", "around", "background", "`arm`", "--arm"):
        assert not rx.search(ok), ok


@pytest.mark.parametrize("path", docs(), ids=lambda p: str(p.relative_to(REPO)))
def test_docs_use_glossary_terms(path):
    bad = offences(path.read_text(), pattern(retired_terms()))
    assert not bad, f"{path.relative_to(REPO)} uses retired terms (see {GLOSSARY}):\n" + "\n".join(bad)


@pytest.mark.parametrize("script", ["run.py", "batch.py"])
def test_cli_help_uses_glossary_terms(script):
    out = subprocess.run([sys.executable, str(REPO / script), "--help"], capture_output=True, text=True,
                         cwd=REPO, timeout=60, check=False).stdout
    bad = offences(out, pattern(retired_terms()))
    assert not bad, f"{script} --help uses retired terms:\n" + "\n".join(bad)
