"""The README quotes the statistics scripts instead of paraphrasing their numbers."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _stdout(script: str) -> str:
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert completed.stderr == ""
    return completed.stdout


def test_readme_quotes_crosscheck_and_verdict_scripts() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    cross = _stdout("crosscheck_intervals.py")
    simulated = _stdout("simulate_verdicts.py")
    assert "python scripts/crosscheck_intervals.py" in readme
    assert "python scripts/simulate_verdicts.py" in readme
    assert cross in readme
    assert simulated in readme
    assert "percentile vs BCa: disagree" in cross
    assert "percentile vs permutation: disagree" in cross
    assert "percentile vs BCa: agree" in cross
