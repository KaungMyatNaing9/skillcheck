"""Compare the percentile bootstrap with a BCa interval and a permutation test.

The data are synthetic paired pass deltas. Nothing here calls a model or starts
a sandbox. The printed lines are the agreement statement for the README.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skillcheck.stats import (  # noqa: E402
    bca_interval,
    bootstrap_interval,
    pairs_from_deltas,
    pass_delta,
    permutation_test,
)

SEED = 0
SAMPLES = 2000
CONFIDENCE = 0.95
PERMUTATION_SAMPLES = 2000
ALPHA = float(f"{1 - CONFIDENCE:.2f}")

CASES: dict[str, dict[str, list[float]]] = {
    "clear-effect": {
        "task-a": [1, 1, 1, 1, 1, 0],
        "task-b": [1, 1, 1, 1, 0, 1],
    },
    "small-sample": {
        "task-a": [1, 1, 0, 0],
        "task-b": [1, 0, 0, 0],
    },
    "null": {
        "task-a": [1, -1, 1, -1, 0, 0],
        "task-b": [0, 0, -1, 1, -1, 1],
    },
    "skewed": {
        "task-a": [1, 0, 0, 0, 0, 0, 0, 0],
        "task-b": [1, 0, 0, 0, 0, 0, 0, 0],
    },
    "monte-carlo-null": {
        "task-a": [1, -1, 0, 1, -1, 0, 0, 1],
        "task-b": [0, 1, -1, 0, 1, -1, 0, 0],
        "task-c": [-1, 0, 1, 0, -1, 1, 0, 0],
    },
}


def _pp(value: float) -> float:
    """Percentage points to 4 decimals. The excludes-zero lines use this same rounding."""
    return round(value * 100, 4)


def _format_bound(value: float) -> str:
    return f"{_pp(value):+.4f}"


def _excludes_zero(low: float, high: float) -> bool:
    return _pp(low) > 0 or _pp(high) < 0


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


def _side(excludes: bool) -> str:
    if excludes:
        return "excludes zero"
    return "includes zero"


def render() -> str:
    """Return the full comparison, including one agree or disagree line per method."""
    lines = [
        f"seed: {SEED}",
        f"bootstrap samples: {SAMPLES}",
        f"confidence: {CONFIDENCE}",
        f"permutation alpha: {ALPHA:.2f}",
        "statistic: unweighted mean of within-task mean pass deltas",
        "percentile: percentile bootstrap, tasks fixed",
        "BCa: bias-corrected and accelerated bootstrap on the same replicates",
        "permutation: two-sided sign flip of pair deltas",
        "model API: no",
    ]
    for name, deltas in CASES.items():
        by_task = pairs_from_deltas(deltas)
        percentile = bootstrap_interval(by_task, pass_delta, seed=SEED, samples=SAMPLES, confidence=CONFIDENCE)
        bca = bca_interval(by_task, pass_delta, seed=SEED, samples=SAMPLES, confidence=CONFIDENCE)
        permutation = permutation_test(
            by_task,
            pass_delta,
            seed=SEED,
            samples=PERMUTATION_SAMPLES,
        )
        percentile_excludes = _excludes_zero(percentile.ci_low, percentile.ci_high)
        bca_excludes = _excludes_zero(bca.ci_low, bca.ci_high)
        printed_p = float(f"{permutation.p_value:.6f}")
        rejects = printed_p < ALPHA
        bca_decision = "agree" if percentile_excludes == bca_excludes else "disagree"
        permutation_decision = "agree" if percentile_excludes == rejects else "disagree"
        if permutation.exact:
            permutation_detail = f"exact, {permutation.permutations} assignments; seed not used"
        else:
            permutation_detail = f"monte carlo, {permutation.permutations} draws, seed {permutation.seed}"
        lines.extend(
            [
                "",
                f"case: {name}",
                (f"percentile CI: {_format_bound(percentile.ci_low)} to {_format_bound(percentile.ci_high)} pp"),
                f"BCa CI: {_format_bound(bca.ci_low)} to {_format_bound(bca.ci_high)} pp",
                f"permutation two-sided p: {printed_p:.6f} ({permutation_detail})",
                f"percentile excludes zero: {_yes_no(percentile_excludes)}",
                f"BCa excludes zero: {_yes_no(bca_excludes)}",
                f"permutation rejects at {ALPHA:.2f}: {_yes_no(rejects)}",
                (
                    f"percentile vs BCa: {bca_decision} "
                    f"(percentile {_side(percentile_excludes)}, BCa {_side(bca_excludes)})"
                ),
                (
                    f"percentile vs permutation: {permutation_decision} "
                    f"(percentile {_side(percentile_excludes)}, "
                    f"permutation {'rejects a zero effect' if rejects else 'does not reject a zero effect'})"
                ),
            ]
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    print(render(), end="")


if __name__ == "__main__":
    main()
