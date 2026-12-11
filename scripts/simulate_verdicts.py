"""Print how often each verdict appears for a null skill and a real-effect skill.

Passes are seeded Bernoulli draws, the same `bernoulli_pass` rule as the noisy
adapter (`random.Random.random() < probability`). The null skill uses one
probability for both conditions. The real-effect skill uses a higher treatment
probability. Verdicts are `pass_rate_verdict` on those synthetic trials.

This does not start a sandbox and does not call a model.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skillcheck.adapters.fake import bernoulli_pass  # noqa: E402
from skillcheck.models import RunRecord  # noqa: E402
from skillcheck.stats import HELPS, HURTS, INCONCLUSIVE, NO_EFFECT, pass_rate_verdict  # noqa: E402

STUDIES = 200
TASKS = ("task-a", "task-b", "task-c")
TRIALS = 8
SEED = 0
BOOTSTRAP = 200
CONFIDENCE = 0.95
MARGIN = 0.05
NULL = (0.50, 0.50)
REAL = (0.30, 0.80)
LABELS = (HELPS, HURTS, NO_EFFECT, INCONCLUSIVE)


def _runs(deltas: dict[str, list[int]]) -> list[RunRecord]:
    runs: list[RunRecord] = []
    for task_id, task_deltas in deltas.items():
        for index, delta in enumerate(task_deltas, start=1):
            if delta == 1:
                baseline_pass, treatment_pass = False, True
            elif delta == -1:
                baseline_pass, treatment_pass = True, False
            else:
                baseline_pass, treatment_pass = False, False
            for condition, passed in (("baseline", baseline_pass), ("treatment", treatment_pass)):
                runs.append(
                    RunRecord(
                        task_id=task_id,
                        condition=condition,
                        trial=index,
                        passed=passed,
                        wall_time_seconds=0.0,
                        agent_time_seconds=0.0,
                        verify_time_seconds=0.0,
                        tokens_in=None,
                        tokens_out=None,
                        cost_usd=None,
                        turns=None,
                        tool_calls=None,
                        diff_files=0,
                        diff_lines_added=0,
                        diff_lines_removed=0,
                        agent_error=None,
                        verify_exit_code=0 if passed else 1,
                        verify_output_tail="",
                    )
                )
    return runs


def _study(rng: random.Random, baseline_p: float, treatment_p: float) -> str:
    deltas: dict[str, list[int]] = {}
    for task_id in TASKS:
        task_deltas: list[int] = []
        for _ in range(TRIALS):
            baseline_pass = bernoulli_pass(rng, baseline_p)
            treatment_pass = bernoulli_pass(rng, treatment_p)
            task_deltas.append(int(treatment_pass) - int(baseline_pass))
        deltas[task_id] = task_deltas
    verdict = pass_rate_verdict(
        _runs(deltas),
        seed=SEED,
        confidence=CONFIDENCE,
        bootstrap_samples=BOOTSTRAP,
        margin=MARGIN,
    )
    return verdict.label


def _counts(baseline_p: float, treatment_p: float) -> dict[str, int]:
    rng = random.Random(SEED)
    counts = {label: 0 for label in LABELS}
    for _ in range(STUDIES):
        counts[_study(rng, baseline_p, treatment_p)] += 1
    return counts


def _format_counts(counts: dict[str, int]) -> list[str]:
    return [f"{label}: {counts[label]}/{STUDIES}" for label in LABELS]


def render() -> str:
    """Return the verdict frequencies. Every number in here is computed by this file."""
    null_counts = _counts(*NULL)
    real_counts = _counts(*REAL)
    lines = [
        f"studies: {STUDIES}",
        f"tasks: {len(TASKS)}",
        f"trials per task: {TRIALS}",
        f"seed: {SEED}",
        f"bootstrap samples: {BOOTSTRAP}",
        f"confidence: {CONFIDENCE}",
        f"margin: {MARGIN}",
        "draw: bernoulli_pass (random.Random.random() < probability)",
        "verdict function: pass_rate_verdict",
        "sandbox: no",
        "model API: no",
        "",
        "null skill",
        f"baseline pass probability: {NULL[0]:.2f}",
        f"treatment pass probability: {NULL[1]:.2f}",
        *_format_counts(null_counts),
        (
            "null skill directional false positives (helps or hurts): "
            f"{null_counts[HELPS] + null_counts[HURTS]}/{STUDIES}"
        ),
        "",
        "real-effect skill",
        f"baseline pass probability: {REAL[0]:.2f}",
        f"treatment pass probability: {REAL[1]:.2f}",
        *_format_counts(real_counts),
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    print(render(), end="")


if __name__ == "__main__":
    main()
