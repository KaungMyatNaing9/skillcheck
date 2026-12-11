"""Bootstrap intervals, verdicts, and the outlier check."""

from __future__ import annotations

import random

import pytest

from skillcheck.errors import SkillCheckError
from skillcheck.stats import (
    HELPS,
    HURTS,
    INCONCLUSIVE,
    NO_EFFECT,
    VERDICT_PERMUTATION_SAMPLES,
    Interval,
    analyze,
    bca_interval,
    bootstrap_interval,
    bootstrap_samples,
    classify_verdict,
    inverse_normal_cdf,
    normal_cdf,
    pair_runs,
    pairs_from_deltas,
    pass_delta,
    pass_rate_verdict,
    percentile,
    permutation_test,
    trials_needed,
)
from tests.conftest import make_run, runs_for


def test_percentile_matches_type7_examples() -> None:
    assert percentile([0, 1, 2, 3, 4], 0) == 0
    assert percentile([0, 1, 2, 3, 4], 1) == 4
    assert percentile([0, 1, 2, 3, 4], 0.5) == 2
    assert percentile([0, 10], 0.5) == 5
    assert percentile([0, 10, 20], 0.25) == 5


def test_trials_needed_scales_with_one_over_sqrt_n() -> None:
    assert trials_needed(10, 0.2, 0.1) == 40
    assert trials_needed(10, 0.2, 0.05) == 160
    assert trials_needed(10, 0.02, 0.05) == 10
    assert trials_needed(10, 0.0, 0.05) == 10


def test_bootstrap_matches_an_independent_resampling() -> None:
    by_task = pair_runs(runs_for({"a": [1, 0], "b": [0, 0]}))
    actual = bootstrap_samples(by_task, pass_delta, seed=0, samples=500)
    rng = random.Random(0)
    deltas = {"a": [1.0, 0.0], "b": [0.0, 0.0]}
    expected: list[float] = []
    for _ in range(500):
        means = []
        for task_id in ("a", "b"):
            drawn = [deltas[task_id][rng.randrange(2)] for _ in range(2)]
            means.append(sum(drawn) / 2)
        expected.append(sum(means) / 2)
    assert actual == expected


def test_constant_effect_has_a_zero_width_interval() -> None:
    analysis = analyze(
        runs_for({"a": [1, 1], "b": [1, 1]}),
        seed=0,
        confidence=0.95,
        bootstrap_samples=200,
        margin=0.05,
    )
    assert analysis.pass_rate.estimate == 1
    assert analysis.pass_rate.ci_low == 1
    assert analysis.pass_rate.ci_high == 1
    # Four pairs of +1 have an exact sign-flip p of 0.125, so the percentile
    # interval excludes zero and the permutation test does not.
    assert analysis.verdict.unadjusted_label == HELPS
    assert analysis.verdict.label == INCONCLUSIVE
    assert analysis.verdict.permutation_agrees is False
    assert analysis.verdict.outlier_driven is False


def test_small_sample_percentile_and_permutation_disagree() -> None:
    """Cross-check case `small-sample`: percentile excludes zero, permutation p is 0.25."""
    runs = runs_for({"task-a": [1, 1, 0, 0], "task-b": [1, 0, 0, 0]})
    analysis = analyze(
        runs,
        seed=0,
        confidence=0.95,
        bootstrap_samples=2000,
        margin=0.05,
    )
    perm = permutation_test(pair_runs(runs), pass_delta, seed=0, samples=VERDICT_PERMUTATION_SAMPLES)
    assert analysis.pass_rate.ci_low > 0
    assert analysis.pass_rate.ci_high > 0
    assert analysis.verdict.unadjusted_label == HELPS
    assert perm.exact is True
    assert perm.p_value == pytest.approx(0.25)
    assert perm.p_value >= 0.05
    assert analysis.verdict.label == INCONCLUSIVE
    again = pass_rate_verdict(runs, seed=0, confidence=0.95, bootstrap_samples=2000, margin=0.05)
    assert again.label == INCONCLUSIVE


def test_larger_constant_effect_keeps_helps_when_permutation_agrees() -> None:
    analysis = analyze(
        runs_for({"a": [1, 1, 1, 1, 1, 1], "b": [1, 1, 1, 1, 1, 1]}),
        seed=0,
        confidence=0.95,
        bootstrap_samples=200,
        margin=0.05,
    )
    assert analysis.pass_rate.ci_low == 1
    assert analysis.verdict.permutation_rejects is True
    assert analysis.verdict.permutation_agrees is True
    assert analysis.verdict.label == HELPS
    assert "agree" in analysis.verdict.reason


def test_tasks_are_weighted_equally_when_trial_counts_differ() -> None:
    analysis = analyze(
        runs_for({"a": [1], "b": [0, 0, 0, 0]}),
        seed=0,
        confidence=0.95,
        bootstrap_samples=200,
        margin=0.05,
    )
    assert analysis.pass_rate.estimate == 0.5
    assert analysis.verdict.label == INCONCLUSIVE
    assert "2 trials" in analysis.verdict.reason or "Fewer than 2" in analysis.verdict.reason


def test_outlier_task_blocks_a_directional_verdict() -> None:
    analysis = analyze(
        runs_for({"a": [1, 1], "b": [0, 0], "c": [0, 0]}),
        seed=0,
        confidence=0.95,
        bootstrap_samples=200,
        margin=0.05,
    )
    assert analysis.pass_rate.estimate == pytest.approx(1 / 3)
    assert analysis.verdict.unadjusted_label == HELPS
    assert analysis.verdict.outlier_driven is True
    assert analysis.verdict.extreme_task_id == "a"
    assert analysis.verdict.estimate_without_extreme == 0
    assert analysis.verdict.label == INCONCLUSIVE


def test_uniform_positive_effect_is_not_an_outlier() -> None:
    analysis = analyze(
        runs_for({"a": [1, 1, 1, 1, 1], "b": [1, 1, 1, 1, 1], "c": [1, 0, 0, 0, 0]}),
        seed=0,
        confidence=0.95,
        bootstrap_samples=200,
        margin=0.05,
    )
    assert analysis.pass_rate.estimate == pytest.approx((1 + 1 + 0.2) / 3)
    assert analysis.verdict.outlier_driven is False
    assert analysis.verdict.label == HELPS


def test_null_effect_is_no_detectable_effect() -> None:
    analysis = analyze(
        runs_for({"a": [0, 0], "b": [0, 0]}),
        seed=0,
        confidence=0.95,
        bootstrap_samples=200,
        margin=0.05,
    )
    assert analysis.pass_rate.estimate == 0
    assert (analysis.pass_rate.ci_low, analysis.pass_rate.ci_high) == (0, 0)
    assert analysis.verdict.label == NO_EFFECT
    assert analysis.verdict.outlier_driven is False


def test_uniform_negative_effect_hurts() -> None:
    analysis = analyze(
        runs_for({"a": [-1, -1, -1, -1, -1, -1], "b": [-1, -1, -1, -1, -1, -1]}),
        seed=0,
        confidence=0.95,
        bootstrap_samples=200,
        margin=0.05,
    )
    assert analysis.verdict.label == HURTS
    assert analysis.verdict.permutation_agrees is True
    assert analysis.pass_rate.estimate == -1


def test_cancellation_is_not_called_no_effect() -> None:
    analysis = analyze(
        runs_for({"a": [1, 1], "b": [-1, -1]}),
        seed=0,
        confidence=0.95,
        bootstrap_samples=200,
        margin=0.05,
    )
    assert analysis.pass_rate.estimate == 0
    assert analysis.verdict.unadjusted_label == NO_EFFECT
    assert analysis.verdict.outlier_driven is True
    assert analysis.verdict.label == INCONCLUSIVE


def test_wide_interval_suggests_more_trials() -> None:
    verdict = classify_verdict(
        trials=5,
        margin=0.05,
        confidence=0.95,
        full=Interval(0.2, -0.05, 0.45),
        reduced=Interval(0.2, -0.05, 0.45),
        extreme_task_id="a",
        extreme_effect=0.2,
        task_count=2,
    )
    assert verdict.label == INCONCLUSIVE
    assert verdict.outlier_driven is False
    # half-width is 0.25, target is the 0.2 estimate: ceil(5 * (0.25/0.2)^2) = 8
    assert verdict.suggested_trials_per_task == 8
    assert "approximation" in verdict.reason


def test_near_zero_but_wide_interval_targets_the_margin() -> None:
    verdict = classify_verdict(
        trials=10,
        margin=0.05,
        confidence=0.95,
        full=Interval(0.0, -0.2, 0.2),
        reduced=Interval(0.0, -0.2, 0.2),
        extreme_task_id="a",
        extreme_effect=0.0,
        task_count=2,
    )
    assert verdict.label == INCONCLUSIVE
    assert verdict.suggested_trials_per_task == 160


def test_analyze_is_reproducible_for_a_noisy_sample() -> None:
    runs = runs_for({"a": [1, -1, 1, -1, 0, 1], "b": [0, 1, -1, 0, 1, -1]})
    kwargs = {"seed": 7, "confidence": 0.9, "bootstrap_samples": 300, "margin": 0.05}
    first = analyze(runs, **kwargs)
    second = analyze(runs, **kwargs)
    assert first.pass_rate == second.pass_rate
    assert first.verdict.label == second.verdict.label


def test_duplicate_and_unpaired_runs_error() -> None:
    runs = runs_for({"a": [1, 0]})
    with pytest.raises(SkillCheckError, match="Duplicate"):
        analyze(
            [*runs, make_run(task_id="a", condition="baseline", trial=1)],
            seed=0,
            confidence=0.95,
            bootstrap_samples=200,
            margin=0.05,
        )
    with pytest.raises(SkillCheckError, match="missing"):
        analyze(
            [make_run(task_id="a", condition="baseline", trial=1)],
            seed=0,
            confidence=0.95,
            bootstrap_samples=200,
            margin=0.05,
        )


def test_missing_tokens_and_partial_cost() -> None:
    runs = runs_for({"a": [1, 1], "b": [1, 1]}, tokens=None, cost=(1.0, 3.0))
    analysis = analyze(runs, seed=0, confidence=0.95, bootstrap_samples=200, margin=0.05)
    assert analysis.tokens.available is False
    assert analysis.cost.available is True
    assert analysis.cost.estimate == 2
    assert analysis.cost.ci_low == 2
    assert analysis.cost.ci_high == 2
    partial = runs_for({"a": [0, 0]})
    partial[0] = make_run(
        task_id="a",
        condition="baseline",
        trial=1,
        cost_usd=1.0,
        tokens_in=1,
        tokens_out=1,
    )
    # The treatment pair for trial 1 has no cost, so the metric is unavailable
    # and the partial coverage warning fires.
    partial_analysis = analyze(partial, seed=0, confidence=0.95, bootstrap_samples=200, margin=0.05)
    assert partial_analysis.cost.available is False
    assert any("partial" in warning.lower() for warning in partial_analysis.warnings)


def test_bootstrap_sample_floor() -> None:
    with pytest.raises(SkillCheckError, match="200"):
        analyze(
            runs_for({"a": [0, 0]}),
            seed=0,
            confidence=0.95,
            bootstrap_samples=10,
            margin=0.05,
        )


def test_zero_width_and_single_task_warnings() -> None:
    analysis = analyze(
        runs_for({"only": [1, 1]}),
        seed=0,
        confidence=0.95,
        bootstrap_samples=200,
        margin=0.05,
    )
    text = " ".join(analysis.warnings)
    assert "one task" in text
    assert "zero width" in text
    assert analysis.verdict.unadjusted_label == HELPS
    assert analysis.verdict.label == INCONCLUSIVE
    assert analysis.verdict.permutation_agrees is False


def test_normal_quantile_matches_known_values() -> None:
    assert normal_cdf(0) == pytest.approx(0.5)
    assert inverse_normal_cdf(0.5) == pytest.approx(0, abs=1e-9)
    assert inverse_normal_cdf(0.975) == pytest.approx(1.95996398454, abs=1e-6)
    assert normal_cdf(inverse_normal_cdf(0.025)) == pytest.approx(0.025, abs=1e-9)


def test_constant_sample_bca_matches_percentile() -> None:
    by_task = pairs_from_deltas({"a": [1, 1, 1, 1], "b": [1, 1, 1, 1]})
    percentile_interval = bootstrap_interval(by_task, pass_delta, seed=0, samples=200, confidence=0.95)
    corrected = bca_interval(by_task, pass_delta, seed=0, samples=200, confidence=0.95)
    assert percentile_interval == Interval(1, 1, 1)
    assert corrected == percentile_interval


def test_bca_matches_an_independent_formula() -> None:
    by_task = pairs_from_deltas({"a": [1, 1, 0, 0], "b": [1, 0, 1, 0]})
    seed, samples, confidence = 3, 400, 0.9
    actual = bca_interval(by_task, pass_delta, seed=seed, samples=samples, confidence=confidence)
    draws = bootstrap_samples(by_task, pass_delta, seed=seed, samples=samples)
    estimate = sum(sum(pass_delta(pair) for pair in pairs) / len(pairs) for pairs in by_task.values()) / len(by_task)
    jackknife: list[float] = []
    for task_id in sorted(by_task):
        pairs = by_task[task_id]
        for index in range(len(pairs)):
            reduced = dict(by_task)
            reduced[task_id] = pairs[:index] + pairs[index + 1 :]
            task_means = [sum(pass_delta(pair) for pair in reduced[key]) / len(reduced[key]) for key in sorted(reduced)]
            jackknife.append(sum(task_means) / len(task_means))
    center = sum(jackknife) / len(jackknife)
    diffs = [center - value for value in jackknife]
    sum_squares = sum(diff * diff for diff in diffs)
    acceleration = sum(diff**3 for diff in diffs) / (6 * sum_squares**1.5)
    less = sum(1 for draw in draws if draw < estimate)
    proportion = less / len(draws)
    floor = 1 / (len(draws) + 1)
    proportion = min(max(proportion, floor), 1 - floor)
    z0 = inverse_normal_cdf(proportion)
    alpha = (1 - confidence) / 2

    def level(tail: float) -> float:
        z_tail = inverse_normal_cdf(tail)
        return normal_cdf(z0 + (z0 + z_tail) / (1 - acceleration * (z0 + z_tail)))

    assert actual.estimate == pytest.approx(estimate)
    assert actual.ci_low == pytest.approx(percentile(draws, level(alpha)))
    assert actual.ci_high == pytest.approx(percentile(draws, level(1 - alpha)))


def test_exact_sign_flip_permutation() -> None:
    four = pairs_from_deltas({"a": [1, 1], "b": [1, 1]})
    result = permutation_test(four, pass_delta, seed=0, samples=50)
    assert result.exact is True
    assert result.permutations == 16
    assert result.p_value == pytest.approx(2 / 16)
    six = pairs_from_deltas({"a": [1, 1, 1], "b": [1, 1, 1]})
    six_result = permutation_test(six, pass_delta, seed=99, samples=50)
    assert six_result.exact is True
    assert six_result.p_value == pytest.approx(2 / 64)
    zeros = pairs_from_deltas({"a": [0, 0], "b": [0, 0]})
    assert permutation_test(zeros, pass_delta, seed=0, samples=10).p_value == 1


def test_monte_carlo_permutation_is_seeded() -> None:
    by_task = pairs_from_deltas({"a": [1, 0, -1, 1, 0, 0, 1, 0], "b": [0, 1, 0, -1, 1, 0, 0, 1]})
    kwargs = {"seed": 11, "samples": 300, "exact_limit": 4}
    first = permutation_test(by_task, pass_delta, **kwargs)
    second = permutation_test(by_task, pass_delta, **kwargs)
    assert first.exact is False
    assert first.p_value == second.p_value
    assert 0 < first.p_value <= 1


def test_bca_requires_two_trials_per_task() -> None:
    with pytest.raises(SkillCheckError, match="jackknife"):
        bca_interval(pairs_from_deltas({"a": [1], "b": [1, 0]}), pass_delta, seed=0, samples=50, confidence=0.95)


@pytest.mark.parametrize(
    "deltas",
    [
        {"a": [1, 1], "b": [1, 1]},
        {"a": [0, 0], "b": [0, 0]},
        {"a": [1, 1], "b": [0, 0], "c": [0, 0]},
        {"a": [1, -1, 0, 1], "b": [0, 1, -1, 0]},
        {"a": [-1, -1], "b": [-1, 0]},
    ],
)
def test_pass_rate_verdict_matches_analyze(deltas: dict[str, list[int]]) -> None:
    runs = runs_for(deltas)
    kwargs = {"seed": 4, "confidence": 0.95, "bootstrap_samples": 200, "margin": 0.05}
    full = analyze(runs, **kwargs)
    light = pass_rate_verdict(runs, **kwargs)
    assert light.label == full.verdict.label
    assert light.outlier_driven == full.verdict.outlier_driven
    assert light.extreme_task_id == full.verdict.extreme_task_id
    assert light.suggested_trials_per_task == full.verdict.suggested_trials_per_task


def test_power_simulation_is_seeded_and_labeled_apart_from_sqrt_n() -> None:
    runs = runs_for({"a": [1, 0, 0, -1, 1, 0], "b": [0, 1, -1, 0, 1, 0], "c": [1, -1, 0, 0, 0, 1]})
    kwargs = {
        "seed": 2,
        "confidence": 0.95,
        "bootstrap_samples": 200,
        "margin": 0.05,
        "power_simulation": True,
        "power_studies": 15,
        "power_inner_samples": 200,
        "power_max_trials": 24,
    }
    first = analyze(runs, **kwargs)
    second = analyze(runs, **kwargs)
    reason = first.verdict.reason
    assert first.verdict.label == INCONCLUSIVE
    assert "1/sqrt(n) approximation" in reason
    assert "This 1/sqrt(n) figure is an approximation, not a power simulation." in reason
    assert "Seeded power simulation" in reason
    assert "separate from the 1/sqrt(n) approximation" in reason
    assert first.verdict.suggested_trials_per_task is not None
    assert first.verdict.power_simulation_trials is not None
    assert first.verdict.power_simulation_seed == 2
    assert first.verdict.reason == second.verdict.reason
    assert first.verdict.power_simulation_trials == second.verdict.power_simulation_trials
    assert first.verdict.power_simulation_power == second.verdict.power_simulation_power
