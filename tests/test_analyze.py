import math

import pytest

from loop_transformer.analyze import (
    describe_values,
    exact_sign_flip_p_value,
    extract_metric,
    paired_difference,
)


def _report(seed: int, test_accuracy: float, four_step_accuracy: float) -> dict:
    return {
        "seed": seed,
        "parameter_count": 100,
        "steps_completed": 10,
        "test": {
            "loss": 1.0 - test_accuracy,
            "accuracy": test_accuracy,
            "by_steps": {"4": {"accuracy": four_step_accuracy}},
        },
        "validation": {"accuracy": test_accuracy + 0.01},
    }


def test_describe_values_uses_sample_standard_deviation() -> None:
    summary = describe_values([1.0, 2.0, 3.0])

    assert summary["mean"] == pytest.approx(2.0)
    assert summary["std"] == pytest.approx(1.0)
    assert summary["min"] == 1.0
    assert summary["max"] == 3.0
    assert summary["count"] == 3


def test_extract_metric_reads_nested_step_accuracy() -> None:
    report = _report(0, 0.5, 0.25)

    assert extract_metric(report, "test_four_step_accuracy") == 0.25
    assert extract_metric(report, "test_accuracy") == 0.5


def test_paired_difference_preserves_seed_pairing_and_exact_p_value() -> None:
    left = {
        0: _report(0, 0.6, 0.4),
        1: _report(1, 0.7, 0.5),
        2: _report(2, 0.8, 0.6),
    }
    right = {
        0: _report(0, 0.5, 0.4),
        1: _report(1, 0.5, 0.4),
        2: _report(2, 0.5, 0.4),
    }

    result = paired_difference(left, right, "test_accuracy")

    assert result["seeds"] == [0, 1, 2]
    assert result["values"] == pytest.approx([0.1, 0.2, 0.3])
    assert result["mean"] == pytest.approx(0.2)
    assert result["std"] == pytest.approx(0.1)
    assert result["left_greater_count"] == 3
    assert result["right_greater_count"] == 0
    assert result["exact_sign_flip_p_two_sided"] == pytest.approx(0.25)


def test_exact_sign_flip_p_value_counts_both_tails() -> None:
    assert exact_sign_flip_p_value([1.0, -1.0, 1.0, -1.0]) == 1.0
    assert exact_sign_flip_p_value([1.0, 2.0]) == 0.5
    assert math.isclose(exact_sign_flip_p_value([0.0, 0.0]), 1.0)
