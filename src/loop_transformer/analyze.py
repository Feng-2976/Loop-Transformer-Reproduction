"""Aggregate completed experiment runs and compute seed-level paired statistics."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

EXPERIMENT_ORDER = (
    "e0-baseline",
    "e4-direct-loop1",
    "e1-direct-loop",
    "e4-direct-loop4",
    "e4-gated-loop1",
    "e1-gated-loop",
    "e4-gated-loop4",
    "e2-unrolled-loop2",
    "e3-baseline-budget-direct",
    "e3-baseline-budget-gated",
)

PAIRED_COMPARISONS = (
    ("e4-direct-loop1", "e0-baseline"),
    ("e1-direct-loop", "e4-direct-loop1"),
    ("e4-direct-loop4", "e1-direct-loop"),
    ("e4-gated-loop1", "e4-direct-loop1"),
    ("e1-gated-loop", "e4-gated-loop1"),
    ("e1-gated-loop", "e1-direct-loop"),
    ("e4-gated-loop4", "e1-gated-loop"),
    ("e4-gated-loop4", "e4-direct-loop4"),
    ("e2-unrolled-loop2", "e1-direct-loop"),
    ("e3-baseline-budget-direct", "e1-direct-loop"),
    ("e3-baseline-budget-gated", "e1-gated-loop"),
)

METRICS = {
    "validation_accuracy": ("validation", "accuracy"),
    "test_accuracy": ("test", "accuracy"),
    "test_four_step_accuracy": ("test", "by_steps", "4", "accuracy"),
    "test_loss": ("test", "loss"),
}


def load_seed_metrics(experiment_directory: str | Path) -> dict[int, dict[str, Any]]:
    run_directory = Path(experiment_directory)
    seed_metrics: dict[int, dict[str, Any]] = {}
    for metrics_path in sorted(run_directory.glob("seed-*/metrics.json")):
        report = json.loads(metrics_path.read_text(encoding="utf-8"))
        seed = int(report["seed"])
        if seed in seed_metrics:
            raise ValueError(f"duplicate seed {seed} in {run_directory}")
        seed_metrics[seed] = report
    if not seed_metrics:
        raise ValueError(f"no seed metrics found in {run_directory}")
    return seed_metrics


def _lookup(report: dict[str, Any], path: tuple[str, ...]) -> float:
    value: Any = report
    for key in path:
        value = value[key]
    return float(value)


def extract_metric(report: dict[str, Any], metric: str) -> float:
    if metric not in METRICS:
        raise ValueError(f"unsupported metric: {metric!r}")
    return _lookup(report, METRICS[metric])


def describe_values(values: Iterable[float]) -> dict[str, Any]:
    samples = list(values)
    if not samples:
        raise ValueError("at least one value is required")
    mean = math.fsum(samples) / len(samples)
    if len(samples) < 2:
        std = 0.0
    else:
        variance = math.fsum((value - mean) ** 2 for value in samples) / (len(samples) - 1)
        std = math.sqrt(variance)
    return {
        "count": len(samples),
        "values": samples,
        "mean": mean,
        "std": std,
        "min": min(samples),
        "max": max(samples),
    }


def summarize_experiment(
    seed_metrics: dict[int, dict[str, Any]],
    metrics: Iterable[str] = tuple(METRICS),
) -> dict[str, Any]:
    seeds = sorted(seed_metrics)
    first_report = seed_metrics[seeds[0]]
    return {
        "seeds": seeds,
        "parameters": int(first_report["parameter_count"]),
        "steps": int(first_report["steps_completed"]),
        "metrics": {
            metric: describe_values(extract_metric(seed_metrics[seed], metric) for seed in seeds)
            for metric in metrics
        },
    }


def exact_sign_flip_p_value(differences: list[float]) -> float:
    """Two-sided paired sign-flip p-value over all 2^n sign assignments."""

    if not differences:
        raise ValueError("at least one paired difference is required")
    observed = abs(math.fsum(differences) / len(differences))
    extreme = 0
    total = 1 << len(differences)
    for mask in range(total):
        signed_sum = math.fsum(
            -value if mask & (1 << index) else value for index, value in enumerate(differences)
        )
        if abs(signed_sum / len(differences)) >= observed - 1e-12:
            extreme += 1
    return extreme / total


def paired_difference(
    left: dict[int, dict[str, Any]],
    right: dict[int, dict[str, Any]],
    metric: str,
) -> dict[str, Any]:
    common_seeds = sorted(set(left) & set(right))
    if not common_seeds:
        raise ValueError("paired comparison requires at least one shared seed")
    differences = [
        extract_metric(left[seed], metric) - extract_metric(right[seed], metric)
        for seed in common_seeds
    ]
    summary = describe_values(differences)
    summary.update(
        {
            "seeds": common_seeds,
            "left_greater_count": sum(value > 0 for value in differences),
            "right_greater_count": sum(value < 0 for value in differences),
            "exact_sign_flip_p_two_sided": exact_sign_flip_p_value(differences),
        }
    )
    return summary


def summarize_run_root(run_root: str | Path) -> dict[str, Any]:
    root = Path(run_root)
    loaded: dict[str, dict[int, dict[str, Any]]] = {}
    for experiment_id in EXPERIMENT_ORDER:
        directory = root / experiment_id
        if (directory / "summary.json").is_file():
            loaded[experiment_id] = load_seed_metrics(directory)

    summary = {
        "source": str(run_root).replace("\\", "/"),
        "experiments": {
            experiment_id: summarize_experiment(seed_metrics)
            for experiment_id, seed_metrics in loaded.items()
        },
        "paired": [],
    }
    for left_id, right_id in PAIRED_COMPARISONS:
        if left_id not in loaded or right_id not in loaded:
            continue
        for metric in ("test_accuracy", "test_four_step_accuracy", "test_loss"):
            summary["paired"].append(
                {
                    "left": left_id,
                    "right": right_id,
                    "metric": metric,
                    **paired_difference(loaded[left_id], loaded[right_id], metric),
                }
            )
    return summary


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Summarize completed experiment metrics.")
    parser.add_argument("--runs-dir", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    summary = summarize_run_root(args.runs_dir)
    serialized = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    if args.output is None:
        print(serialized, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
