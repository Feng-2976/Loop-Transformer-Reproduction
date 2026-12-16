"""Deterministic modular-operation composition task."""

import math
from dataclasses import dataclass

import numpy as np
import torch

from loop_transformer.config import TaskConfig


@dataclass(frozen=True)
class CompositionSplit:
    input_ids: torch.Tensor
    targets: torch.Tensor
    steps: torch.Tensor


@dataclass(frozen=True)
class CompositionData:
    train: CompositionSplit
    validation: CompositionSplit
    test: CompositionSplit


def _allocate_evenly(total: int, capacities: list[int]) -> list[int]:
    allocations = [0] * len(capacities)
    remaining = total
    while remaining:
        made_progress = False
        for index, capacity in enumerate(capacities):
            if remaining and allocations[index] < capacity:
                allocations[index] += 1
                remaining -= 1
                made_progress = True
        if not made_progress:
            raise ValueError("requested examples exceed the available unique capacity")
    return allocations


def _difficulty_capacities(task: TaskConfig) -> list[int]:
    return [
        task.num_symbols
        * math.comb(task.max_steps, step_count)
        * (task.num_operations - 1) ** step_count
        for step_count in range(1, task.max_steps + 1)
    ]


def _split_quotas(task: TaskConfig) -> dict[str, list[int]]:
    capacities = _difficulty_capacities(task)
    evaluation_total = task.validation_examples + task.test_examples
    evaluation_quotas = _allocate_evenly(evaluation_total, capacities)

    validation_quotas = [
        quota * task.validation_examples // evaluation_total for quota in evaluation_quotas
    ]
    test_quotas = [
        quota - validation_quota
        for quota, validation_quota in zip(evaluation_quotas, validation_quotas, strict=True)
    ]

    remaining_capacities = [
        capacity - evaluation_quota
        for capacity, evaluation_quota in zip(capacities, evaluation_quotas, strict=True)
    ]
    train_quotas = _allocate_evenly(task.train_examples, remaining_capacities)
    return {
        "train": train_quotas,
        "validation": validation_quotas,
        "test": test_quotas,
    }


def _apply_operation(value: int, operation_id: int, modulus: int) -> int:
    if operation_id == 0:
        return value
    if operation_id == 1:
        return (value + 1) % modulus
    if operation_id == 2:
        return (3 * value + 1) % modulus
    if operation_id == 3:
        return (-value) % modulus
    raise ValueError(f"unsupported operation id: {operation_id}")


def _make_split(
    rng: np.random.Generator,
    task: TaskConfig,
    quotas: list[int],
    seen_examples: set[tuple[int, ...]],
) -> CompositionSplit:
    identity_token = task.num_symbols
    query_token = task.num_symbols + task.num_operations
    rows: list[np.ndarray] = []
    targets: list[int] = []
    steps: list[int] = []

    for step_count, example_count in enumerate(quotas, start=1):
        accepted = 0
        while accepted < example_count:
            positions = np.sort(rng.choice(task.max_steps, size=step_count, replace=False))
            operation_ids = rng.integers(
                1,
                task.num_operations,
                size=step_count,
            )
            start_symbol = int(rng.integers(0, task.num_symbols))

            row = np.full(task.sequence_length, identity_token, dtype=np.int64)
            row[0] = start_symbol
            row[positions + 1] = task.num_symbols + operation_ids
            row[-1] = query_token
            key = tuple(int(token) for token in row)
            if key in seen_examples:
                continue

            seen_examples.add(key)
            value = start_symbol
            for token in row[1:-1]:
                value = _apply_operation(
                    value,
                    int(token) - task.num_symbols,
                    task.num_symbols,
                )
            rows.append(row)
            targets.append(value)
            steps.append(step_count)
            accepted += 1

    order = rng.permutation(len(rows))
    return CompositionSplit(
        input_ids=torch.from_numpy(np.stack(rows)[order]),
        targets=torch.from_numpy(np.asarray(targets, dtype=np.int64)[order]),
        steps=torch.from_numpy(np.asarray(steps, dtype=np.int64)[order]),
    )


def build_modular_composition(task: TaskConfig) -> CompositionData:
    """Generate balanced, disjoint splits for the fixed affine operation set."""

    train_rng, validation_rng, test_rng = np.random.default_rng(task.task_seed).spawn(3)
    quotas = _split_quotas(task)
    seen_examples: set[tuple[int, ...]] = set()

    return CompositionData(
        train=_make_split(train_rng, task, quotas["train"], seen_examples),
        validation=_make_split(
            validation_rng,
            task,
            quotas["validation"],
            seen_examples,
        ),
        test=_make_split(test_rng, task, quotas["test"], seen_examples),
    )
