import torch

from loop_transformer.config import TaskConfig
from loop_transformer.tasks import (
    CompositionSplit,
    build_modular_composition,
)


def _task_config(task_seed: int = 7) -> TaskConfig:
    return TaskConfig(
        name="modular-operation-composition",
        num_symbols=8,
        num_operations=4,
        max_steps=3,
        train_examples=96,
        validation_examples=30,
        test_examples=30,
        task_seed=task_seed,
    )


def _apply_operation(value: int, operation_id: int, modulus: int) -> int:
    if operation_id == 0:
        return value
    if operation_id == 1:
        return (value + 1) % modulus
    if operation_id == 2:
        return (3 * value + 1) % modulus
    return (-value) % modulus


def _assert_composition_targets(split: CompositionSplit, task: TaskConfig) -> None:
    for row in range(split.input_ids.shape[0]):
        tokens = split.input_ids[row]
        assert 0 <= int(tokens[0]) < task.num_symbols
        assert int(tokens[-1]) == task.num_symbols + task.num_operations

        value = int(tokens[0])
        active_operations = 0
        for token in tokens[1:-1]:
            operation_id = int(token) - task.num_symbols
            assert 0 <= operation_id < task.num_operations
            if operation_id != 0:
                active_operations += 1
            value = _apply_operation(value, operation_id, task.num_symbols)
        assert active_operations == int(split.steps[row])
        assert int(split.targets[row]) == value


def test_generates_expected_shapes_and_valid_compositions() -> None:
    task = _task_config()
    data = build_modular_composition(task)

    for split, count in (
        (data.train, task.train_examples),
        (data.validation, task.validation_examples),
        (data.test, task.test_examples),
    ):
        assert split.input_ids.shape == (count, task.sequence_length)
        assert split.targets.shape == (count,)
        assert split.steps.shape == (count,)
        assert set(split.steps.tolist()) == set(range(1, task.max_steps + 1))
        assert int(split.targets.min()) >= 0
        assert int(split.targets.max()) < task.num_symbols
        _assert_composition_targets(split, task)


def test_generation_is_deterministic() -> None:
    task = _task_config()
    first = build_modular_composition(task)
    second = build_modular_composition(task)

    for field in ("train", "validation", "test"):
        first_split = getattr(first, field)
        second_split = getattr(second, field)
        assert torch.equal(first_split.input_ids, second_split.input_ids)
        assert torch.equal(first_split.targets, second_split.targets)
        assert torch.equal(first_split.steps, second_split.steps)


def test_task_seed_changes_the_data() -> None:
    first = build_modular_composition(_task_config(task_seed=7))
    second = build_modular_composition(_task_config(task_seed=8))

    assert not torch.equal(first.train.input_ids, second.train.input_ids)


def test_splits_do_not_share_examples() -> None:
    task = _task_config()
    data = build_modular_composition(task)

    examples = [
        tuple(int(token) for token in row)
        for split in (data.train, data.validation, data.test)
        for row in split.input_ids
    ]

    assert len(examples) == len(set(examples))


def test_every_difficulty_is_present_in_each_split() -> None:
    task = _task_config()
    data = build_modular_composition(task)

    for split, expected_count in (
        (data.train, task.train_examples),
        (data.validation, task.validation_examples),
        (data.test, task.test_examples),
    ):
        assert split.steps.shape[0] == expected_count
        assert set(split.steps.tolist()) == set(range(1, task.max_steps + 1))
