"""Typed experiment configuration loaded from YAML files."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


def _require_mapping(value: Any, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be a mapping")
    return value


def _require_exact_keys(mapping: dict[str, Any], expected: set[str], context: str) -> None:
    actual = set(mapping)
    missing = sorted(expected - actual)
    unknown = sorted(actual - expected)
    if missing or unknown:
        details = []
        if missing:
            details.append(f"missing keys: {', '.join(missing)}")
        if unknown:
            details.append(f"unknown keys: {', '.join(unknown)}")
        raise ValueError(f"{context} has {'; '.join(details)}")


def _require_positive_int(value: Any, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _require_nonnegative_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _require_number(value: Any, name: str) -> float:
    if type(value) not in {int, float}:
        raise ValueError(f"{name} must be a number")
    return float(value)


def _require_positive_number(value: Any, name: str) -> float:
    number = _require_number(value, name)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _require_nonnegative_number(value: Any, name: str) -> float:
    number = _require_number(value, name)
    if number < 0:
        raise ValueError(f"{name} must be non-negative")
    return number


@dataclass(frozen=True)
class TaskConfig:
    name: str
    num_symbols: int
    num_operations: int
    max_steps: int
    train_examples: int
    validation_examples: int
    test_examples: int
    task_seed: int

    def __post_init__(self) -> None:
        if self.name != "modular-operation-composition":
            raise ValueError(f"unsupported task: {self.name!r}")
        _require_positive_int(self.num_symbols, "task.num_symbols")
        _require_positive_int(self.num_operations, "task.num_operations")
        _require_positive_int(self.max_steps, "task.max_steps")
        _require_positive_int(self.train_examples, "task.train_examples")
        _require_positive_int(self.validation_examples, "task.validation_examples")
        _require_positive_int(self.test_examples, "task.test_examples")
        _require_nonnegative_int(self.task_seed, "task.task_seed")
        if self.num_symbols < 2:
            raise ValueError("task.num_symbols must be at least 2")
        if self.num_symbols > 32:
            raise ValueError("task.num_symbols must not exceed 32")
        if self.num_operations != 4:
            raise ValueError("task.num_operations must be 4 for the defined operation set")
        if self.max_steps > 32:
            raise ValueError("task.max_steps must not exceed 32")
        possible_examples = self.num_symbols * (self.num_operations**self.max_steps - 1)
        requested_examples = self.train_examples + self.validation_examples + self.test_examples
        if requested_examples > possible_examples:
            raise ValueError(
                "requested examples exceed the number of unique task samples "
                f"({requested_examples} > {possible_examples})"
            )

    @property
    def input_vocab_size(self) -> int:
        return self.num_symbols + self.num_operations + 1

    @property
    def sequence_length(self) -> int:
        return self.max_steps + 2


@dataclass(frozen=True)
class ModelConfig:
    name: str
    d_model: int
    n_heads: int
    n_layers: int
    ffn_dim: int
    max_sequence_length: int
    dropout: float
    shared_layer_start: int = 0
    shared_layer_count: int = 0
    num_loops: int = 1
    update: str = "none"

    def __post_init__(self) -> None:
        if self.name not in {"standard-transformer", "looped-transformer"}:
            raise ValueError(f"unsupported model: {self.name!r}")
        _require_positive_int(self.d_model, "model.d_model")
        _require_positive_int(self.n_heads, "model.n_heads")
        _require_positive_int(self.n_layers, "model.n_layers")
        _require_positive_int(self.ffn_dim, "model.ffn_dim")
        _require_positive_int(self.max_sequence_length, "model.max_sequence_length")
        if self.d_model % self.n_heads != 0:
            raise ValueError("model.d_model must be divisible by model.n_heads")
        dropout = _require_number(self.dropout, "model.dropout")
        if not 0 <= dropout < 1:
            raise ValueError("model.dropout must be in [0, 1)")
        _require_nonnegative_int(self.shared_layer_start, "model.shared_layer_start")
        _require_nonnegative_int(self.shared_layer_count, "model.shared_layer_count")
        _require_positive_int(self.num_loops, "model.num_loops")

        if self.name == "standard-transformer":
            if (
                self.shared_layer_start != 0
                or self.shared_layer_count != 0
                or self.num_loops != 1
                or self.update != "none"
            ):
                raise ValueError("standard-transformer does not accept loop settings")
            return

        if self.shared_layer_count < 1:
            raise ValueError("looped-transformer requires model.shared_layer_count >= 1")
        if self.shared_layer_start + self.shared_layer_count > self.n_layers:
            raise ValueError("shared layer range exceeds model.n_layers")
        if self.update not in {"direct", "gated"}:
            raise ValueError("looped-transformer update must be 'direct' or 'gated'")


@dataclass(frozen=True)
class TrainingConfig:
    seeds: tuple[int, ...]
    batch_size: int
    max_steps: int
    learning_rate: float
    weight_decay: float
    grad_clip: float
    eval_interval: int

    def __post_init__(self) -> None:
        if not self.seeds:
            raise ValueError("training.seeds must contain at least one seed")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("training.seeds must not contain duplicates")
        for seed in self.seeds:
            _require_nonnegative_int(seed, "each training seed")
            if seed >= 2**32:
                raise ValueError("training seeds must be smaller than 2**32")
        _require_positive_int(self.batch_size, "training.batch_size")
        _require_positive_int(self.max_steps, "training.max_steps")
        _require_positive_number(self.learning_rate, "training.learning_rate")
        _require_nonnegative_number(self.weight_decay, "training.weight_decay")
        _require_positive_number(self.grad_clip, "training.grad_clip")
        _require_positive_int(self.eval_interval, "training.eval_interval")


@dataclass(frozen=True)
class ExperimentConfig:
    experiment_id: str
    task: TaskConfig
    model: ModelConfig
    training: TrainingConfig

    def __post_init__(self) -> None:
        if not isinstance(self.experiment_id, str) or not self.experiment_id.strip():
            raise ValueError("experiment_id must be a non-empty string")
        if self.model.max_sequence_length < self.task.sequence_length:
            raise ValueError("model.max_sequence_length is shorter than the task sequence length")


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    """Load and validate a self-contained experiment configuration."""

    config_path = Path(path)
    document = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = _require_mapping(document, "configuration")
    _require_exact_keys(root, {"experiment_id", "task", "model", "training"}, "configuration")

    task_data = _require_mapping(root["task"], "task")
    _require_exact_keys(
        task_data,
        {
            "name",
            "num_symbols",
            "num_operations",
            "max_steps",
            "train_examples",
            "validation_examples",
            "test_examples",
            "task_seed",
        },
        "task",
    )

    model_data = _require_mapping(root["model"], "model")
    base_model_keys = {
        "name",
        "d_model",
        "n_heads",
        "n_layers",
        "ffn_dim",
        "max_sequence_length",
        "dropout",
    }
    loop_model_keys = {
        "shared_layer_start",
        "shared_layer_count",
        "num_loops",
        "update",
    }
    if model_data.get("name") == "standard-transformer":
        expected_model_keys = base_model_keys
    else:
        expected_model_keys = base_model_keys | loop_model_keys
    _require_exact_keys(
        model_data,
        expected_model_keys,
        "model",
    )

    training_data = _require_mapping(root["training"], "training")
    _require_exact_keys(
        training_data,
        {
            "seeds",
            "batch_size",
            "max_steps",
            "learning_rate",
            "weight_decay",
            "grad_clip",
            "eval_interval",
        },
        "training",
    )
    raw_seeds = training_data["seeds"]
    if not isinstance(raw_seeds, (list, tuple)):
        raise ValueError("training.seeds must be a list")

    return ExperimentConfig(
        experiment_id=root["experiment_id"],
        task=TaskConfig(**task_data),
        model=ModelConfig(**model_data),
        training=TrainingConfig(**{**training_data, "seeds": tuple(raw_seeds)}),
    )
