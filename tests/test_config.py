from pathlib import Path

import pytest
import yaml

from loop_transformer.config import load_experiment_config


def _valid_config() -> dict:
    return {
        "experiment_id": "config-test",
        "task": {
            "name": "modular-operation-composition",
            "num_symbols": 8,
            "num_operations": 4,
            "max_steps": 3,
            "train_examples": 32,
            "validation_examples": 16,
            "test_examples": 16,
            "task_seed": 11,
        },
        "model": {
            "name": "standard-transformer",
            "d_model": 16,
            "n_heads": 4,
            "n_layers": 1,
            "ffn_dim": 32,
            "max_sequence_length": 5,
            "dropout": 0.1,
        },
        "training": {
            "seeds": [0],
            "batch_size": 8,
            "max_steps": 2,
            "learning_rate": 0.001,
            "weight_decay": 0.01,
            "grad_clip": 1.0,
            "eval_interval": 1,
        },
    }


def test_loads_smoke_config() -> None:
    root = Path(__file__).resolve().parents[1]
    config = load_experiment_config(root / "configs/experiments/e0-baseline-smoke.yaml")

    assert config.experiment_id == "e0-baseline-smoke"
    assert config.task.sequence_length == config.model.max_sequence_length == 6
    assert config.task.input_vocab_size == 37
    assert config.training.seeds == (0,)


def test_loads_gated_loop_smoke_config() -> None:
    root = Path(__file__).resolve().parents[1]
    config = load_experiment_config(root / "configs/experiments/e1-gated-loop-smoke.yaml")

    assert config.model.name == "looped-transformer"
    assert config.model.shared_layer_start == 1
    assert config.model.shared_layer_count == 2
    assert config.model.num_loops == 2
    assert config.model.update == "gated"


def test_rejects_unknown_key(tmp_path: Path) -> None:
    data = _valid_config()
    data["model"]["unexpected"] = True
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ValueError, match="unknown keys: unexpected"):
        load_experiment_config(path)


def test_rejects_model_context_shorter_than_task(tmp_path: Path) -> None:
    data = _valid_config()
    data["model"]["max_sequence_length"] = 4
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ValueError, match="shorter than the task sequence length"):
        load_experiment_config(path)


def test_rejects_more_examples_than_unique_samples(tmp_path: Path) -> None:
    data = _valid_config()
    data["task"]["train_examples"] = 480
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ValueError, match="unique task samples"):
        load_experiment_config(path)
