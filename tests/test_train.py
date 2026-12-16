import json
from dataclasses import replace
from pathlib import Path

import torch

from loop_transformer.config import (
    ExperimentConfig,
    ModelConfig,
    TaskConfig,
    TrainingConfig,
)
from loop_transformer.train import run_experiment


def _tiny_experiment() -> ExperimentConfig:
    return ExperimentConfig(
        experiment_id="reproducibility-test",
        task=TaskConfig(
            name="modular-operation-composition",
            num_symbols=8,
            num_operations=4,
            max_steps=3,
            train_examples=64,
            validation_examples=24,
            test_examples=24,
            task_seed=17,
        ),
        model=ModelConfig(
            name="standard-transformer",
            d_model=16,
            n_heads=4,
            n_layers=1,
            ffn_dim=32,
            max_sequence_length=5,
            dropout=0.0,
        ),
        training=TrainingConfig(
            seeds=(13,),
            batch_size=8,
            max_steps=2,
            learning_rate=0.001,
            weight_decay=0.01,
            grad_clip=1.0,
            eval_interval=1,
        ),
    )


def test_tiny_experiment_is_reproducible(tmp_path: Path) -> None:
    config = _tiny_experiment()

    first = run_experiment(config, torch.device("cpu"), tmp_path / "first")
    second = run_experiment(config, torch.device("cpu"), tmp_path / "second")

    assert first["test"] == second["test"]
    assert first["validation"] == second["validation"]

    run_directory = tmp_path / "first" / config.experiment_id
    metrics_path = run_directory / "seed-13" / "metrics.json"
    resolved_config_path = run_directory / "resolved-config.json"
    assert metrics_path.is_file()
    assert resolved_config_path.is_file()

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["steps_completed"] == 2
    assert metrics["parameter_count"] > 0
    assert len(metrics["history"]) == 3
    assert metrics["test"]["examples"] == config.task.test_examples


def test_gated_loop_model_trains_and_writes_metrics(tmp_path: Path) -> None:
    standard = _tiny_experiment()
    looped_model = replace(
        standard.model,
        name="looped-transformer",
        n_layers=3,
        shared_layer_start=1,
        shared_layer_count=1,
        num_loops=2,
        update="gated",
    )
    config = replace(
        standard,
        experiment_id="looped-training-test",
        model=looped_model,
    )

    summary = run_experiment(config, torch.device("cpu"), tmp_path)
    metrics_path = tmp_path / config.experiment_id / "seed-13" / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    assert summary["test"]["accuracy"]["mean"] >= 0
    assert metrics["steps_completed"] == 2
    assert metrics["parameter_count"] > 0


def test_diagnostics_record_steps_and_loops_without_changing_metrics(tmp_path: Path) -> None:
    standard = _tiny_experiment()
    looped_model = replace(
        standard.model,
        name="looped-transformer",
        n_layers=3,
        shared_layer_start=1,
        shared_layer_count=1,
        num_loops=2,
        update="gated",
    )
    config = replace(
        standard,
        experiment_id="diagnostic-training-test",
        model=looped_model,
    )

    plain_summary = run_experiment(config, torch.device("cpu"), tmp_path / "plain")
    diagnostic_summary = run_experiment(
        config,
        torch.device("cpu"),
        tmp_path / "diagnostic",
        collect_diagnostics=True,
    )

    assert diagnostic_summary["test"] == plain_summary["test"]
    assert diagnostic_summary["validation"] == plain_summary["validation"]

    metrics_path = tmp_path / "diagnostic" / config.experiment_id / "seed-13" / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    step_diagnostics = metrics["step_diagnostics"]
    assert len(step_diagnostics["step_losses"]) == 2
    assert len(step_diagnostics["grad_norms"]) == 2
    assert step_diagnostics["nonfinite_loss_count"] == 0
    assert step_diagnostics["loss_spikes"]["count"] == 0

    loop_diagnostics = metrics["test"]["loop_diagnostics"]
    assert [entry["loop"] for entry in loop_diagnostics] == [1, 2]
    assert all(0.0 <= entry["gate_mean"] <= 1.0 for entry in loop_diagnostics)
    assert all(0.0 <= entry["gate_saturation_ratio"] <= 1.0 for entry in loop_diagnostics)
    assert all(entry["effective_update_norm"] > 0 for entry in loop_diagnostics)

    resolved = json.loads(
        (tmp_path / "diagnostic" / config.experiment_id / "resolved-config.json").read_text(
            encoding="utf-8"
        )
    )
    assert resolved["diagnostics"]["enabled"] is True
