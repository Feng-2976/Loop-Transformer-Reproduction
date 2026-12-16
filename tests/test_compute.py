from dataclasses import replace
from pathlib import Path

from loop_transformer.compute import (
    effective_layer_applications,
    estimate_forward_matmul_flops,
    planned_training_forward_flops,
    steps_for_equal_compute,
)
from loop_transformer.config import (
    ExperimentConfig,
    ModelConfig,
    TaskConfig,
    load_experiment_config,
)
from loop_transformer.model import build_model


def _task() -> TaskConfig:
    return TaskConfig(
        name="modular-operation-composition",
        num_symbols=8,
        num_operations=4,
        max_steps=3,
        train_examples=64,
        validation_examples=24,
        test_examples=24,
        task_seed=17,
    )


def _standard_model() -> ModelConfig:
    return ModelConfig(
        name="standard-transformer",
        d_model=8,
        n_heads=2,
        n_layers=2,
        ffn_dim=16,
        max_sequence_length=5,
        dropout=0.0,
    )


def test_standard_forward_matmul_estimate_matches_manual_formula() -> None:
    task = _task()
    model = _standard_model()
    tokens = task.sequence_length
    hidden = model.d_model
    per_token_layer = 8 * hidden * hidden + 4 * hidden * model.ffn_dim + 4 * tokens * hidden
    expected = tokens * model.n_layers * per_token_layer + 2 * tokens * hidden * task.num_symbols

    assert effective_layer_applications(model) == 2
    assert estimate_forward_matmul_flops(task, model) == expected


def test_loop_and_gate_accounting_adds_the_expected_matmul_work() -> None:
    task = _task()
    hidden = 8
    tokens = task.sequence_length
    standard = _standard_model()
    direct = ModelConfig(
        name="looped-transformer",
        d_model=hidden,
        n_heads=2,
        n_layers=4,
        ffn_dim=16,
        max_sequence_length=5,
        dropout=0.0,
        shared_layer_start=1,
        shared_layer_count=2,
        num_loops=3,
        update="direct",
    )
    gated = replace(direct, update="gated")

    assert effective_layer_applications(direct) == 8
    assert effective_layer_applications(standard) == 2
    gate_difference = tokens * direct.num_loops * (4 * hidden * hidden + 2 * hidden)
    assert (
        estimate_forward_matmul_flops(task, gated) - estimate_forward_matmul_flops(task, direct)
        == gate_difference
    )


def test_comparison_configs_match_depth_parameters_and_compute_budgets() -> None:
    root = Path(__file__).resolve().parents[1]
    baseline = load_experiment_config(root / "configs/experiments/e0-baseline.yaml")
    direct = load_experiment_config(root / "configs/experiments/e1-direct-loop.yaml")
    gated = load_experiment_config(root / "configs/experiments/e1-gated-loop.yaml")
    unrolled = load_experiment_config(root / "configs/experiments/e2-unrolled-loop2.yaml")
    budget_direct = load_experiment_config(
        root / "configs/experiments/e3-baseline-budget-direct.yaml"
    )
    budget_gated = load_experiment_config(
        root / "configs/experiments/e3-baseline-budget-gated.yaml"
    )

    assert effective_layer_applications(unrolled.model) == 6
    assert effective_layer_applications(direct.model) == 6
    assert estimate_forward_matmul_flops(unrolled.task, unrolled.model) == (
        estimate_forward_matmul_flops(direct.task, direct.model)
    )
    assert unrolled.training.max_steps == direct.training.max_steps

    assert budget_direct.training.max_steps == steps_for_equal_compute(direct, budget_direct)
    assert budget_gated.training.max_steps == steps_for_equal_compute(gated, budget_gated)
    for reference, candidate in (
        (direct, budget_direct),
        (gated, budget_gated),
    ):
        reference_flops = planned_training_forward_flops(reference)
        candidate_flops = planned_training_forward_flops(candidate)
        assert abs(candidate_flops - reference_flops) / reference_flops < 0.001

    def parameter_count(config: ExperimentConfig) -> int:
        return build_model(
            config.model,
            input_vocab_size=config.task.input_vocab_size,
            output_size=config.task.num_symbols,
        ).parameter_count()

    assert parameter_count(baseline) == parameter_count(direct)
    assert parameter_count(unrolled) > parameter_count(direct)
    assert parameter_count(gated) > parameter_count(direct)


def test_loop_count_ablation_configs_hold_parameters_fixed_and_scale_depth() -> None:
    root = Path(__file__).resolve().parents[1]
    baseline = load_experiment_config(root / "configs/experiments/e0-baseline.yaml")
    direct_loop1 = load_experiment_config(root / "configs/experiments/e4-direct-loop1.yaml")
    direct_loop4 = load_experiment_config(root / "configs/experiments/e4-direct-loop4.yaml")
    gated_loop1 = load_experiment_config(root / "configs/experiments/e4-gated-loop1.yaml")
    gated_loop4 = load_experiment_config(root / "configs/experiments/e4-gated-loop4.yaml")
    direct_loop2 = load_experiment_config(root / "configs/experiments/e1-direct-loop.yaml")
    gated_loop2 = load_experiment_config(root / "configs/experiments/e1-gated-loop.yaml")

    assert [
        effective_layer_applications(config.model)
        for config in (
            direct_loop1,
            direct_loop2,
            direct_loop4,
        )
    ] == [4, 6, 10]
    assert [
        effective_layer_applications(config.model)
        for config in (
            gated_loop1,
            gated_loop2,
            gated_loop4,
        )
    ] == [4, 6, 10]
    assert estimate_forward_matmul_flops(direct_loop1.task, direct_loop1.model) == (
        estimate_forward_matmul_flops(baseline.task, baseline.model)
    )
    direct_flops = [
        planned_training_forward_flops(config)
        for config in (direct_loop1, direct_loop2, direct_loop4)
    ]
    gated_flops = [
        planned_training_forward_flops(config) for config in (gated_loop1, gated_loop2, gated_loop4)
    ]
    assert direct_flops[0] < direct_flops[1] < direct_flops[2]
    assert gated_flops[0] < gated_flops[1] < gated_flops[2]

    def parameter_count(config: ExperimentConfig) -> int:
        return build_model(
            config.model,
            input_vocab_size=config.task.input_vocab_size,
            output_size=config.task.num_symbols,
        ).parameter_count()

    assert (
        parameter_count(direct_loop1) == parameter_count(direct_loop4) == parameter_count(baseline)
    )
    assert (
        parameter_count(gated_loop1) == parameter_count(gated_loop4) == parameter_count(gated_loop2)
    )
