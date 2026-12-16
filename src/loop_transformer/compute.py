"""Analytical matmul FLOP estimates for matching training budgets."""

import argparse
import json
from pathlib import Path

from loop_transformer.config import (
    ExperimentConfig,
    ModelConfig,
    TaskConfig,
    load_experiment_config,
)


def effective_layer_applications(model: ModelConfig) -> int:
    """Count Transformer blocks applied per sequence before matrix-multiply accounting."""

    if model.name == "standard-transformer":
        return model.n_layers
    return model.n_layers + (model.num_loops - 1) * model.shared_layer_count


def estimate_forward_matmul_flops(task: TaskConfig, model: ModelConfig) -> int:
    """Estimate forward matrix-multiply FLOPs for one sequence.

    The estimate counts attention projections, QK/AV products, feed-forward
    projections, the output projection over all sequence positions, and the
    gated-update MLP when present. Norms, activations, softmax, residuals, and
    backward multiplication are omitted; they affect all matched models in the
    same direction and are kept out of the relative budget calculation.
    """

    tokens = task.sequence_length
    hidden = model.d_model
    per_token_layer = 8 * hidden * hidden + 4 * hidden * model.ffn_dim + 4 * tokens * hidden
    flops = tokens * effective_layer_applications(model) * per_token_layer
    flops += 2 * tokens * hidden * task.num_symbols
    if model.name == "looped-transformer" and model.update == "gated":
        per_token_gate = 4 * hidden * hidden + 2 * hidden
        flops += tokens * model.num_loops * per_token_gate
    return flops


def estimated_optimization_step_flops(config: ExperimentConfig) -> int:
    return estimate_forward_matmul_flops(config.task, config.model) * config.training.batch_size


def planned_training_forward_flops(config: ExperimentConfig) -> int:
    return (
        estimated_optimization_step_flops(config)
        * config.training.max_steps
        * len(config.training.seeds)
    )


def steps_for_equal_compute(
    reference: ExperimentConfig,
    candidate: ExperimentConfig,
) -> int:
    """Return candidate optimization steps matching the reference planned budget."""

    reference_flops = estimated_optimization_step_flops(reference) * reference.training.max_steps
    candidate_step_flops = estimated_optimization_step_flops(candidate)
    return max(1, round(reference_flops / candidate_step_flops))


def summarize_config(config: ExperimentConfig) -> dict[str, int | str]:
    return {
        "experiment_id": config.experiment_id,
        "effective_layer_applications": effective_layer_applications(config.model),
        "forward_matmul_flops_per_sequence": estimate_forward_matmul_flops(
            config.task,
            config.model,
        ),
        "forward_matmul_flops_per_optimization_step": estimated_optimization_step_flops(config),
        "planned_training_forward_matmul_flops": planned_training_forward_flops(config),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Estimate forward matmul FLOPs for a config.")
    parser.add_argument("--config", required=True, type=Path, help="Experiment YAML file.")
    args = parser.parse_args(argv)
    config = load_experiment_config(args.config)
    print(json.dumps(summarize_config(config), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
