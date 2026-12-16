"""Minimal reproducible training and evaluation entry point for the baseline."""

import argparse
import json
import math
import random
import statistics
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from loop_transformer.config import ExperimentConfig, load_experiment_config
from loop_transformer.model import LoopedTransformer, TransformerModel, build_model
from loop_transformer.tasks import (
    CompositionData,
    CompositionSplit,
    build_modular_composition,
)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def resolve_device(requested: str) -> torch.device:
    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be one of: auto, cpu, cuda")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _set_seed(seed: int) -> torch.Generator:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return generator


def evaluate_model(
    model: TransformerModel,
    split: CompositionSplit,
    device: torch.device,
    batch_size: int = 512,
    collect_diagnostics: bool = False,
) -> dict[str, Any]:
    model.eval()
    total_examples = 0
    total_loss = 0.0
    total_correct = 0
    by_steps: dict[int, dict[str, float | int]] = {}
    collected_loop_diagnostics: list[list[dict[str, float | int]]] = []

    with torch.inference_mode():
        for start in range(0, split.input_ids.shape[0], batch_size):
            end = min(start + batch_size, split.input_ids.shape[0])
            inputs = split.input_ids[start:end].to(device)
            targets = split.targets[start:end].to(device)
            steps = split.steps[start:end]

            if collect_diagnostics and isinstance(model, LoopedTransformer):
                all_logits, batch_loop_diagnostics = model.forward_with_diagnostics(inputs)
                logits = all_logits[:, -1, :]
                collected_loop_diagnostics.append(batch_loop_diagnostics)
            else:
                logits = model(inputs)[:, -1, :]
            losses = F.cross_entropy(logits, targets, reduction="none")
            predictions = logits.argmax(dim=-1)
            losses_cpu = losses.cpu()
            predictions_cpu = predictions.cpu()
            targets_cpu = targets.cpu()

            total_examples += targets.shape[0]
            total_loss += float(losses_cpu.sum())
            total_correct += int((predictions_cpu == targets_cpu).sum())

            for step in sorted(int(value) for value in torch.unique(steps)):
                mask = steps == step
                stats = by_steps.setdefault(step, {"examples": 0, "loss_sum": 0.0, "correct": 0})
                stats["examples"] = int(stats["examples"]) + int(mask.sum())
                stats["loss_sum"] = float(stats["loss_sum"]) + float(losses_cpu[mask].sum())
                stats["correct"] = int(stats["correct"]) + int(
                    (predictions_cpu[mask] == targets_cpu[mask]).sum()
                )

    step_metrics = {}
    for step, stats in sorted(by_steps.items()):
        examples = int(stats["examples"])
        step_metrics[str(step)] = {
            "examples": examples,
            "loss": float(stats["loss_sum"]) / examples,
            "accuracy": int(stats["correct"]) / examples,
        }

    metrics = {
        "examples": total_examples,
        "loss": total_loss / total_examples,
        "accuracy": total_correct / total_examples,
        "by_steps": step_metrics,
    }
    if collected_loop_diagnostics:
        metrics["loop_diagnostics"] = _average_loop_diagnostics(collected_loop_diagnostics)
    return metrics


def _average_loop_diagnostics(
    batches: list[list[dict[str, float | int]]],
) -> list[dict[str, float | int]]:
    if not batches or not batches[0]:
        return []
    averaged: list[dict[str, float | int]] = []
    for loop_index in range(len(batches[0])):
        keys = [
            key
            for key in batches[0][loop_index]
            if key != "loop" and all(key in batch[loop_index] for batch in batches)
        ]
        summary: dict[str, float | int] = {"loop": int(batches[0][loop_index]["loop"])}
        for key in keys:
            values = [float(batch[loop_index][key]) for batch in batches]
            summary[key] = math.fsum(values) / len(values)
        averaged.append(summary)
    return averaged


def _summarize_loss_spikes(
    losses: list[float],
    warmup_steps: int = 20,
    window_steps: int = 50,
    sigma_multiplier: float = 4.0,
    minimum_margin: float = 0.1,
) -> dict[str, Any]:
    spike_steps: list[int] = []
    for index, loss in enumerate(losses):
        if index < warmup_steps:
            continue
        history = losses[max(0, index - window_steps) : index]
        median = statistics.median(history)
        mad = statistics.median([abs(value - median) for value in history])
        margin = max(sigma_multiplier * 1.4826 * mad, minimum_margin)
        if loss > median + margin:
            spike_steps.append(index + 1)
    return {
        "rule": (
            "loss > trailing median + max(4 * 1.4826 * MAD, 0.1); "
            f"warmup={warmup_steps}, window={window_steps}"
        ),
        "count": len(spike_steps),
        "steps": spike_steps,
    }


def _train_one_seed(
    config: ExperimentConfig,
    seed: int,
    data: CompositionData,
    device: torch.device,
    collect_diagnostics: bool = False,
) -> dict[str, Any]:
    generator = _set_seed(seed)
    model = build_model(
        config.model,
        input_vocab_size=config.task.input_vocab_size,
        output_size=config.task.num_symbols,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    start_time = time.perf_counter()
    initial_validation = evaluate_model(
        model,
        data.validation,
        device,
        collect_diagnostics=collect_diagnostics,
    )
    history: list[dict[str, Any]] = [
        {
            "step": 0,
            "train_loss": None,
            "mean_grad_norm": None,
            "validation": initial_validation,
        }
    ]
    interval_loss = 0.0
    interval_grad_norm = 0.0
    interval_batches = 0
    step_losses: list[float] = []
    step_grad_norms: list[float] = []
    nonfinite_loss_count = 0

    for step in range(1, config.training.max_steps + 1):
        model.train()
        indices = torch.randint(
            0,
            data.train.input_ids.shape[0],
            (config.training.batch_size,),
            generator=generator,
        )
        inputs = data.train.input_ids[indices].to(device)
        targets = data.train.targets[indices].to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)[:, -1, :]
        loss = F.cross_entropy(logits, targets)
        if not torch.isfinite(loss):
            nonfinite_loss_count += 1
            raise FloatingPointError(
                f"non-finite loss for experiment {config.experiment_id}, seed {seed}, step {step}"
            )
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.training.grad_clip)
        optimizer.step()

        if collect_diagnostics:
            step_losses.append(float(loss.detach()))
            step_grad_norms.append(float(grad_norm.detach()))

        interval_loss += float(loss.detach())
        interval_grad_norm += float(grad_norm.detach())
        interval_batches += 1

        should_evaluate = step % config.training.eval_interval == 0 or step == (
            config.training.max_steps
        )
        if should_evaluate:
            validation = evaluate_model(
                model,
                data.validation,
                device,
                collect_diagnostics=collect_diagnostics,
            )
            history.append(
                {
                    "step": step,
                    "train_loss": interval_loss / interval_batches,
                    "mean_grad_norm": interval_grad_norm / interval_batches,
                    "validation": validation,
                }
            )
            interval_loss = 0.0
            interval_grad_norm = 0.0
            interval_batches = 0

    test_metrics = evaluate_model(
        model,
        data.test,
        device,
        collect_diagnostics=collect_diagnostics,
    )
    elapsed_seconds = time.perf_counter() - start_time
    peak_memory = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None

    report = {
        "experiment_id": config.experiment_id,
        "seed": seed,
        "device": str(device),
        "torch_version": torch.__version__,
        "parameter_count": model.parameter_count(),
        "steps_completed": config.training.max_steps,
        "elapsed_seconds": elapsed_seconds,
        "peak_device_memory_bytes": peak_memory,
        "history": history,
        "validation": history[-1]["validation"],
        "test": test_metrics,
    }
    if collect_diagnostics:
        nonfinite_grad_norms = [value for value in step_grad_norms if not math.isfinite(value)]
        finite_grad_norms = [value for value in step_grad_norms if math.isfinite(value)]
        report["step_diagnostics"] = {
            "step_losses": step_losses,
            "grad_norms": step_grad_norms,
            "grad_norm_summary": _mean_and_std(finite_grad_norms),
            "nonfinite_loss_count": nonfinite_loss_count,
            "nonfinite_grad_norm_count": len(nonfinite_grad_norms),
            "loss_spikes": _summarize_loss_spikes(step_losses),
        }
    return report


def _mean_and_std(values: list[float]) -> dict[str, float]:
    mean = math.fsum(values) / len(values)
    if len(values) < 2:
        return {"mean": mean, "std": 0.0}
    variance = math.fsum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return {"mean": mean, "std": math.sqrt(variance)}


def _summarize_split(reports: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "loss": _mean_and_std([float(report["loss"]) for report in reports]),
        "accuracy": _mean_and_std([float(report["accuracy"]) for report in reports]),
        "by_steps": {},
    }
    steps = sorted(
        {step for report in reports for step in report["by_steps"]},
        key=int,
    )
    for step in steps:
        summary["by_steps"][step] = {
            "loss": _mean_and_std([float(report["by_steps"][step]["loss"]) for report in reports]),
            "accuracy": _mean_and_std(
                [float(report["by_steps"][step]["accuracy"]) for report in reports]
            ),
        }
    return summary


def run_experiment(
    config: ExperimentConfig,
    device: torch.device,
    output_directory: str | Path = "outputs/runs",
    collect_diagnostics: bool = False,
) -> dict[str, Any]:
    data = build_modular_composition(config.task)
    experiment_directory = Path(output_directory) / config.experiment_id
    resolved_config = {
        "experiment": asdict(config),
        "derived": {
            "input_vocab_size": config.task.input_vocab_size,
            "output_size": config.task.num_symbols,
            "sequence_length": config.task.sequence_length,
        },
    }
    if collect_diagnostics:
        resolved_config["diagnostics"] = {
            "enabled": True,
            "loop_statistics": "mean over batches of token-mean L2 norms and scalar gates",
            "gate_saturation_thresholds": [0.05, 0.95],
            "loss_spike_rule": (
                "loss > trailing median + max(4 * 1.4826 * MAD, 0.1); warmup=20, window=50"
            ),
        }
    _write_json(experiment_directory / "resolved-config.json", resolved_config)

    reports = []
    for seed in config.training.seeds:
        report = _train_one_seed(
            config,
            seed,
            data,
            device,
            collect_diagnostics=collect_diagnostics,
        )
        _write_json(experiment_directory / f"seed-{seed}" / "metrics.json", report)
        reports.append(report)

    summary = {
        "experiment_id": config.experiment_id,
        "seeds": list(config.training.seeds),
        "validation": _summarize_split([report["validation"] for report in reports]),
        "test": _summarize_split([report["test"] for report in reports]),
        "elapsed_seconds": _mean_and_std([float(report["elapsed_seconds"]) for report in reports]),
    }
    _write_json(experiment_directory / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate the baseline Transformer.")
    parser.add_argument("--config", required=True, type=Path, help="Experiment YAML file.")
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="Execution device; auto prefers CUDA when available.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Root directory for ignored run artifacts; "
            "defaults to outputs/runs or outputs/diagnostics."
        ),
    )
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="Record step-level stability and per-loop gate/state diagnostics.",
    )
    args = parser.parse_args(argv)

    config = load_experiment_config(args.config)
    device = resolve_device(args.device)
    output_directory = args.output_dir
    if output_directory is None:
        output_directory = Path("outputs/diagnostics" if args.diagnostics else "outputs/runs")
    summary = run_experiment(
        config,
        device,
        output_directory,
        collect_diagnostics=args.diagnostics,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
