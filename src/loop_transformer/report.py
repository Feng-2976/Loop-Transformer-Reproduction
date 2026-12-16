"""Generate compact result tables and comparison figures from ignored run artifacts."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from loop_transformer.analyze import (
    EXPERIMENT_ORDER,
    describe_values,
    load_seed_metrics,
    summarize_run_root,
)

DIAGNOSTIC_EXPERIMENTS = (
    "e0-baseline",
    "e1-direct-loop",
    "e1-gated-loop",
)

EXPERIMENT_LABELS = {
    "e0-baseline": "Baseline 4L",
    "e4-direct-loop1": "Direct loop x1",
    "e1-direct-loop": "Direct loop x2",
    "e4-direct-loop4": "Direct loop x4",
    "e4-gated-loop1": "Gated loop x1",
    "e1-gated-loop": "Gated loop x2",
    "e4-gated-loop4": "Gated loop x4",
    "e2-unrolled-loop2": "Unrolled 6L",
    "e3-baseline-budget-direct": "Budget baseline (direct)",
    "e3-baseline-budget-gated": "Budget baseline (gated)",
}

EXPERIMENT_COLORS = {
    "e0-baseline": "#4C72B0",
    "e4-direct-loop1": "#E8A36B",
    "e1-direct-loop": "#DD8452",
    "e4-direct-loop4": "#A84E29",
    "e4-gated-loop1": "#8ACB99",
    "e1-gated-loop": "#55A868",
    "e4-gated-loop4": "#2E7D4B",
    "e2-unrolled-loop2": "#8172B3",
    "e3-baseline-budget-direct": "#937860",
    "e3-baseline-budget-gated": "#DA8BC3",
}

COMPARISON_LABELS = {
    ("e4-direct-loop1", "e0-baseline"): "Direct x1 - baseline",
    ("e1-direct-loop", "e4-direct-loop1"): "Direct x2 - direct x1",
    ("e4-direct-loop4", "e1-direct-loop"): "Direct x4 - direct x2",
    ("e4-gated-loop1", "e4-direct-loop1"): "Gated x1 - direct x1",
    ("e1-gated-loop", "e4-gated-loop1"): "Gated x2 - gated x1",
    ("e1-gated-loop", "e1-direct-loop"): "Gated x2 - direct x2",
    ("e4-gated-loop4", "e1-gated-loop"): "Gated x4 - gated x2",
    ("e4-gated-loop4", "e4-direct-loop4"): "Gated x4 - direct x4",
    ("e2-unrolled-loop2", "e1-direct-loop"): "Unrolled 6L - direct x2",
    ("e3-baseline-budget-direct", "e1-direct-loop"): "Budget baseline - direct x2",
    ("e3-baseline-budget-gated", "e1-gated-loop"): "Budget baseline - gated x2",
}


def _aggregate_loops(
    reports: list[dict[str, Any]],
    split: str,
) -> list[dict[str, Any]]:
    traces = [
        report[split]["loop_diagnostics"]
        for report in reports
        if "loop_diagnostics" in report.get(split, {})
    ]
    traces = [trace for trace in traces if trace]
    if not traces:
        return []
    loop_count = min(len(trace) for trace in traces)
    aggregated: list[dict[str, Any]] = []
    for index in range(loop_count):
        keys = [
            key
            for key in traces[0][index]
            if key != "loop" and all(key in trace[index] for trace in traces)
        ]
        aggregated.append(
            {
                "loop": int(traces[0][index]["loop"]),
                "seed_count": len(traces),
                "metrics": {
                    key: describe_values(float(trace[index][key]) for trace in traces)
                    for key in keys
                },
            }
        )
    return aggregated


def summarize_diagnostics(
    diagnostics_directory: str | Path,
) -> dict[str, Any]:
    root = Path(diagnostics_directory)
    experiments: dict[str, Any] = {}
    for experiment_id in DIAGNOSTIC_EXPERIMENTS:
        directory = root / experiment_id
        if not (directory / "summary.json").is_file():
            continue
        seed_metrics = load_seed_metrics(directory)
        reports = [seed_metrics[seed] for seed in sorted(seed_metrics)]
        step_reports = [
            report["step_diagnostics"] for report in reports if "step_diagnostics" in report
        ]
        if not step_reports:
            continue
        spike_counts = [int(step["loss_spikes"]["count"]) for step in step_reports]
        grad_means = []
        grad_maxima = []
        per_seed = []
        for report, step in zip(reports, step_reports, strict=True):
            finite_grads = [
                float(value) for value in step["grad_norms"] if math.isfinite(float(value))
            ]
            grad_mean = float(step["grad_norm_summary"]["mean"])
            grad_max = max(finite_grads)
            grad_means.append(grad_mean)
            grad_maxima.append(grad_max)
            per_seed.append(
                {
                    "seed": int(report["seed"]),
                    "loss_spikes": int(step["loss_spikes"]["count"]),
                    "loss_spike_steps": [int(value) for value in step["loss_spikes"]["steps"]],
                    "grad_norm_mean": grad_mean,
                    "grad_norm_max": grad_max,
                    "nonfinite_loss_count": int(step["nonfinite_loss_count"]),
                    "nonfinite_grad_norm_count": int(step["nonfinite_grad_norm_count"]),
                }
            )
        experiments[experiment_id] = {
            "seeds": sorted(seed_metrics),
            "per_seed": per_seed,
            "loss_spikes": describe_values(spike_counts),
            "total_loss_spikes": sum(spike_counts),
            "grad_norm_mean_across_seeds": describe_values(grad_means),
            "grad_norm_max_across_seeds": describe_values(grad_maxima),
            "nonfinite_losses": sum(item["nonfinite_loss_count"] for item in per_seed),
            "nonfinite_grad_norms": sum(item["nonfinite_grad_norm_count"] for item in per_seed),
            "test_loops": _aggregate_loops(reports, "test"),
            "final_validation_loops": _aggregate_loops(reports, "validation"),
        }
    return {
        "source": str(diagnostics_directory).replace("\\", "/"),
        "experiments": experiments,
    }


def _rolling_mean(values: list[float], window: int) -> list[float]:
    if len(values) < window:
        return values
    running = 0.0
    output = []
    for index, value in enumerate(values):
        running += value
        if index >= window:
            running -= values[index - window]
        if index >= window - 1:
            output.append(running / window)
    return output


def _save_figure(plt: Any, figure: Any, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _seed_offsets(count: int) -> list[float]:
    if count <= 1:
        return [0.0]
    return [0.28 * (index - (count - 1) / 2) for index in range(count)]


def _plot_test_accuracy(plt: Any, summary: dict[str, Any], output_directory: Path) -> None:
    experiment_ids = [
        experiment_id
        for experiment_id in EXPERIMENT_ORDER
        if experiment_id in summary["experiments"]
    ]
    means = [
        summary["experiments"][experiment_id]["metrics"]["test_accuracy"]["mean"] * 100
        for experiment_id in experiment_ids
    ]
    deviations = [
        summary["experiments"][experiment_id]["metrics"]["test_accuracy"]["std"] * 100
        for experiment_id in experiment_ids
    ]
    positions = list(range(len(experiment_ids)))
    figure_height = max(4.8, 0.42 * len(experiment_ids) + 1.8)
    figure, axis = plt.subplots(figsize=(9.5, figure_height))
    colors = [EXPERIMENT_COLORS[experiment_id] for experiment_id in experiment_ids]
    axis.barh(positions, means, color=colors, alpha=0.82, height=0.62)
    axis.errorbar(means, positions, xerr=deviations, fmt="none", ecolor="#222222", capsize=4)
    for position, experiment_id in zip(positions, experiment_ids, strict=True):
        values = summary["experiments"][experiment_id]["metrics"]["test_accuracy"]["values"]
        offsets = _seed_offsets(len(values))
        axis.scatter(
            [value * 100 for value in values],
            [position + offset for offset in offsets],
            color="#111111",
            s=24,
            zorder=3,
        )
    axis.set_yticks(
        positions, [EXPERIMENT_LABELS[experiment_id] for experiment_id in experiment_ids]
    )
    axis.invert_yaxis()
    axis.set_xlabel("Test accuracy (%)")
    axis.set_title("Test accuracy across experiments (mean ± sample SD, dots = seeds)")
    axis.grid(axis="x", alpha=0.25)
    axis.set_xlim(0, min(100, max(means) + max(deviations) + 12))
    _save_figure(plt, figure, output_directory / "test-accuracy.png")


def _plot_paired_differences(plt: Any, summary: dict[str, Any], output_directory: Path) -> None:
    metrics = (
        ("test_accuracy", "Test accuracy difference (percentage points)"),
        ("test_four_step_accuracy", "4-step test accuracy difference (percentage points)"),
    )
    pairs = []
    for entry in summary["paired"]:
        pair = (entry["left"], entry["right"])
        if pair not in pairs:
            pairs.append(pair)
    figure_height = max(4.8, 0.45 * len(pairs) + 2.0)
    figure, axes = plt.subplots(1, 2, figsize=(11.5, figure_height), sharey=True)
    positions = list(range(len(pairs)))
    for axis, (metric, title) in zip(axes, metrics, strict=True):
        means = []
        deviations = []
        for position, (left, right) in zip(positions, pairs, strict=True):
            entry = next(
                item
                for item in summary["paired"]
                if item["left"] == left and item["right"] == right and item["metric"] == metric
            )
            means.append(entry["mean"] * 100)
            deviations.append(entry["std"] * 100)
            values = [value * 100 for value in entry["values"]]
            offsets = _seed_offsets(len(values))
            axis.scatter(
                values,
                [position + offset for offset in offsets],
                color="#222222",
                s=24,
                zorder=3,
            )
        axis.errorbar(
            means,
            positions,
            xerr=deviations,
            fmt="o",
            color="#4C72B0",
            ecolor="#4C72B0",
            capsize=4,
        )
        axis.axvline(0.0, color="#777777", linestyle="--", linewidth=1)
        axis.set_title(title, fontsize=10)
        axis.grid(axis="x", alpha=0.25)
        axis.set_xlabel("Left model minus right model (percentage points)")
    axes[0].set_yticks(positions, [COMPARISON_LABELS[pair] for pair in pairs])
    axes[0].invert_yaxis()
    figure.suptitle("Paired seed-level differences (mean ± sample SD, dots = paired seeds)")
    _save_figure(plt, figure, output_directory / "paired-differences.png")


def _plot_training_loss(
    plt: Any,
    diagnostics_directory: Path,
    output_directory: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(9.5, 4.8))
    window = 50
    for experiment_id in DIAGNOSTIC_EXPERIMENTS:
        directory = diagnostics_directory / experiment_id
        if not (directory / "summary.json").is_file():
            continue
        seed_metrics = load_seed_metrics(directory)
        curves = [
            _rolling_mean(seed_metrics[seed]["step_diagnostics"]["step_losses"], window)
            for seed in sorted(seed_metrics)
            if "step_diagnostics" in seed_metrics[seed]
        ]
        if not curves:
            continue
        import numpy as np

        matrix = np.asarray(curves, dtype=float)
        x_values = np.arange(window, window + matrix.shape[1])
        mean = matrix.mean(axis=0)
        std = matrix.std(axis=0, ddof=1) if matrix.shape[0] > 1 else np.zeros_like(mean)
        color = EXPERIMENT_COLORS[experiment_id]
        axis.plot(x_values, mean, label=EXPERIMENT_LABELS[experiment_id], color=color)
        axis.fill_between(x_values, mean - std, mean + std, color=color, alpha=0.16)
    axis.set_xlabel("Optimization step")
    axis.set_ylabel(f"Training loss ({window}-step moving average)")
    axis.set_title("Training-loss trajectories (mean ± sample SD across three seeds)")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    _save_figure(plt, figure, output_directory / "training-loss.png")


def _plot_loop_diagnostics(
    plt: Any,
    diagnostics: dict[str, Any],
    output_directory: Path,
) -> None:
    looped_ids = [
        experiment_id
        for experiment_id in ("e1-direct-loop", "e1-gated-loop")
        if diagnostics["experiments"].get(experiment_id, {}).get("test_loops")
    ]
    if not looped_ids:
        return
    panels = (
        ("effective_update_ratio", "Effective update ratio\n||h_k - h_(k-1)|| / ||u_k - h_(k-1)||"),
        ("update_to_hidden_ratio", "Update-to-hidden ratio\n||h_k - h_(k-1)|| / ||h_(k-1)||"),
        ("candidate_change_norm", "Candidate change norm\nmean token L2 of ||u_k - h_(k-1)||"),
    )
    figure, axes = plt.subplots(1, 3, figsize=(12.5, 4.2))
    for axis, (metric, title) in zip(axes, panels, strict=True):
        for experiment_id in looped_ids:
            loops = diagnostics["experiments"][experiment_id]["test_loops"]
            positions = [entry["loop"] for entry in loops]
            means = [entry["metrics"][metric]["mean"] for entry in loops]
            deviations = [entry["metrics"][metric]["std"] for entry in loops]
            color = EXPERIMENT_COLORS[experiment_id]
            axis.errorbar(
                positions,
                means,
                yerr=deviations,
                fmt="o-",
                capsize=4,
                color=color,
                label=EXPERIMENT_LABELS[experiment_id],
            )
        axis.set_xticks([1, 2])
        axis.set_title(title, fontsize=9.5)
        axis.grid(alpha=0.25)
    axes[0].legend(frameon=False)
    figure.suptitle("Per-loop test diagnostics (mean ± sample SD across three seeds)")
    _save_figure(plt, figure, output_directory / "loop-diagnostics.png")


def _plot_gate_diagnostics(
    plt: Any,
    diagnostics: dict[str, Any],
    output_directory: Path,
) -> None:
    gated = diagnostics["experiments"].get("e1-gated-loop")
    if not gated or not gated.get("test_loops"):
        return
    loops = gated["test_loops"]
    positions = [entry["loop"] for entry in loops]
    figure, axes = plt.subplots(1, 2, figsize=(10.0, 4.2))
    for axis, (metric, title, ylim) in zip(
        axes,
        (
            ("gate_mean", "Mean scalar gate", (0.0, 1.0)),
            ("gate_saturation_ratio", "Gate saturation ratio (g < 0.05 or g > 0.95)", (0.0, 1.0)),
        ),
        strict=True,
    ):
        means = [entry["metrics"][metric]["mean"] for entry in loops]
        deviations = [entry["metrics"][metric]["std"] for entry in loops]
        axis.bar(positions, means, color="#55A868", alpha=0.75, width=0.55)
        axis.errorbar(positions, means, yerr=deviations, fmt="none", ecolor="#222222", capsize=4)
        for index, entry in enumerate(loops):
            values = entry["metrics"][metric]["values"]
            offsets = [0.5 * offset for offset in _seed_offsets(len(values))]
            axis.scatter(
                [positions[index] + offset for offset in offsets],
                values,
                color="#111111",
                s=22,
                zorder=3,
            )
        axis.set_xticks(positions, [f"Loop {loop}" for loop in positions])
        axis.set_ylim(*ylim)
        axis.set_title(title, fontsize=10)
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("Gated-loop test diagnostics (mean ± sample SD, dots = seeds)")
    _save_figure(plt, figure, output_directory / "gate-diagnostics.png")


def generate_plots(
    summary: dict[str, Any],
    diagnostics: dict[str, Any],
    diagnostics_directory: str | Path,
    output_directory: str | Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)
    diagnostics_path = Path(diagnostics_directory)
    _plot_test_accuracy(plt, summary, output_path)
    _plot_paired_differences(plt, summary, output_path)
    _plot_training_loss(plt, diagnostics_path, output_path)
    _plot_loop_diagnostics(plt, diagnostics, output_path)
    _plot_gate_diagnostics(plt, diagnostics, output_path)


def _format_mean_std(summary: dict[str, Any], scale: float = 1.0, digits: int = 2) -> str:
    return f"{summary['mean'] * scale:.{digits}f} ± {summary['std'] * scale:.{digits}f}"


def render_markdown(summary: dict[str, Any], diagnostics: dict[str, Any]) -> str:
    lines = [
        "# 实验汇总与图表",
        "",
        "本目录由 `python -m loop_transformer.report` 从忽略目录中的原始运行自动生成；"
        "请勿手工修改数值。均值与波动均按三个预选随机种子的样本统计量计算。",
        "",
        "![测试准确率](test-accuracy.png)",
        "",
        "## 测试准确率",
        "",
        "| 实验 | 参数 | 测试准确率（%） | 4 步测试准确率（%） |",
        "| --- | ---: | ---: | ---: |",
    ]
    for experiment_id in EXPERIMENT_ORDER:
        if experiment_id not in summary["experiments"]:
            continue
        experiment = summary["experiments"][experiment_id]
        accuracy = experiment["metrics"]["test_accuracy"]
        four_step = experiment["metrics"]["test_four_step_accuracy"]
        lines.append(
            f"| `{experiment_id}` | {experiment['parameters']:,} | "
            f"{_format_mean_std(accuracy, scale=100.0)} | "
            f"{_format_mean_std(four_step, scale=100.0)} |"
        )
    lines.extend(
        [
            "",
            "![配对差异](paired-differences.png)",
            "",
            "## 配对种子差异",
            "",
            "差值为左侧实验减右侧实验，单位为百分点。`p` 为对三个配对差异做全部 "
            "`2^3 = 8` 种符号翻转的双侧精确检验；三个种子时最小可能值为 0.25，"
            "仅用于说明小样本证据有限，不等同于总体显著。",
            "",
            "| 对照 | 指标 | 平均差 ± 标准差 | 种子范围 | 精确 p |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    metric_labels = {
        "test_accuracy": "测试准确率",
        "test_four_step_accuracy": "4 步测试准确率",
        "test_loss": "测试损失",
    }
    for entry in summary["paired"]:
        pair = (entry["left"], entry["right"])
        scale = 1.0 if entry["metric"] == "test_loss" else 100.0
        unit = "" if entry["metric"] == "test_loss" else "%"
        lines.append(
            f"| {COMPARISON_LABELS[pair]} | {metric_labels[entry['metric']]} | "
            f"{entry['mean'] * scale:+.3f} ± {entry['std'] * scale:.3f}{unit} | "
            f"[{entry['min'] * scale:+.3f}, {entry['max'] * scale:+.3f}]{unit} | "
            f"{entry['exact_sign_flip_p_two_sided']:.3f} |"
        )
    lines.extend(
        [
            "",
            "![训练损失轨迹](training-loss.png)",
            "",
            "## 诊断复验：训练稳定性",
            "",
            "损失尖峰规则在诊断前固定：训练损失高于前 50 步滚动中位数加 "
            "`max(4 × 1.4826 × MAD, 0.1)`，前 20 步为预热期。梯度范数为裁剪前全局 L2 范数。",
            "",
            "| 实验 | 损失尖峰总数 | 每种子尖峰数均值 ± 标准差 "
            "| 每种子平均梯度范数 | 非有限损失/梯度 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for experiment_id in DIAGNOSTIC_EXPERIMENTS:
        if experiment_id not in diagnostics["experiments"]:
            continue
        experiment = diagnostics["experiments"][experiment_id]
        nonfinite = experiment["nonfinite_losses"] + experiment["nonfinite_grad_norms"]
        lines.append(
            f"| `{experiment_id}` | {int(experiment['total_loss_spikes'])} | "
            f"{experiment['loss_spikes']['mean']:.2f} ± {experiment['loss_spikes']['std']:.2f} | "
            f"{experiment['grad_norm_mean_across_seeds']['mean']:.3f} ± "
            f"{experiment['grad_norm_mean_across_seeds']['std']:.3f} | {nonfinite} |"
        )
    lines.extend(
        [
            "",
            "![逐轮诊断](loop-diagnostics.png)",
            "",
            "## 诊断复验：逐轮状态与门控",
            "",
            "以下为测试集每个 token 的均值在三个种子间的均值 ± 样本标准差。"
            "`u_k` 为第 k 轮候选状态，`h_k` 为写回后的状态；有效更新比为 "
            "`||h_k - h_(k-1)|| / ||u_k - h_(k-1)||`，直接写回的理论值为 1。",
            "",
            "| 实验 | 轮次 | 门控均值 | 门控饱和比例（%） "
            "| 候选变化范数 | 有效更新范数 | 有效更新比 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for experiment_id in ("e1-direct-loop", "e1-gated-loop"):
        experiment = diagnostics["experiments"].get(experiment_id)
        if not experiment:
            continue
        for entry in experiment["test_loops"]:
            metrics = entry["metrics"]
            gate_mean = (
                f"{metrics['gate_mean']['mean']:.3f} ± {metrics['gate_mean']['std']:.3f}"
                if "gate_mean" in metrics
                else "不适用"
            )
            saturation = (
                f"{metrics['gate_saturation_ratio']['mean'] * 100:.2f} ± "
                f"{metrics['gate_saturation_ratio']['std'] * 100:.2f}"
                if "gate_saturation_ratio" in metrics
                else "不适用"
            )
            lines.append(
                f"| `{experiment_id}` | {entry['loop']} | {gate_mean} | {saturation} | "
                f"{metrics['candidate_change_norm']['mean']:.4f} ± "
                f"{metrics['candidate_change_norm']['std']:.4f} | "
                f"{metrics['effective_update_norm']['mean']:.4f} ± "
                f"{metrics['effective_update_norm']['std']:.4f} | "
                f"{metrics['effective_update_ratio']['mean']:.3f} ± "
                f"{metrics['effective_update_ratio']['std']:.3f} |"
            )
    lines.extend(
        [
            "",
            "![门控诊断](gate-diagnostics.png)",
            "",
            "门控诊断仅适用于 `e1-gated-loop`；饱和定义为 `g < 0.05` 或 `g > 0.95`。"
            "这些描述性诊断不改变正式任务指标，也不把相关性写成因果结论。",
            "",
        ]
    )
    return "\n".join(lines)


def generate_report(
    runs_directory: str | Path = "outputs/runs",
    diagnostics_directory: str | Path = "outputs/diagnostics",
    output_directory: str | Path = "experiments/results",
    include_plots: bool = True,
) -> dict[str, Any]:
    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)
    summary = summarize_run_root(runs_directory)
    diagnostics = summarize_diagnostics(diagnostics_directory)
    (output_path / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (output_path / "diagnostics-summary.json").write_text(
        json.dumps(diagnostics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (output_path / "README.md").write_text(
        render_markdown(summary, diagnostics),
        encoding="utf-8",
        newline="\n",
    )
    if include_plots:
        generate_plots(summary, diagnostics, diagnostics_directory, output_path)
    return {"summary": summary, "diagnostics": diagnostics}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate result summary tables and figures.")
    parser.add_argument("--runs-dir", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--diagnostics-dir", type=Path, default=Path("outputs/diagnostics"))
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/results"))
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)

    generate_report(
        args.runs_dir,
        args.diagnostics_dir,
        args.output_dir,
        include_plots=not args.no_plots,
    )
    print(f"Wrote report to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
