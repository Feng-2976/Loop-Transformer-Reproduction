import json

from loop_transformer.analyze import EXPERIMENT_ORDER, PAIRED_COMPARISONS
from loop_transformer.report import (
    COMPARISON_LABELS,
    EXPERIMENT_COLORS,
    EXPERIMENT_LABELS,
    _rolling_mean,
    render_markdown,
    summarize_diagnostics,
)


def test_rolling_mean_matches_trailing_window() -> None:
    assert _rolling_mean([1.0, 2.0, 3.0, 4.0], 2) == [1.5, 2.5, 3.5]
    assert _rolling_mean([1.0, 2.0], 3) == [1.0, 2.0]


def test_report_has_labels_and_colors_for_every_configured_comparison() -> None:
    assert set(EXPERIMENT_ORDER) <= set(EXPERIMENT_LABELS)
    assert set(EXPERIMENT_ORDER) <= set(EXPERIMENT_COLORS)
    assert set(PAIRED_COMPARISONS) <= set(COMPARISON_LABELS)


def test_markdown_includes_table_headings_for_empty_inputs() -> None:
    markdown = render_markdown({"experiments": {}, "paired": []}, {"experiments": {}})

    assert "# 实验汇总与图表" in markdown
    assert "## 配对种子差异" in markdown
    assert "## 诊断复验：逐轮状态与门控" in markdown


def test_summarize_diagnostics_missing_directory_returns_empty(tmp_path) -> None:
    summary = summarize_diagnostics(tmp_path)

    assert summary["experiments"] == {}


def test_summarize_diagnostics_totals_spikes_and_gradients(tmp_path) -> None:
    experiment_directory = tmp_path / "e0-baseline"
    experiment_directory.mkdir()
    (experiment_directory / "summary.json").write_text("{}", encoding="utf-8")
    for seed, spikes, grad_mean in ((0, 2, 1.0), (1, 1, 3.0)):
        seed_directory = experiment_directory / f"seed-{seed}"
        seed_directory.mkdir()
        report = {
            "seed": seed,
            "parameter_count": 100,
            "steps_completed": 10,
            "test": {"accuracy": 0.5},
            "validation": {"accuracy": 0.5},
            "step_diagnostics": {
                "step_losses": [1.0] * 10,
                "grad_norms": [grad_mean, grad_mean + 1.0],
                "grad_norm_summary": {"mean": grad_mean, "std": 0.5},
                "nonfinite_loss_count": 0,
                "nonfinite_grad_norm_count": 0,
                "loss_spikes": {"count": spikes, "steps": list(range(spikes))},
            },
        }
        (seed_directory / "metrics.json").write_text(json.dumps(report), encoding="utf-8")

    summary = summarize_diagnostics(tmp_path)
    experiment = summary["experiments"]["e0-baseline"]

    assert experiment["total_loss_spikes"] == 3
    assert experiment["loss_spikes"]["mean"] == 1.5
    assert experiment["grad_norm_mean_across_seeds"]["mean"] == 2.0
    assert experiment["nonfinite_losses"] == 0
