from loop_transformer.report import (
    _rolling_mean,
    render_markdown,
    summarize_diagnostics,
)


def test_rolling_mean_matches_trailing_window() -> None:
    assert _rolling_mean([1.0, 2.0, 3.0, 4.0], 2) == [1.5, 2.5, 3.5]
    assert _rolling_mean([1.0, 2.0], 3) == [1.0, 2.0]


def test_markdown_includes_table_headings_for_empty_inputs() -> None:
    markdown = render_markdown({"experiments": {}, "paired": []}, {"experiments": {}})

    assert "# 实验汇总与图表" in markdown
    assert "## 配对种子差异" in markdown
    assert "## 诊断复验：逐轮状态与门控" in markdown


def test_summarize_diagnostics_missing_directory_returns_empty(tmp_path) -> None:
    summary = summarize_diagnostics(tmp_path)

    assert summary["experiments"] == {}
