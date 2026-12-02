"""Focused tests for NaN handling, scoring, selection, and edge cases."""

import numpy as np
import pandas as pd
import pytest

from missing_helper import (
    evaluate_methods,
    impute_dataframe,
    select_best_method,
    summarize_missingness,
)
from missing_helper.fill_nas import (
    fill_mean,
    fill_median,
    fill_mode,
    fill_time_series_lagged,
    get_method_score_summary,
    mask_observed_values,
)


def test_missingness_summary_counts_only_pandas_na():
    data = pd.DataFrame({"number": [1.0, np.nan], "label": ["?", None]})
    summary = summarize_missingness(data).set_index("column")
    assert summary.loc["number", "missing_count"] == 1
    assert summary.loc["label", "missing_count"] == 1
    assert summary.loc["label", "unique_observed"] == 1


def test_statistical_fill_values_and_preservation():
    data = pd.DataFrame({"number": [1.0, 3.0, np.nan], "label": ["b", "a", None]})
    assert fill_mean(data, "number").tolist() == [1.0, 3.0, 2.0]
    assert fill_median(data, "number").tolist() == [1.0, 3.0, 2.0]
    assert fill_mode(data, "label").tolist() == ["b", "a", "a"]
    assert data.isna().sum().sum() == 2


def test_masking_is_reproducible_and_does_not_mask_existing_na():
    data = pd.DataFrame({"x": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0]})
    first = mask_observed_values(data, "x", fraction=0.25, random_state=9)
    second = mask_observed_values(data, "x", fraction=0.25, random_state=9)
    assert first[2].equals(second[2])
    assert pd.isna(first[0].loc[2, "x"])
    assert len(first[1]) == 1


def test_evaluation_reports_mean_and_variability_not_each_repeat():
    data = pd.DataFrame({"x": [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0]})
    report = evaluate_methods(
        data, "x", mask_repeats=3, mask_fraction=0.25,
        random_state=5, all_methods=False,
    )
    assert len(report) == 1
    assert report.loc[0, "method"] == "mean"
    assert report.loc[0, "n_repeats"] == 3
    assert report.loc[0, "score_std"] >= 0
    assert report.loc[0, "score_se"] == pytest.approx(
        report.loc[0, "score_std"] / np.sqrt(3)
    )
    assert "repeat_score" not in report.columns


def test_method_score_summary_known_mean_and_single_repeat_spread():
    data = pd.DataFrame({"x": [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]})
    summary = get_method_score_summary(
        data, "x", "median", fill_median, mask_repeats=1,
        mask_fraction=0.3, random_state=0,
    )
    assert summary["score"] >= 0
    assert summary["score_std"] == 0
    assert summary["score_se"] == 0
    assert summary["n_repeats"] == 1


def test_selection_uses_lowest_numeric_rmse():
    data = pd.DataFrame({"x": [1.0, 2.0, 3.0, np.nan]})
    scores = pd.DataFrame({
        "column": ["x", "x"], "method": ["mean", "median"],
        "score": [2.0, 1.0], "metric": ["rmse", "rmse"],
    })
    recommendation = select_best_method(data, "x", score_table=scores)
    assert recommendation.loc[0, "method"] == "median"
    assert recommendation.loc[0, "score"] == 1.0


def test_impute_dataframe_default_return_and_optional_report():
    data = pd.DataFrame({"x": [1.0, 3.0, np.nan, 9.0]})
    filled = impute_dataframe(data, columns="x", method="median")
    assert isinstance(filled, pd.DataFrame)
    assert filled.loc[2, "x"] == 3.0
    filled, report = impute_dataframe(
        data, columns="x", method="median", return_report=True,
    )
    assert isinstance(report, pd.DataFrame)
    assert report.loc[0, "method"] == "median"
    assert report.loc[0, "selected"]


def test_all_missing_column_is_reported_without_fabricating_a_value():
    data = pd.DataFrame({"x": [np.nan, np.nan]})
    filled, report = impute_dataframe(data, return_report=True)
    assert filled["x"].isna().all()
    assert report.loc[0, "status"] == "skipped_all_missing"


def test_time_series_interpolation_uses_groups_and_time_axis():
    data = pd.DataFrame({
        "series": ["a", "a", "b", "b"],
        "when": pd.to_datetime(["2026-01-01", "2026-01-03",
                                "2026-01-01", "2026-01-03"]),
        "value": [1.0, np.nan, 100.0, 200.0],
    }, index=[10, 11, 20, 21])
    result = fill_time_series_lagged(
        data, "value", time_col="when", group_by="series",
    )
    assert result.loc[11] == 1.0
    assert result.loc[20] == 100.0


def test_masking_rejects_duplicate_index():
    data = pd.DataFrame({"x": [1.0, 2.0]}, index=[0, 0])
    with pytest.raises(ValueError, match="index must be unique"):
        mask_observed_values(data, "x", random_state=0)
