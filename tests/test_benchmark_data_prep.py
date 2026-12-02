"""Dataset encodings are normalized only by the external benchmark runner."""

import pandas as pd

from benchmark_datasets import _normalize_missing_values, _time_columns


def test_source_sentinels_are_converted_in_script_copy_only():
    source = pd.DataFrame({"text": ["?", "", "kept"], "value": [1.0, -200.0, 3.0]})
    normalized = _normalize_missing_values(source, "horse_colic")
    assert normalized["text"].isna().tolist() == [True, True, False]
    assert normalized.loc[1, "value"] == -200.0
    assert source.loc[0, "text"] == "?"


def test_beijing_minus_200_is_only_normalized_for_that_source():
    source = pd.DataFrame({"value": [1.0, -200.0]})
    result = _normalize_missing_values(source, "beijing_air_quality")
    assert result["value"].isna().tolist() == [False, True]


def test_benchmark_builds_datetime_from_beijing_date_parts():
    source = pd.DataFrame({
        "year": [2013], "month": [1], "day": [2], "hour": [3],
        "station": ["A"],
    })
    time_col, group_col = _time_columns(source)
    assert source.loc[0, time_col] == pd.Timestamp("2013-01-02 03:00:00")
    assert group_col == "station"
