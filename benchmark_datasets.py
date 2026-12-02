"""Evaluate missing-helper on real, naturally incomplete datasets.

Install the optional dependency with ``python -m pip install .[benchmark]``.
Dataset-specific missing markers are converted to pandas NaN here, before any
package function is called. Validation scores use artificial random masks of
observed values; they do not reveal the truth behind the source's natural NAs.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from missing_helper import (
    evaluate_methods,
    select_best_method,
)
from missing_helper.fill_nas import (
    calc_score,
    fill_time_series_lagged,
    mask_observed_values,
)


OUTPUT_PATH = Path(__file__).with_name("benchmark_scores.csv")
DATASET_NAMES = ("horse_colic", "mushroom", "titanic", "beijing_air_quality")
DATASET_SOURCES = {
    "horse_colic": "https://archive.ics.uci.edu/dataset/47/horse+colic",
    "mushroom": "https://archive.ics.uci.edu/dataset/73/mushroom",
    "titanic": "https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv",
    "beijing_air_quality": "https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data",
}


def _uci_dataframe(dataset_id):
    """Fetch one UCI dataset and combine its predictors and targets."""
    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError as error:
        raise ImportError(
            "Install benchmark dependencies with `python -m pip install .[benchmark]`."
        ) from error
    dataset = fetch_ucirepo(id=dataset_id)
    parts = [part for part in (dataset.data.features, dataset.data.targets)
             if part is not None]
    return pd.concat(parts, axis=1)


def _normalize_missing_values(frame, dataset_name):
    """Convert source conventions to NaN in this runner, not in the package."""
    result = frame.copy()
    result = result.replace(["?", "", "NA", "N/A"], np.nan)
    if dataset_name == "beijing_air_quality":
        numeric = result.select_dtypes(include="number").columns
        result[numeric] = result[numeric].replace(-200, np.nan)
    return result


def _load_dataset(name):
    """Load a named dataset from its public source."""
    if name == "titanic":
        frame = pd.read_csv(
            "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
        )
    else:
        dataset_id = {"horse_colic": 47, "mushroom": 73,
                      "beijing_air_quality": 501}[name]
        frame = _uci_dataframe(dataset_id)
    return _normalize_missing_values(frame, name)


def _target_columns(name, frame):
    """Select representative incomplete or scientifically useful targets."""
    choices = {
        "horse_colic": ("rectal temperature", "outcome"),
        "mushroom": ("class",),
        "titanic": ("age", "deck"),
        "beijing_air_quality": ("pm2.5",),
    }
    lookup = {str(column).strip().casefold(): column for column in frame.columns}
    targets = [lookup[target] for target in choices[name] if target in lookup]
    if name == "beijing_air_quality" and not targets:
        candidates = [column for column in frame.columns
                      if str(column).strip().casefold() == "pm2.5"]
        targets = candidates
    return targets


def _method_rows(name, frame, target, repeats, fraction, seed):
    """Evaluate compatible tabular methods and retain summary statistics."""
    started = perf_counter()
    variable_type = (
        "categorical" if name == "horse_colic" and target == "outcome"
        else None
    )
    scores = evaluate_methods(
        frame, column=target, mask_repeats=repeats, mask_fraction=fraction,
        random_state=seed, all_methods=True, variable_type=variable_type,
    )
    recommendations = select_best_method(
        frame, column=target, all=True, score_table=scores,
        variable_type=variable_type,
    )
    selected = recommendations.loc[0, "method"]
    natural_missing = int(frame[target].isna().sum())
    observed = int(frame[target].notna().sum())
    elapsed = perf_counter() - started
    rows = []
    for result in scores.to_dict(orient="records"):
        rows.append({
            "dataset": name, "column": target, "method": result["method"],
            "score_mean": result["score"], "score_std": result["score_std"],
            "score_se": result["score_se"], "metric": result["metric"],
            "n_repeats": result["n_repeats"],
            "elapsed_seconds": result["elapsed_seconds"],
            "target_observed": observed, "target_natural_na": natural_missing,
            "selected": result["method"] == selected,
            "selected_method": selected, "scenario": "random_mask_validation",
            "status": result["status"], "total_target_seconds": elapsed,
        })
    return rows


def _time_columns(frame):
    """Return available timestamp and grouping fields for Beijing data."""
    by_name = {str(column).strip().casefold(): column for column in frame.columns}
    for candidate in ("datetime", "date", "timestamp"):
        if candidate in by_name:
            return by_name[candidate], _find_group_column(by_name)
    date_parts = [by_name.get(part) for part in ("year", "month", "day", "hour")]
    if all(part is not None for part in date_parts):
        time_col = "__benchmark_datetime"
        frame[time_col] = pd.to_datetime(dict(zip(
            ("year", "month", "day", "hour"),
            [pd.to_numeric(frame[part], errors="coerce") for part in date_parts],
        )), errors="coerce")
        return time_col, _find_group_column(by_name)
    return None, _find_group_column(by_name)


def _find_group_column(by_name):
    """Find an optional station identifier for the time-series dataset."""
    for candidate in ("station", "station_id", "site"):
        if candidate in by_name:
            return by_name[candidate]
    return None


def _time_series_rows(frame, target, time_col, group_by, repeats, fraction, seed):
    """Score time-aware interpolation on repeated held-out observed values."""
    samples = []
    started = perf_counter()
    for repeat_seed in range(seed, seed + repeats):
        masked, truth, masked_index = mask_observed_values(
            frame, target, fraction=fraction, random_state=repeat_seed,
        )
        predicted = fill_time_series_lagged(
            masked, target, time_col=time_col, group_by=group_by, causal=False,
        ).loc[masked_index]
        if pd.api.types.is_numeric_dtype(truth.dtype):
            score = calc_score("mean", truth, predicted)
            metric = "rmse"
        else:
            score = float((truth == predicted).mean())
            metric = "accuracy"
        samples.append(score)
    score_std = float(np.std(samples, ddof=1)) if len(samples) > 1 else 0.0
    observed = int(frame[target].notna().sum())
    return [{
        "dataset": "beijing_air_quality", "column": target,
        "method": "time_series", "score_mean": float(np.mean(samples)),
        "score_std": score_std, "score_se": score_std / np.sqrt(len(samples)),
        "metric": metric, "n_repeats": len(samples),
        "elapsed_seconds": round(perf_counter() - started, 3),
        "target_observed": observed, "target_natural_na": int(frame[target].isna().sum()),
        "selected": False, "selected_method": None,
        "scenario": "random_mask_time_series_interpolation", "status": "evaluated",
    }]


def _run_one_dataset(name, repeats, fraction, seed):
    """Load one dataset and evaluate its selected target columns."""
    frame = _load_dataset(name)
    targets = _target_columns(name, frame)
    if not targets:
        raise ValueError(f"No configured target columns were found in {name!r}")
    rows = []
    for target in targets:
        rows.extend(_method_rows(name, frame, target, repeats, fraction, seed))
        if name == "beijing_air_quality":
            time_col, group_by = _time_columns(frame)
            if time_col is None:
                raise ValueError("Beijing dataset has no usable timestamp columns")
            rows.extend(_time_series_rows(
                frame, target, time_col, group_by, repeats, fraction, seed
            ))
    return rows


def run_benchmarks(datasets=DATASET_NAMES, repeats=5, fraction=0.2, seed=624):
    """Run all requested benchmarks and return one aggregate result table."""
    if not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if not 0 < fraction < 1:
        raise ValueError("fraction must be greater than 0 and less than 1")
    rows = []
    for name in datasets:
        if name not in DATASET_NAMES:
            raise ValueError(f"Unknown dataset {name!r}; choose from {DATASET_NAMES}")
        print(f"Loading and evaluating {name} from {DATASET_SOURCES[name]}...")
        rows.extend(_run_one_dataset(name, repeats, fraction, seed))
    return pd.DataFrame(rows)


def _parse_args():
    """Parse benchmark command-line options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASET_NAMES,
                        default=DATASET_NAMES)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=624)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    return parser.parse_args()


def main():
    """Run checks and checkpoint completed datasets to the aggregate CSV."""
    args = _parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    total_rows = 0
    for index, name in enumerate(args.datasets):
        if name not in DATASET_NAMES:
            raise ValueError(f"Unknown dataset {name!r}; choose from {DATASET_NAMES}")
        print(f"Loading and evaluating {name} from {DATASET_SOURCES[name]}...")
        dataset_rows = _run_one_dataset(
            name, args.repeats, args.fraction, args.seed
        )
        pd.DataFrame(dataset_rows).to_csv(
            args.output, index=False, mode="w" if index == 0 else "a",
            header=index == 0,
        )
        total_rows += len(dataset_rows)
        print(f"Saved {total_rows} method-summary rows to {args.output}")


if __name__ == "__main__":
    main()
