import numpy as np
import pandas as pd
from pandas.api import types as ptypes  # Helpers for reliable pandas dtype checks.
from time import perf_counter

# check if df is a dataframe
def _require_dataframe (df):
    """Check if the input is a pandas DataFrame."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

# check if the column exists in the dataframe
def _require_column(df, column):
    _require_dataframe(df)
    if column not in df.columns:
        raise KeyError(f"Column {column!r} is not in the DataFrame")


def _normalize_column_selection(df, columns, excluded=()):
    """Normalize a single column label or an iterable of labels to a list."""
    if columns is None:
        return [column for column in df.columns if column not in excluded]

    is_single_label = isinstance(columns, str)
    if not is_single_label:
        try:
            is_single_label = columns in df.columns
        except (TypeError, ValueError):
            is_single_label = False
    if is_single_label:
        selected = [columns]
    else:
        try:
            selected = list(columns)
        except TypeError:
            selected = [columns]
    for column in selected:
        _require_column(df, column)
    return selected

def summarize_missingness(df):  # Make a compact audit table for every column.
    """Return dtype, missingness, and observed unique-count information."""
    _require_dataframe(df)  # Fail early if the input is not a DataFrame.
    rows = []  # Each dictionary becomes one row in the result.
    n_rows = len(df)  # Store the denominator for missing percentages.
    for column in df.columns:  # Inspect every column once.
        series = df[column]  # Short local name for the current Series.
        missing_count = int(series.isna().sum())  # Count NA values in this column.
        observed = series.dropna()  # Exclude NAs before counting unique values.
        rows.append({  
            "column": column,  
            "dtype": str(series.dtype),  
            "missing_count": missing_count,  
            "missing_proportion": round(missing_count / n_rows, 4) if n_rows else np.nan,  # Proportion, safe for zero rows.
            "observed_count": int(len(observed)),  # Count non-missing values.
            "unique_observed": int(observed.nunique()),  # Count distinct non-missing values.
        })
    return pd.DataFrame(rows, columns=[  # Set a stable and readable column order.
        "column", "dtype", "missing_count", "missing_proportion",
        "observed_count", "unique_observed"
    ])

# checks if the categorical_threshold is a positive integer or None
def check_categorical_threshold(categorical_threshold=None):
    if categorical_threshold is not None and (not isinstance(categorical_threshold, int) or categorical_threshold < 1):
        raise ValueError("categorical_threshold must be a positive integer or None")

# detects the generalized variable type based off dtype
def _detect_variable_type_helper(df, column, categorical_threshold=None):
    col_type = "unsupported"
    series = df[column]
    if ptypes.is_bool_dtype(series.dtype):
        col_type = "categorical"
    elif ptypes.is_datetime64_any_dtype(series.dtype):
        col_type = "datetime"
    elif ptypes.is_numeric_dtype(series.dtype):
        n_unique = series.nunique(dropna=True)
        col_type = "categorical" if categorical_threshold is not None and n_unique <= categorical_threshold else "numeric"
    elif ptypes.is_categorical_dtype(series.dtype) or ptypes.is_object_dtype(series.dtype) or ptypes.is_string_dtype(series.dtype):
        col_type = "categorical"
    else:
        col_type = "unsupported"
    return col_type

def detect_variable_type(df, column=None, categorical_threshold=None):
    """Return a tidy DataFrame of detected types.

    ``column`` may be one label, several labels, or ``None`` for every column.
    The return shape is always a DataFrame with ``column`` and
    ``variable_type`` fields.
    """
    _require_dataframe(df)
    check_categorical_threshold(categorical_threshold)
    columns = _normalize_column_selection(df, column)
    return pd.DataFrame(
        [
            {
                "column": name,
                "variable_type": _detect_variable_type_helper(
                    df, name, categorical_threshold
                ),
            }
            for name in columns
        ],
        columns=["column", "variable_type"],
    )


def detect_all_variable_types(df, categorical_threshold=None):
    """Compatibility wrapper for detecting types in every column."""
    return detect_variable_type(df, categorical_threshold=categorical_threshold)

# Check whether a simple method has usable input.
def _observed_fill_value(df, column, kind):  
    _require_column(df, column)  
    observed = df[column].dropna()  # Statistics must use observed target values only.
    if observed.empty:  # No value can be estimated if every entry is missing.
        raise ValueError(f"Cannot impute {column!r}: it has no observed values")
    if kind == "numeric" and (not ptypes.is_numeric_dtype(df[column].dtype) or ptypes.is_bool_dtype(df[column].dtype)):
        raise TypeError(f"{column!r} must be numeric and not boolean")  # Reject incompatible target types.
    if kind == "numeric":  # Exclude infinities from calculating a central value.
        observed = observed[np.isfinite(pd.to_numeric(observed, errors="coerce"))]
        if observed.empty:  # All observed values may have been infinite.
            raise ValueError(f"Cannot impute {column!r}: it has no finite observed values")
    return observed  # Return the values that are safe to summarize.

# Mean baseline for a numeric target.
def fill_mean(df, column):  
    """Return a new target Series with NAs replaced by the observed mean."""
    observed = _observed_fill_value(df, column, "numeric")  # Validate and get usable values.
    fill_value = observed.mean()  
    result = df[column].copy()  # Copy so the caller's DataFrame is not changed.
    return result.fillna(fill_value)  # Replace only missing entries and return the Series.

# Median baseline for a numeric target.
def fill_median(df, column):  
    """Return a new target Series with NAs replaced by the observed median."""
    observed = _observed_fill_value(df, column, "numeric")  # Validate and get usable values.
    fill_value = observed.median()  
    result = df[column].copy()  # Keep the original DataFrame unchanged.
    return result.fillna(fill_value)  # Fill NAs and preserve the Series index.

# Mode baseline for a categorical target.
def fill_mode(df, column):  
    """Fill using the most frequent observed category; ties use pandas' first mode."""
    observed = _observed_fill_value(df, column, "categorical")
    modes = observed.mode(dropna=True)  # Get all categories tied for most frequent.
    fill_value = modes.iloc[0]  # Choose the first mode as the documented tie rule.
    result = df[column].copy()  # Avoid modifying the user's input.
    return result.fillna(fill_value)  # Fill NAs; observed values stay unchanged.


def fill_time_series_lagged(df, column, time_col=None, group_by=None, causal=False):
    """Fill a time-ordered column from neighboring observations.

    Numeric columns use index-aware interpolation when timestamps are present
    and linear interpolation otherwise. Categorical columns use the nearest
    preceding observed value; when ``causal=False``, leading gaps may also use
    the next observed value. ``group_by`` keeps separate series independent.
    """
    _require_column(df, column)
    if time_col is not None:
        _require_column(df, time_col)
        if time_col == column:
            raise ValueError("time_col cannot be the column being imputed")
    if not isinstance(causal, bool):
        raise TypeError("causal must be a boolean")
    groups = [] if group_by is None else [group_by] if isinstance(group_by, str) else list(group_by)
    for group in groups:
        _require_column(df, group)
    if df[column].notna().sum() == 0:
        raise ValueError(f"Cannot impute {column!r}: it has no observed values")

    work = df[[column] + groups + ([time_col] if time_col is not None else [])].copy()
    work["__row_position"] = np.arange(len(work))
    sort_columns = groups + ([time_col] if time_col is not None else [])
    if sort_columns:
        work = work.sort_values(sort_columns, kind="stable")

    if groups:
        grouped = work.groupby(groups, sort=False, dropna=False)
        group_positions = [part["__row_position"].to_numpy() for _, part in grouped]
    else:
        group_positions = [work["__row_position"].to_numpy()]

    values = df[column].to_numpy(copy=True)
    datetime_axis = (
        isinstance(df.index, pd.DatetimeIndex)
        if time_col is None
        else pd.api.types.is_datetime64_any_dtype(df[time_col].dtype)
    )
    for positions in group_positions:
        ordered_positions = work.loc[
            work["__row_position"].isin(positions), "__row_position"
        ].to_numpy()
        if time_col is None and datetime_axis:
            ordered_positions = np.asarray(sorted(positions, key=lambda pos: df.index[pos]))
            axis = pd.DatetimeIndex(df.index.take(ordered_positions))
        elif time_col is not None and datetime_axis:
            ordered_positions = np.asarray(sorted(positions, key=lambda pos: df[time_col].iloc[pos]))
            axis = pd.DatetimeIndex(pd.to_datetime(df[time_col].iloc[ordered_positions]))
        else:
            axis = None

        segment = pd.Series(values[ordered_positions], index=axis if axis is not None else range(len(ordered_positions)))
        if ptypes.is_numeric_dtype(segment.dtype) and not ptypes.is_bool_dtype(segment.dtype):
            if axis is not None:
                segment = segment.interpolate(method="time", limit_direction="forward" if causal else "both")
            else:
                segment = segment.interpolate(method="linear", limit_direction="forward" if causal else "both")
            segment = segment.ffill() if causal else segment.ffill().bfill()
        else:
            segment = segment.ffill() if causal else segment.ffill().bfill()
        values[ordered_positions] = segment.to_numpy()

    return pd.Series(values, index=df.index, name=df[column].name)


def _fill_with_predictor_model(df, column, estimator):
    """Fit a model on observed target rows and predict the missing target rows."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    _require_column(df, column)
    target = df[column]
    missing = target.isna()
    if not missing.any():
        return target.copy()
    observed = target.notna()
    if observed.sum() < 2:
        raise ValueError(f"Cannot impute {column!r}: at least two observed targets are required")

    predictors = df.drop(columns=[column]).copy()
    # Datetimes need explicit domain-specific treatment and all-missing columns
    # cannot help a model, so neither is used as a predictor here.
    predictors = predictors.loc[:, [
        name for name in predictors.columns
        if not ptypes.is_datetime64_any_dtype(predictors[name].dtype)
        and predictors[name].notna().any()
    ]]
    if predictors.shape[1] == 0:
        raise ValueError(f"Cannot impute {column!r}: no usable predictor columns")

    numeric_columns = [
        name for name in predictors.columns
        if ptypes.is_numeric_dtype(predictors[name].dtype)
        and not ptypes.is_bool_dtype(predictors[name].dtype)
    ]
    categorical_columns = [name for name in predictors.columns if name not in numeric_columns]
    transformers = []
    if numeric_columns:
        numeric_pipe = make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler() 
        )
        transformers.append(("numeric", numeric_pipe, numeric_columns))
    if categorical_columns:
        categorical_pipe = make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
        )
        transformers.append(("categorical", categorical_pipe, categorical_columns))

    model = make_pipeline(
        ColumnTransformer(transformers, remainder="drop"), estimator
    )
    model.fit(predictors.loc[observed], target.loc[observed])
    predictions = model.predict(predictors.loc[missing])
    result = target.copy()
    result.loc[missing] = predictions
    return result


def fill_knn_numeric(df, column, n_neighbors=5):
    """Impute a numeric target with K-nearest-neighbor regression."""
    from sklearn.neighbors import KNeighborsRegressor

    _observed_fill_value(df, column, "numeric")
    if not isinstance(n_neighbors, int) or isinstance(n_neighbors, bool) or n_neighbors < 1:
        raise ValueError("n_neighbors must be a positive integer")
    estimator = KNeighborsRegressor(n_neighbors=min(n_neighbors, int(df[column].notna().sum())))
    return _fill_with_predictor_model(df, column, estimator)


def fill_knn_categorical(df, column, n_neighbors=5):
    """Impute a categorical target with K-nearest-neighbor classification."""
    from sklearn.neighbors import KNeighborsClassifier

    _require_column(df, column)
    if not isinstance(n_neighbors, int) or isinstance(n_neighbors, bool) or n_neighbors < 1:
        raise ValueError("n_neighbors must be a positive integer")
    observed_count = int(df[column].notna().sum())
    estimator = KNeighborsClassifier(n_neighbors=min(n_neighbors, observed_count))
    return _fill_with_predictor_model(df, column, estimator)


def fill_linear_regression(df, column):
    """Impute a numeric target with ordinary least-squares regression."""
    from sklearn.linear_model import LinearRegression

    _observed_fill_value(df, column, "numeric")
    return _fill_with_predictor_model(df, column, LinearRegression())


def fill_random_forest_numeric(df, column, n_estimators=100, random_state=0):
    """Impute a numeric target with random-forest regression."""
    from sklearn.ensemble import RandomForestRegressor

    _observed_fill_value(df, column, "numeric")
    estimator = RandomForestRegressor(n_estimators=n_estimators, random_state=random_state)
    return _fill_with_predictor_model(df, column, estimator)


def fill_random_forest_categorical(df, column, n_estimators=100, random_state=0):
    """Impute a categorical target with random-forest classification."""
    from sklearn.ensemble import RandomForestClassifier

    _require_column(df, column)
    estimator = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    return _fill_with_predictor_model(df, column, estimator)

available_methods = {  # Keep candidate methods separated by supported variable type.
    "numeric": {
        "mean": fill_mean,
        "median": fill_median,
        "knn": fill_knn_numeric,
        "linear_regression": fill_linear_regression,
        "random_forest": fill_random_forest_numeric,
    },
    "categorical": {
        "mode": fill_mode,
        "knn_categorical": fill_knn_categorical,
        "random_forest_categorical": fill_random_forest_categorical,
    },
}

def mask_observed_values(df, column, fraction=0.2, random_state=None):  # Hide observed values for validation.
    """Return a masked copy, the hidden truth, and hidden row labels."""
    _require_column(df, column)  # Validate DataFrame and target column.
    if not df.index.is_unique:  # Labels are used later to match truth to estimates.
        raise ValueError("df.index must be unique for masking and score alignment")
    if not 0 < fraction < 1:  # Keep a portion observed and hide at least one.
        raise ValueError("fraction must be greater than 0 and less than 1")

    observed_index = df.index[df[column].notna()]  # Original NAs are never considered truth.
    n_observed = len(observed_index)  # Count eligible rows.
    if n_observed < 2:  # Need one row to fit and one row to validate.
        raise ValueError("At least two observed values are needed for a mask")
    n_mask = min(n_observed - 1, max(1, round(n_observed * fraction)))  # Ensure a valid mask size.
    rng = np.random.default_rng(random_state)  # Create a repeatable random-number generator.
    masked_index = pd.Index(rng.choice(observed_index.to_numpy(), size=n_mask, replace=False))  # Sample rows without replacement.
    truth = df.loc[masked_index, column].copy()  # Save their known values before hiding them.
    masked_df = df.copy()  # Work on a copy rather than the original DataFrame.
    masked_df[column] = masked_df[column].mask(masked_df.index.isin(masked_index))  # Set only chosen rows to NA.

    return masked_df, truth, masked_index  # Give the caller all information needed for scoring.

def score_numeric(truth, estimate):
    rmse = np.sqrt(np.mean((truth - estimate) ** 2))
    return rmse


def score_categorical(truth, estimate, metric="accuracy"):
    if metric == "accuracy":
        return float(np.mean(truth == estimate))
    if metric == "f1":
        from sklearn.metrics import f1_score

        return float(f1_score(truth, estimate, average="macro", zero_division=0))
    raise ValueError("categorical metric must be 'accuracy' or 'f1'")


def _categorical_metric(series, imbalance_threshold=0.7):
    """Choose macro F1 for clearly imbalanced targets, otherwise accuracy."""
    observed = series.dropna()
    if observed.empty:
        return "accuracy"
    largest_share = observed.value_counts(normalize=True, dropna=True).max()
    return "f1" if largest_share >= imbalance_threshold else "accuracy"

def filter_numeric(df, column):
    """Return the constant-fill baseline that matches the RMSE objective."""
    _observed_fill_value(df, column, "numeric")
    return {"mean": fill_mean}


def _get_candidate_functions(
    df, column, categorical_threshold=None, all_methods=False, variable_type=None
):
    """Return the internal mapping of method names to implementations."""
    var_type = (
        variable_type
        if variable_type is not None
        else _detect_variable_type_helper(df, column, categorical_threshold)
    )
    if var_type not in available_methods:
        raise ValueError(f"Unsupported variable type for {column!r}: {var_type!r}")
    if not all_methods:
        if var_type == "numeric":
            return filter_numeric(df, column)
        return {"random_forest_categorical": fill_random_forest_categorical}
    return available_methods[var_type].copy()


def get_candidate_method(
    df, column=None, categorical_threshold=None, all_methods=False, variable_type=None
):
    """List compatible method names as a tidy DataFrame.

    With ``all_methods=False``, numeric columns use the RMSE-optimal constant
    baseline and categorical columns use the fast random-forest default. Set
    ``all_methods=True`` to list every compatible method. ``column`` may be a
    label, a sequence of labels, or ``None`` for all columns.
    """
    _require_dataframe(df)
    columns = _normalize_column_selection(df, column)
    rows = []
    for name in columns:
        var_type = (
            variable_type.get(name) if isinstance(variable_type, dict)
            else variable_type if variable_type is not None
            else _detect_variable_type_helper(df, name, categorical_threshold)
        )
        if var_type not in available_methods:
            methods = [None]
        else:
            methods = _get_candidate_functions(
                df, name, categorical_threshold, all_methods, var_type
            )
        rows.extend(
            {"column": name, "variable_type": var_type, "method": method_name}
            for method_name in methods
        )
    return pd.DataFrame(rows, columns=["column", "variable_type", "method"])


def get_all_candidate_methods(df, categorical_threshold=None, all_methods=False):
    """Compatibility wrapper listing candidates for every column."""
    return get_candidate_method(
        df, categorical_threshold=categorical_threshold,
        all_methods=all_methods
    )


def _random_states(mask_repeats, random_state):
    if not isinstance(mask_repeats, int) or isinstance(mask_repeats, bool) or mask_repeats < 1:
        raise ValueError("mask_repeats must be a positive integer")
    if random_state is None:
        return list(range(mask_repeats))
    if isinstance(random_state, (int, np.integer)) and not isinstance(random_state, (bool, np.bool_)):
        return list(range(int(random_state), int(random_state) + mask_repeats))
    try:
        states = list(random_state)
    except TypeError as error:
        raise TypeError("random_state must be an integer, an iterable of seeds, or None") from error
    if not states:
        raise ValueError("random_state must contain at least one seed")
    return states


def calc_score(method, truth, predictions, categorical_metric="accuracy"):
    if not truth.index.equals(predictions.index):
        predictions = predictions.reindex(truth.index)
    if predictions.isna().any():
        raise ValueError("Predictions contain missing values for masked observations")
    if method in available_methods["numeric"]:
        return score_numeric(truth, predictions)
    if method in available_methods["categorical"]:
        return score_categorical(truth, predictions, metric=categorical_metric)
    raise ValueError(f"Invalid method: {method!r}")


def get_method_score(
    df, column, method, func, mask_repeats=5, mask_fraction=0.2,
    random_state=None, categorical_metric=None
):
    """Return the mean repeated-mask score for one method.

    Use :func:`get_method_score_summary` when the variability across masks is
    also needed.
    """
    return get_method_score_summary(
        df, column, method, func, mask_repeats, mask_fraction,
        random_state, categorical_metric
    )["score"]


def get_method_score_summary(
    df, column, method, func, mask_repeats=5, mask_fraction=0.2,
    random_state=None, categorical_metric=None
):
    """Summarize scores over repeated random masks without exposing each run."""
    _require_column(df, column)
    if categorical_metric is None:
        categorical_metric = _categorical_metric(df[column])
        if categorical_metric == "f1":
            print("imbalanced dataset, using F1 score instead of accuracy")
    states = _random_states(mask_repeats, random_state)
    scores = []
    for ran in states:
        masked_df, truth, masked_indexes = mask_observed_values(
            df, column, fraction=mask_fraction, random_state=ran
        )
        masked_df[column] = func(masked_df, column)
        predictions = masked_df.loc[masked_indexes, column]
        score = calc_score(method, truth, predictions, categorical_metric)
        scores.append(score)
    mean_score = float(np.mean(scores))
    score_std = float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
    return {
        "score": mean_score,
        "score_std": score_std,
        "score_se": score_std / np.sqrt(len(scores)),
        "n_repeats": len(scores),
    }


def _evaluate_column_methods(
    df, column, mask_repeats=5, mask_fraction=0.2, random_state=None,
    all_methods=True, variable_type=None, imbalance_threshold=0.7
):
    """Evaluate compatible methods for one column and return their scores."""
    if not 0 < imbalance_threshold <= 1:
        raise ValueError("imbalance_threshold must be greater than 0 and at most 1")
    var_type = variable_type or _detect_variable_type_helper(df, column)
    if var_type not in available_methods:
        return _evaluation_status_row(column, "unsupported_variable_type")
    if df[column].notna().sum() < 2:
        return _evaluation_status_row(column, "insufficient_observed_values")
    candidates = _get_candidate_functions(
        df, column, all_methods=all_methods, variable_type=var_type
    )
    states = _random_states(mask_repeats, random_state)
    categorical_metric = "accuracy"
    if var_type == "categorical":
        categorical_metric = _categorical_metric(df[column], imbalance_threshold)
        if categorical_metric == "f1":
            print("imbalanced dataset, using F1 score instead of accuracy")
            print(f"Category counts for {column!r}: {df[column].value_counts(dropna=True).to_dict()}")

    rows = []
    for method, func in candidates.items():
        started = perf_counter()
        summary = get_method_score_summary(
            df, column, method, func, mask_repeats, mask_fraction, states,
            categorical_metric=categorical_metric
        )
        elapsed = perf_counter() - started
        rows.append({
            "column": column, "method": method, **summary,
            "metric": "f1_macro" if categorical_metric == "f1" else (
                "rmse" if var_type == "numeric" else "accuracy"
            ),
            "elapsed_seconds": round(elapsed, 3),
            "status": "evaluated",
        })
    return pd.DataFrame(rows, columns=[
        "column", "method", "score", "score_std", "score_se", "n_repeats",
        "metric", "elapsed_seconds", "status"
    ])


def _evaluation_status_row(column, status):
    """Create a standard score-table row when no method can be evaluated."""
    return pd.DataFrame([{
        "column": column, "method": None, "score": np.nan,
        "score_std": np.nan, "score_se": np.nan, "n_repeats": 0,
        "metric": None, "elapsed_seconds": np.nan, "status": status,
    }], columns=[
        "column", "method", "score", "score_std", "score_se", "n_repeats",
        "metric", "elapsed_seconds", "status"
    ])


def evaluate_methods(
    df, column=None, mask_repeats=5, mask_fraction=0.2, random_state=None,
    all_methods=True, variable_type=None, imbalance_threshold=0.7
):
    """Evaluate methods for one, several, or all columns into one score table.

    The result is always a tidy DataFrame containing a ``column`` field.
    """
    _require_dataframe(df)
    columns = _normalize_column_selection(df, column)
    if variable_type is not None and not isinstance(variable_type, dict) and len(columns) > 1:
        raise ValueError("Use a column-to-type mapping when variable_type covers multiple columns")
    reports = []
    for name in columns:
        column_type = (
            variable_type.get(name)
            if isinstance(variable_type, dict)
            else variable_type
        )
        if column_type is None:
            column_type = _detect_variable_type_helper(df, name)
        reports.append(_evaluate_column_methods(
            df, name, mask_repeats=mask_repeats,
            mask_fraction=mask_fraction, random_state=random_state,
            all_methods=all_methods, variable_type=column_type,
            imbalance_threshold=imbalance_threshold,
        ))
    if not reports:
        return pd.DataFrame(columns=[
            "column", "method", "score", "score_std", "score_se", "n_repeats",
            "metric", "elapsed_seconds", "status"
        ])
    return pd.concat(reports, ignore_index=True)


def _choose_best_row(score_table, variable_type):
    """Choose a method row using the objective for one detected data type."""
    if variable_type not in available_methods:
        return None
    usable = score_table.dropna(subset=["method", "score"]).reset_index(drop=True)
    if usable.empty:
        return None
    allowed_methods = set(available_methods[variable_type])
    if not set(usable["method"]).issubset(allowed_methods):
        raise ValueError(f"Score table contains methods invalid for {variable_type!r}")
    best_index = usable["score"].idxmin() if variable_type == "numeric" else usable["score"].idxmax()
    return usable.loc[best_index]


def _recommend_methods(score_table, columns, variable_types):
    """Build one recommendation row per requested column."""
    rows = []
    for column in columns:
        candidates = score_table.loc[score_table["column"] == column]
        chosen = _choose_best_row(candidates, variable_types[column])
        rows.append({
            "column": column,
            "method": None if chosen is None else chosen["method"],
        "score": np.nan if chosen is None else chosen["score"],
        "score_std": np.nan if chosen is None else chosen.get("score_std", np.nan),
        "score_se": np.nan if chosen is None else chosen.get("score_se", np.nan),
        "n_repeats": 0 if chosen is None else chosen.get("n_repeats", 0),
            "metric": None if chosen is None else chosen.get(
                "metric", "rmse" if variable_types[column] == "numeric" else "accuracy"
            ),
            "status": "no_candidate" if chosen is None else "selected",
        })
    return pd.DataFrame(rows, columns=[
        "column", "method", "score", "score_std", "score_se", "n_repeats",
        "metric", "status"
    ])


def select_best_method(
    df, column=None, all=True, mask_repeats=5, mask_fraction=0.2,
    random_state=None, score_table=None, variable_type=None,
    return_report=False, imbalance_threshold=0.7
):
    """Recommend one method per selected column.

    ``column`` accepts one label, several labels, or ``None`` for all columns.
    A recommendation DataFrame is always returned. With ``return_report=True``,
    return ``(recommendations, score_report)`` and mark selected candidates.
    """
    _require_dataframe(df)
    if not isinstance(all, bool) or not isinstance(return_report, bool):
        raise TypeError("all and return_report must be booleans")
    columns = _normalize_column_selection(df, column)
    if variable_type is not None and not isinstance(variable_type, dict) and len(columns) > 1:
        raise ValueError("Use a column-to-type mapping when variable_type covers multiple columns")
    if score_table is not None and not isinstance(score_table, pd.DataFrame):
        raise TypeError("score_table must be a pandas DataFrame or None")
    if isinstance(score_table, pd.DataFrame):
        if "column" not in score_table and len(columns) != 1:
            raise ValueError("score_table must contain 'column' for multiple selections")
        if not {"method", "score"}.issubset(score_table.columns):
            raise ValueError("score_table must contain 'method' and 'score' columns")
        scores = score_table.copy()
        if "column" not in scores:
            scores["column"] = columns[0]
        scores = scores.loc[scores["column"].isin(columns)]
    else:
        scores = evaluate_methods(
            df, column=columns, mask_repeats=mask_repeats,
            mask_fraction=mask_fraction, random_state=random_state,
            all_methods=all, variable_type=variable_type,
            imbalance_threshold=imbalance_threshold,
        )
    variable_types = {
        name: (
            variable_type.get(name) if isinstance(variable_type, dict)
            else variable_type
        ) or _detect_variable_type_helper(df, name)
        for name in columns
    }
    recommendations = _recommend_methods(scores, columns, variable_types)
    if return_report:
        report = scores.reset_index(drop=True).copy()
        selected = recommendations.set_index("column")["method"]
        report["selected"] = report.apply(
            lambda row: pd.notna(row["method"])
            and row["method"] == selected.get(row["column"]), axis=1
        )
        return recommendations, report
    return recommendations


def _resolve_imputation_method(df, column, method, variable_type):
    """Return the compatible registry name and function for a requested method."""
    if method not in {"mean", "median", "mode", "knn", "linear_regression", "random_forest"}:
        raise ValueError(
            "method must be one of 'mean', 'median', 'mode', 'knn', "
            "'linear_regression', or 'random_forest'"
        )

    candidates = _get_candidate_functions(
        df, column, all_methods=True, variable_type=variable_type
    )
    registry_name = method
    if method == "knn" and variable_type == "categorical":
        registry_name = "knn_categorical"
    elif method == "random_forest" and variable_type == "categorical":
        registry_name = "random_forest_categorical"

    if registry_name not in candidates:
        raise ValueError(
            f"Method {method!r} is not applicable to {variable_type!r} "
            f"column {column!r}"
        )
    return registry_name, candidates[registry_name]


def _validate_imputation_options(
    variable_types, all, simple, method, time_series, causal,
    return_report, imbalance_threshold
):
    """Validate scalar imputation options and resolve time-series mode."""
    if variable_types is not None and not isinstance(variable_types, dict):
        raise TypeError("variable_types must be a mapping of column names to types")
    for name, value in (("all", all), ("simple", simple),
                        ("time_series", time_series), ("causal", causal),
                        ("return_report", return_report)):
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be a boolean")
    if method is not None and not isinstance(method, str):
        raise TypeError("method must be a method name string or None")
    valid = {"mean", "median", "mode", "knn", "linear_regression",
             "random_forest", "time_series"}
    if method is not None and method not in valid:
        raise ValueError(f"method must be one of {sorted(valid)}")
    if simple and method is not None:
        raise ValueError("simple=True cannot be combined with an explicit method")
    if not 0 < imbalance_threshold <= 1:
        raise ValueError("imbalance_threshold must be greater than 0 and at most 1")
    time_series = time_series or method == "time_series"
    if time_series and method not in (None, "time_series"):
        raise ValueError("time-series options cannot be combined with a different method")
    if simple and time_series:
        raise ValueError("simple=True cannot be combined with time-series imputation")
    return time_series


def _prepare_imputation_columns(df, columns, time_col, group_by, time_series):
    """Validate series identifiers and return normalized target columns."""
    if time_col is not None:
        _require_column(df, time_col)
    groups = [] if group_by is None else [group_by] if isinstance(group_by, str) else list(group_by)
    for group in groups:
        _require_column(df, group)
    excluded = ([time_col] if time_col is not None else []) + groups
    targets = _normalize_column_selection(df, columns, excluded=excluded)
    if time_series and any(name == time_col or name in groups for name in targets):
        raise ValueError("time_col and group_by columns cannot be imputation targets")
    return targets, groups


def _imputation_skip_row(df, column, variable_type, time_series):
    """Return a report row for columns that should not enter model selection."""
    status = None
    if not df[column].isna().any():
        status = "unchanged_complete"
    elif variable_type not in available_methods and not time_series:
        status = "skipped_unsupported"
    elif df[column].notna().sum() == 0:
        status = "skipped_all_missing"
    elif df[column].notna().sum() < 2:
        status = "skipped_insufficient_observations"
    if status is None:
        return None
    return {"column": column, "variable_type": variable_type,
            "method": None, "status": status}


def _simple_method_choice(df, column, variable_type, mask_repeats,
                          mask_fraction, random_state, imbalance_threshold):
    """Score and choose mean/median or mode for the simple imputation path."""
    candidates = ({"mean": fill_mean, "median": fill_median}
                  if variable_type == "numeric" else {"mode": fill_mode})
    metric = _categorical_metric(df[column], imbalance_threshold)
    if variable_type == "categorical" and metric == "f1":
        print("imbalanced dataset, using F1 score instead of accuracy")
        print(f"Category counts for {column!r}: {df[column].value_counts(dropna=True).to_dict()}")
    rows = []
    for name, function in candidates.items():
        started = perf_counter()
        summary = get_method_score_summary(
            df, column, name, function, mask_repeats, mask_fraction,
            random_state, categorical_metric=metric
        )
        rows.append({"column": column, "method": name, **summary,
                     "metric": "rmse" if variable_type == "numeric" else
                     ("f1_macro" if metric == "f1" else "accuracy"),
                     "elapsed_seconds": round(perf_counter() - started, 3),
                     "status": "evaluated"})
    scores = pd.DataFrame(rows)
    best = _choose_best_row(scores, variable_type)
    return best["method"], candidates[best["method"]], scores


def _score_fast_numeric_candidate(df, column, method, function, seed, mask_fraction):
    """Evaluate one numeric candidate once and retain failures in the report."""
    print(f"Fitting {method.replace('_', ' ')} for the fast numeric check.")
    started = perf_counter()
    try:
        score = get_method_score(
            df, column, method, function, mask_repeats=1,
            mask_fraction=mask_fraction, random_state=[seed]
        )
    except (ValueError, TypeError, np.linalg.LinAlgError) as error:
        print(f"Could not evaluate {method}: {error}")
        score = float("inf")
    return {"column": column, "method": method, "score": score,
            "score_std": 0.0, "score_se": 0.0, "n_repeats": 1,
            "metric": "rmse", "elapsed_seconds": round(perf_counter() - started, 3),
            "status": "evaluated"}


def _fast_numeric_choice(df, column, mask_repeats, mask_fraction, random_state):
    """Use a one-mask mean/LR check, then compare RF and KNN if needed."""
    seed = _random_states(mask_repeats, random_state)[0]
    candidates = {"mean": fill_mean, "linear_regression": fill_linear_regression}
    rows = [_score_fast_numeric_candidate(df, column, name, func, seed, mask_fraction)
            for name, func in candidates.items()]
    mean_score = next(row["score"] for row in rows if row["method"] == "mean")
    linear_score = next(row["score"] for row in rows if row["method"] == "linear_regression")
    if linear_score <= mean_score:
        print("Linear regression improved on mean; using linear regression.")
    else:
        print("Linear regression did not improve on mean; evaluating random forest and KNN.")
        for name, function in (("random_forest", fill_random_forest_numeric),
                               ("knn", fill_knn_numeric)):
            rows.append(_score_fast_numeric_candidate(
                df, column, name, function, seed, mask_fraction
            ))
    scores = pd.DataFrame(rows)
    best = _choose_best_row(scores, "numeric")
    function = {"mean": fill_mean, "linear_regression": fill_linear_regression,
                "random_forest": fill_random_forest_numeric,
                "knn": fill_knn_numeric}[best["method"]]
    print(f"Selected {best['method']} by the lowest validation RMSE.")
    return best["method"], function, scores


def _choose_direct_method(df, column, variable_type, options, groups):
    """Resolve time-series or explicitly requested methods without scoring."""
    if options["time_series"]:
        function = lambda frame, target: fill_time_series_lagged(
            frame, target, time_col=options["time_col"],
            group_by=groups or None, causal=options["causal"]
        )
        return "time_series", function, None
    if options["method"] is not None:
        name, function = _resolve_imputation_method(
            df, column, options["method"], variable_type
        )
        return options["method"], function, None
    return None


def _choose_tabular_method(df, column, variable_type, options):
    """Choose among simple, fast, or fully evaluated tabular methods."""
    if options["simple"]:
        return _simple_method_choice(
            df, column, variable_type, options["mask_repeats"],
            options["mask_fraction"], options["random_state"],
            options["imbalance_threshold"]
        )
    if not options["all"] and variable_type == "categorical":
        print("Using random forest as the fast tabular default for this categorical column.")
        return "random_forest", fill_random_forest_categorical, None
    if not options["all"]:
        return _fast_numeric_choice(
            df, column, options["mask_repeats"], options["mask_fraction"],
            options["random_state"]
        )
    scores = evaluate_methods(
        df, column, mask_repeats=options["mask_repeats"],
        mask_fraction=options["mask_fraction"], random_state=options["random_state"],
        all_methods=True, variable_type=variable_type,
        imbalance_threshold=options["imbalance_threshold"]
    )
    best = _choose_best_row(scores, variable_type)
    functions = _get_candidate_functions(df, column, all_methods=True,
                                         variable_type=variable_type)
    return best["method"], functions[best["method"]], scores


def _choose_imputation_method(df, column, variable_type, options, groups):
    """Choose a method and return its function plus any validation scores."""
    direct = _choose_direct_method(df, column, variable_type, options, groups)
    if direct is not None:
        return direct
    return _choose_tabular_method(df, column, variable_type, options)


def _impute_one_column(df, working_df, column, variable_type, options, groups):
    """Impute one column, returning its filled values and report components."""
    skipped = _imputation_skip_row(df, column, variable_type, options["time_series"])
    if skipped is not None:
        return working_df[column], skipped, None
    method_name, function, scores = _choose_imputation_method(
        df, column, variable_type, options, groups
    )
    filled = function(working_df, column)
    status = "imputed" if not filled.isna().any() else "imputed_partial"
    method_row = {"column": column, "variable_type": variable_type,
                  "method": method_name, "status": status}
    if scores is not None:
        scores = scores.drop(columns=["status"], errors="ignore").copy()
        scores["selected"] = scores["method"] == method_name
    return filled, method_row, scores


def _assemble_imputation_report(method_rows, score_tables):
    """Combine method outcomes and candidate scores into one tidy report."""
    methods = pd.DataFrame(method_rows,
                           columns=["column", "variable_type", "method", "status"])
    scores = (pd.concat(score_tables, ignore_index=True) if score_tables else
              pd.DataFrame(columns=["column", "method", "score", "score_std",
                                    "score_se", "n_repeats", "metric",
                                    "elapsed_seconds", "selected"]))
    report = scores.merge(methods[["column", "variable_type", "status"]],
                          on="column", how="left")
    already_reported = set(report["column"].tolist())
    direct = methods.loc[~methods["column"].isin(already_reported)].copy()
    if not direct.empty:
        direct["score"] = np.nan
        direct["score_std"] = np.nan
        direct["score_se"] = np.nan
        direct["n_repeats"] = 0
        direct["metric"] = None
        direct["elapsed_seconds"] = np.nan
        direct["selected"] = direct["method"].notna()
        report = pd.concat([report, direct], ignore_index=True, sort=False)
    columns = ["column", "variable_type", "method", "score", "score_std",
               "score_se", "n_repeats", "metric", "elapsed_seconds",
               "selected", "status"]
    return report.reindex(columns=columns)


def impute_dataframe(
    df, variable_types=None, columns=None, random_state=0,
    all=True, mask_repeats=5, mask_fraction=0.2, simple=False, method=None,
    time_series=False, time_col=None, group_by=None, causal=False,
    imbalance_threshold=0.7, return_report=False
):
    """Impute selected columns and optionally return method scores.

    ``all=True`` evaluates every compatible method. With ``all=False``,
    numeric columns use the fast mean/linear-model check and categorical
    columns use random forest. ``simple=True`` compares mean/median or uses
    mode. ``method`` forces a compatible method. Time-series options use
    neighboring observations without tabular model evaluation.

    The default return is the filled DataFrame. Set ``return_report=True`` to
    return ``(filled_dataframe, report_dataframe)``.
    """
    _require_dataframe(df)
    time_series = _validate_imputation_options(
        variable_types, all, simple, method,
        time_series or time_col is not None or group_by is not None, causal,
        return_report, imbalance_threshold
    )
    targets, groups = _prepare_imputation_columns(
        df, columns, time_col, group_by, time_series
    )
    options = {
        "all": all, "simple": simple, "method": method,
        "time_series": time_series, "time_col": time_col,
        "causal": causal, "mask_repeats": mask_repeats,
        "mask_fraction": mask_fraction, "random_state": random_state,
        "imbalance_threshold": imbalance_threshold,
    }
    imputed = df.copy()
    method_rows, score_tables = [], []
    for column in targets:
        variable_type = (variable_types.get(column) if variable_types else None)
        variable_type = variable_type or _detect_variable_type_helper(df, column)
        values, method_row, scores = _impute_one_column(
            df, imputed, column, variable_type, options, groups
        )
        imputed[column] = values
        method_rows.append(method_row)
        if scores is not None:
            score_tables.append(scores)
    if not return_report:
        return imputed
    return imputed, _assemble_imputation_report(method_rows, score_tables)
