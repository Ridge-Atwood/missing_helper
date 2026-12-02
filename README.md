summmarize_missingness should also just return as a dataframe
# missing-helper

`missing-helper` is a Python package for inspecting missing values, comparing
candidate imputation methods, and applying a selected method to pandas
DataFrames. It reports validation scores so users can see how a recommendation
was made; recommendations are estimates based on the observed data and masking
procedure, not guarantees of the true missing values.

## Install

From a checkout of this repository, install the package and its dependencies:

```bash
python -m pip install .
```

Python 3.11 or newer is required.

## Quick example

```python
import pandas as pd
from missing_helper import (
    evaluate_methods,
    impute_dataframe,
    select_best_method,
    summarize_missingness,
)

data = pd.DataFrame({
    "age": [21, 24, None, 31, 28, None],
    "group": ["A", "B", "A", None, "B", "A"],
    "hours_studied": [2.0, 5.0, 3.0, 8.0, 6.0, 4.0],
})

# Audit missing values. This returns a pandas DataFrame.
missingness = summarize_missingness(data)

# Score compatible methods for one column, several columns, or the full frame. 
# To get the full dataframe don't select anything for column
scores = evaluate_methods(data, column="age", random_state=24)

# Get one recommended method per selected column, plus all candidate scores.
recommendations, score_report = select_best_method(
    data, column="age", random_state=24, return_report=True
)

# Fill missing values. The default return is only the completed DataFrame.
completed = impute_dataframe(data, random_state=24)

# Ask for a report alongside the completed DataFrame when needed.
completed, imputation_report = impute_dataframe(
    data, random_state=24, return_report=True
)
```

## Main functions

- `summarize_missingness(df)` returns a missingness summary DataFrame.
- `detect_variable_type(df, column=None)` detects types for one, several, or
  all columns and returns a DataFrame.
- `get_candidate_method(df, column=None)` lists compatible methods in a
  DataFrame.
- `evaluate_methods(df, column=None)` evaluates methods and returns scores,
  metrics, elapsed time, and evaluation status in a DataFrame. Set
  `all_methods=False` to score only the fast/default candidate.
- `select_best_method(df, column=None)` returns a recommendation DataFrame.
  Set `return_report=True` to also get the candidate score table.
- `impute_dataframe(df)` returns an imputed DataFrame. Set
  `return_report=True` to also get per-method scores and selected methods.

Numeric methods are compared by RMSE. Categorical methods use accuracy unless
the observed target is imbalanced, in which case macro F1 is used. Evaluation
temporarily masks observed values to estimate performance; original missing
values are not treated as known truth. The evaluation masks observed entries
uniformly at random, so its validation estimates assume MCAR-style missingness.
The package does not determine whether naturally missing values are MCAR, MAR,
or MNAR, and those mechanisms cannot be inferred from the missing-value marker
alone. Results from artificial masking may not represent the performance on
naturally missing values when the missingness mechanism is different.

## Repeated-mask uncertainty

Evaluation reports the mean validation score in `score`, plus `score_std`,
`score_se`, and `n_repeats`. These summarize variation across the random masks;
individual repeat scores are not included in the report. RMSE remains in the
target's original units, so compare methods within a column rather than
comparing RMSE values across columns measured on different scales.

## Real-data benchmark script

Install the optional dataset helper with `python -m pip install .[benchmark]`,
then run `python benchmark_datasets.py`. The script downloads selected UCI and
Titanic datasets, converts source-specific missing markers to pandas `NaN` in
the script, evaluates repeated random masks, and writes aggregate results to
`benchmark_scores.csv`. The package itself recognizes missingness through
pandas `isna()` only. The benchmark includes naturally incomplete source data,
but its scored values are held-out observed entries, not the original missing
values. Sources are [Horse Colic](https://archive.ics.uci.edu/dataset/47/horse+colic),
[Mushroom](https://archive.ics.uci.edu/dataset/73/mushroom), [Titanic](https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv),
and [Beijing Multi-Site Air Quality](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data).
See `similar_packages.md` for comparisons with related software.

## License

This project is distributed under the MIT License; see `LICENSE`.
