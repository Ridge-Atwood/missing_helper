# Related imputation packages

`missing-helper` is intended to help users inspect missingness, compare
candidate approaches for each selected DataFrame column, see the validation
scores and elapsed time, and then apply a named or recommended method. The
comparison feature is the package's main distinction; the underlying
mean/median/mode, nearest-neighbor, regression, and tree imputers are established
methods rather than new algorithms.

## scikit-learn

**Similar functions:** `SimpleImputer` provides mean, median, most-frequent,
and constant strategies. `KNNImputer` uses nearby samples, and
`IterativeImputer` repeatedly models incomplete features. See the
[official imputation guide](https://scikit-learn.org/stable/modules/impute.html).

**Difference:** scikit-learn provides composable estimators and pipelines. It
does not provide `missing-helper`'s one-call, per-column comparison table that
repeatedly masks observed values, reports scores and timing, and marks the
selected candidate. Its imputers are suitable engines for implementing
individual strategies; the package should prefer mature library algorithms
when they provide the behavior needed.

## Autoimpute

**Similar functions:** Autoimpute includes simple and predictive imputation
methods, multiple imputation, and workflows for fitting and inspecting
imputers. See the [project documentation](https://autoimpute.readthedocs.io/en/latest/)
and [imputer guide](https://autoimpute.readthedocs.io/en/latest/user_guide/imputers.html).

**Difference:** Autoimpute focuses on imputation and statistical workflows,
including multiple imputation. `missing-helper` is narrower: it emphasizes a
visible comparison of candidate methods for selected columns and an explicit
recommendation report. This is a difference in workflow and scope, not a claim
that Autoimpute lacks validation or diagnostics generally.

## miceforest

**Similar functions:** miceforest provides chained-equation multiple
imputation using LightGBM models and tools to inspect convergence and
imputation quality. See the [miceforest documentation](https://miceforest.readthedocs.io/en/latest/).

**Difference:** miceforest centers on iterative multiple imputation and
uncertainty across completed datasets. `missing-helper` evaluates candidate
single-imputation methods using artificially held-out observed values, then
returns a selected method and a compact score report. The approaches answer
different needs; single-imputation validation does not replace multiple
imputation when inferential uncertainty matters.

## Scope and limitations

- The package treats pandas `isna()` values as missing. Dataset-specific
  markers such as `?` must be normalized by the caller or a dataset-loading
  script before imputation.
- Method scores come from randomly masking observed values. This estimates
  performance under MCAR-style masking and cannot establish that naturally
  missing values are MCAR.
- RMSE is in the target's units. Candidate comparisons are meaningful within
  a target column; raw RMSE should not be ranked across differently scaled
  columns.
- The best score among tested candidates is only a recommendation for the
  tested data and metric. It does not guarantee the best reconstruction of
  values that were originally missing.
