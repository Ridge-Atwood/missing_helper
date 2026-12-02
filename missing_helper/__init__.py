"""Public API for missing-helper.

Only the six documented user-facing functions are exported from the package
root. Lower-level implementations remain in the internal ``fill_nas`` module.
"""

from .fill_nas import (
    detect_variable_type,
    evaluate_methods,
    get_candidate_method,
    impute_dataframe,
    select_best_method,
    summarize_missingness,
)

__version__ = "0.1.0"

__all__ = [
    "summarize_missingness",
    "detect_variable_type",
    "get_candidate_method",
    "evaluate_methods",
    "select_best_method",
    "impute_dataframe",
]

# A relative import registers the implementation module on the package object.
# Remove that root attribute so ordinary ``import missing_helper as mh`` users
# see the documented API instead of the implementation module in autocomplete.
del fill_nas
