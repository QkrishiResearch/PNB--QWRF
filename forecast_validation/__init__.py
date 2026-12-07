"""Shared time-aware validation harness for Issue #49, #50, and #51 forecasters (Issue #52)."""

from forecast_validation.splitter import (
    LeakageError,
    audit_prediction_splits,
    generate_folds,
    validate_folds,
)
from forecast_validation.leakage_checks import (
    assert_feature_selection_train_only,
    assert_normal_estimation_train_only,
    assert_scaler_train_only,
    audit_all_forecaster_leakage,
    verify_horizon_prefixes,
    verify_no_forbidden_features,
)
from forecast_validation.metrics import (
    check_interval_integrity,
    compute_interval_coverage,
    compute_mae,
    compute_rmse,
    compute_skill_pct,
    evaluate_all_forecasters,
)
from forecast_validation.sample_flags import compute_crop_sample_flags

__all__ = [
    "LeakageError",
    "generate_folds",
    "validate_folds",
    "audit_prediction_splits",
    "assert_feature_selection_train_only",
    "assert_scaler_train_only",
    "assert_normal_estimation_train_only",
    "verify_horizon_prefixes",
    "verify_no_forbidden_features",
    "audit_all_forecaster_leakage",
    "compute_mae",
    "compute_rmse",
    "compute_skill_pct",
    "check_interval_integrity",
    "compute_interval_coverage",
    "evaluate_all_forecasters",
    "compute_crop_sample_flags",
]
