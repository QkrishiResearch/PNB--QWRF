"""Shared forward-chaining temporal splitter and split-leakage auditor (Issue #52)."""
from __future__ import annotations

from typing import Any
import pandas as pd

VALID_MODES = ("expanding", "fixed_origin", "explicit")


class LeakageError(ValueError):
    """Raised when temporal leakage, future peeking, or forbidden features are detected."""

    def __init__(self, message: str, *, violations: int = 1, items_checked: int = 0) -> None:
        super().__init__(message)
        self.violations = int(violations)
        self.items_checked = int(items_checked)


def _resolve_mode(validation_cfg: dict[str, Any]) -> str:
    mode = validation_cfg.get("mode")
    if mode is None:
        mode = "explicit" if "folds" in validation_cfg else "expanding"
    if mode not in VALID_MODES:
        raise ValueError(f"validation.mode must be one of {VALID_MODES}, got {mode!r}")
    return mode


def generate_folds(
    validation_cfg: dict[str, Any],
    years_with_targets: list[int] | set[int],
    all_years: list[int] | set[int],
) -> list[dict[str, Any]]:
    """Build forward-chaining fold specs from dataset years without future leakage."""
    sorted_all = sorted({int(y) for y in all_years})
    sorted_targets = sorted({int(y) for y in years_with_targets})
    if not sorted_targets:
        raise ValueError("No years with usable targets provided; cannot build folds.")

    mode = _resolve_mode(validation_cfg)
    if mode == "explicit":
        raw_folds = validation_cfg.get("folds")
        if not raw_folds:
            raise ValueError("mode 'explicit' requires a non-empty validation.folds list")
        return [
            {
                **f,
                "fold": int(f.get("fold", idx)),
                "train_years": sorted(int(y) for y in f["train_years"]),
                "test_year": int(f["test_year"]),
            }
            for idx, f in enumerate(raw_folds, start=1)
        ]

    if mode == "fixed_origin":
        if "train_end_year" not in validation_cfg:
            raise ValueError("mode 'fixed_origin' requires validation.train_end_year")
        train_end = int(validation_cfg["train_end_year"])
        train_years = [y for y in sorted_all if y <= train_end]
        test_years = [y for y in sorted_targets if y > train_end]
        if not train_years:
            raise ValueError(f"No data years <= train_end_year={train_end}")
        if not test_years:
            raise ValueError(f"No test years with targets > train_end_year={train_end}")
        return [
            {"fold": idx, "train_years": list(train_years), "test_year": ty}
            for idx, ty in enumerate(test_years, start=1)
        ]

    # expanding mode
    min_train = int(validation_cfg.get("min_train_years_with_targets", 1))
    first_test = validation_cfg.get("first_test_year")
    last_test = validation_cfg.get("last_test_year")
    folds = []
    for idx, ty in enumerate(sorted_targets):
        if idx < min_train:
            continue
        if first_test is not None and ty < int(first_test):
            continue
        if last_test is not None and ty > int(last_test):
            continue
        folds.append({
            "fold": len(folds) + 1,
            "train_years": [y for y in sorted_all if y < ty],
            "test_year": ty,
        })
    if not folds:
        raise ValueError("Expanding mode produced no valid folds.")
    return folds


def validate_folds(
    folds: list[dict[str, Any]],
    df_eval: pd.DataFrame,
    min_training_rows: int = 8,
    year_col: str = "year",
) -> list[dict[str, Any]]:
    """Validate that every fold is strictly forward-chaining and non-empty."""
    if not folds:
        raise ValueError("No folds to validate.")

    test_years = [int(f["test_year"]) for f in folds]
    if len(set(test_years)) != len(test_years):
        raise LeakageError(f"Duplicate test years across folds: {test_years}")

    summary = []
    for f in folds:
        fold_id = int(f["fold"])
        ty = int(f["test_year"])
        train_years = [int(y) for y in f["train_years"]]
        if not train_years:
            raise ValueError(f"Fold {fold_id} has empty train_years.")
        if max(train_years) >= ty:
            raise LeakageError(
                f"Temporal leakage in fold {fold_id}: max(train_years)={max(train_years)} leaks into test_year={ty}"
            )
        if ty in train_years:
            raise LeakageError(f"Temporal leakage in fold {fold_id}: test_year={ty} present in train_years")

        n_test = int((df_eval[year_col] == ty).sum())
        if n_test == 0:
            raise ValueError(f"Fold {fold_id}: test_year={ty} has no rows with targets.")

        train_df = df_eval[df_eval[year_col].isin(train_years)]
        if len(train_df) < min_training_rows:
            raise ValueError(
                f"Fold {fold_id}: only {len(train_df)} training rows (< {min_training_rows})."
            )

        summary.append({
            "fold": fold_id,
            "train_years": train_years,
            "test_year": ty,
            "n_train": int(len(train_df)),
            "n_test": n_test,
            "train_years_with_targets": sorted(int(y) for y in train_df[year_col].unique()),
        })
    return summary


def audit_prediction_splits(
    df_preds: pd.DataFrame,
    forecaster_name: str,
    year_col: str = "year",
    train_years_col: str | None = "train_years",
    fold_train_map: dict[int, list[int]] | None = None,
) -> dict[str, Any]:
    """Audit saved out-of-time predictions to confirm strictly train_years < test_year per row."""
    if df_preds.empty:
        raise ValueError(f"{forecaster_name}: prediction dataframe is empty.")
    if year_col not in df_preds.columns:
        raise ValueError(f"{forecaster_name}: missing year column {year_col!r}.")

    violations = 0
    checked_rows = 0

    if train_years_col and train_years_col in df_preds.columns:
        for row in df_preds[[year_col, train_years_col]].itertuples(index=False):
            ty = int(row[0])
            raw_tr = str(row[1])
            tr_years = [int(x) for x in raw_tr.split(";") if x.strip()]
            checked_rows += 1
            if not tr_years or max(tr_years) >= ty or ty in tr_years:
                violations += 1
    elif fold_train_map is not None and "fold" in df_preds.columns:
        for row in df_preds[[year_col, "fold"]].itertuples(index=False):
            ty = int(row[0])
            f_id = int(row[1])
            tr_years = fold_train_map.get(f_id, [])
            checked_rows += 1
            if not tr_years or max(tr_years) >= ty or ty in tr_years:
                violations += 1
    else:
        raise ValueError(f"{forecaster_name}: neither {train_years_col!r} nor fold_train_map available.")

    if violations > 0:
        raise LeakageError(
            f"{forecaster_name}: detected {violations} rows where train_years >= {year_col}.",
            violations=violations,
            items_checked=checked_rows,
        )

    return {
        "forecaster": forecaster_name,
        "check": "forward_chaining_split_audit",
        "rows_checked": checked_rows,
        "violations": violations,
        "passed": True,
    }
