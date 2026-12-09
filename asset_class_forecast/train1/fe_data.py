"""Side-effect-free data helpers shared by #72 training and downstream users (e.g. C5).

Moved out of train_benchmark.py so importing them does not pull in the model
libraries or set process-wide thread limits. train_benchmark.py re-exports them.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
ISSUE_DIR = THIS_DIR.parent

TREE_CAT_CANDIDATES = {"climate_zone", "circle", "crop"}

# Non-identifying loan attributes written next to each test prediction so downstream
# consumers (#74 risk_ear) can join predictions to the portfolio by key instead of row
# order. Together they are unique in the v7 test set. No names, addresses, customer IDs
# or account numbers are written.
TEST_DATA_PATH = ISSUE_DIR / "v7_dataset" / "results" / "synthetic_training_v7_test.csv"
PREDICTION_LINK_COLUMNS = ["snapshot_year", "branch ID", "sanction amount", "rate of interest", "loan_age_days"]


def prediction_link_columns(
    n_rows: int,
    fe_version: str,
    is_tree: bool,
    y_true: list[str] | None = None,
    test_path: Path = TEST_DATA_PATH,
) -> pd.DataFrame:
    """Return PREDICTION_LINK_COLUMNS for the test rows, checked against the matrix
    the selected model was actually scored on (its FE version and matrix type).

    Checks before the columns are attached:
      * the selected matrix has the same rows as the raw test set: raw loan attributes
        on the tree matrix (sanction amount, loan age, rate, year), year and class on
        the linear matrix, and tree vs linear of the same version row for row;
      * the predictions' own y_true sequence equals the raw asset class.
    """
    raw = pd.read_csv(test_path)
    if len(raw) != n_rows:
        raise ValueError(f"Test set has {len(raw)} rows but predictions have {n_rows}.")
    fe_dir = ISSUE_DIR / fe_version
    tree_te = pd.read_csv(fe_dir / "transformed_test_tree.csv")
    for col in ("sanction amount", "loan_age_days", "rate of interest", "snapshot_year"):
        if not np.array_equal(tree_te[col].to_numpy(), raw[col].to_numpy()):
            raise ValueError(f"{fe_version} tree test matrix is not in test-set row order (column {col!r}).")
    if not np.array_equal(tree_te["asset_class"].astype(str).to_numpy(), raw["asset class"].astype(str).to_numpy()):
        raise ValueError(f"{fe_version} tree test matrix labels differ from the test set.")
    if not is_tree:
        lin_te = pd.read_csv(fe_dir / "transformed_test_linear.csv")
        for col in ("snapshot_year", "asset_class"):
            if not np.array_equal(lin_te[col].astype(str).to_numpy(), tree_te[col].astype(str).to_numpy()):
                raise ValueError(f"{fe_version} linear test matrix is not in the same row order as its tree matrix ({col!r}).")
    if y_true is not None and list(map(str, y_true)) != raw["asset class"].astype(str).tolist():
        raise ValueError("Prediction y_true sequence differs from the test-set asset class.")
    link = raw[PREDICTION_LINK_COLUMNS].reset_index(drop=True)
    if link.duplicated().any():
        raise ValueError("Prediction link columns are not unique in the test set.")
    return link


def load_fe_bundle(fe_version: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    """Load train/test linear & tree matrices for v1 or v2 without hardcoding feature names."""
    fe_dir = ISSUE_DIR / fe_version
    xl_tr = pd.read_csv(fe_dir / "transformed_train_linear.csv")
    xl_te = pd.read_csv(fe_dir / "transformed_test_linear.csv")
    xt_tr = pd.read_csv(fe_dir / "transformed_train_tree.csv")
    xt_te = pd.read_csv(fe_dir / "transformed_test_tree.csv")

    lin_feats = [c for c in xl_tr.columns if c not in ("asset_class", "snapshot_year")]
    tree_feats = [c for c in xt_tr.columns if c not in ("asset_class", "snapshot_year")]
    return xl_tr, xl_te, xt_tr, xt_te, lin_feats, tree_feats


def _prep_tree_cats(tr_df: pd.DataFrame, te_df: pd.DataFrame, tree_feats: list[str], as_int: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Prepare categorical columns consistently for tree learners."""
    X_tr = tr_df[tree_feats].copy()
    X_te = te_df[tree_feats].copy()
    cat_cols = [c for c in tree_feats if c in TREE_CAT_CANDIDATES]
    for c in cat_cols:
        if as_int:
            X_tr[c] = X_tr[c].astype(int)
            X_te[c] = X_te[c].astype(int)
        else:
            cats = sorted(X_tr[c].dropna().unique())
            X_tr[c] = pd.Categorical(X_tr[c], categories=cats)
            X_te[c] = pd.Categorical(X_te[c], categories=cats)
    return X_tr, X_te, cat_cols
