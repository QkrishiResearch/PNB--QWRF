"""
Issue #72 — Tuned Multiclass & Ordinal Asset-Class Model Benchmark (v7 Dataset).

Compares feature_engineering_v1 vs. feature_engineering_v2 across:
  Track 1: 5-Class (Standard, SMA 0, SMA 1, SMA 2, NPA) + Merged 3-Class view + P(SMA 2)+P(NPA) calibration
  Track 2: Direct 3-Class (Standard, SMA, NPA)

All hyperparameter tuning uses 3-fold GroupKFold (grouped by snapshot_year) strictly on TRAIN (2015-2017).
TEST (2018-2019) is scored once after locking each model's best configuration.
The saved best model (and feature-engineering version) is chosen by TRAIN-only CV
log-loss; test metrics are reported but never used to choose.
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

THIS_DIR = Path(__file__).resolve().parent
ISSUE_DIR = THIS_DIR.parent
RESULTS_DIR = THIS_DIR / "results"
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from model_utils import (  # noqa: E402
    MAP_5_TO_3,
    ORDER_3,
    ORDER_5,
    OrdinalCascadeClassifier,
    evaluate_predictions,
    tune_via_group_cv,
)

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


def _rf_pipeline(params: dict, tree_feats: list[str], cat_cols: list[str]) -> Pipeline:
    num_cols = [c for c in tree_feats if c not in cat_cols]
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=True), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])
    return Pipeline([
        ("prep", prep),
        ("clf", RandomForestClassifier(
            n_estimators=200,
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            class_weight=params["class_weight"],
            random_state=42,
            n_jobs=1,
        )),
    ])


def run_track(target_mode: str, order: list[str]) -> tuple[pd.DataFrame, dict]:
    """Benchmark all models across feature_engineering_v1 and feature_engineering_v2."""
    n_classes = len(order)
    rows: list[dict] = []
    best_bundle: dict = {"cv_logloss": float("inf")}

    for fe_ver in ("feature_engineering_v1", "feature_engineering_v2"):
        xl_tr, xl_te, xt_tr, xt_te, lin_feats, tree_feats = load_fe_bundle(fe_ver)

        if target_mode == "5_class":
            y_tr = xl_tr["asset_class"].map(order.index).to_numpy()
            y_te = xl_te["asset_class"].map(order.index).to_numpy()
        else:
            y_tr = xl_tr["asset_class"].map(MAP_5_TO_3).map(order.index).to_numpy()
            y_te = xl_te["asset_class"].map(MAP_5_TO_3).map(order.index).to_numpy()

        groups = xl_tr["snapshot_year"].to_numpy()
        X_lin_tr, X_lin_te = xl_tr[lin_feats].to_numpy(), xl_te[lin_feats].to_numpy()
        X_tree_cat_tr, X_tree_cat_te, cat_cols = _prep_tree_cats(xt_tr, xt_te, tree_feats, as_int=False)
        X_tree_int_tr, X_tree_int_te, _ = _prep_tree_cats(xt_tr, xt_te, tree_feats, as_int=True)

        # 1. Majority-Class Empirical Prior Baseline
        priors = np.bincount(y_tr, minlength=n_classes) / len(y_tr)
        probs_maj = np.tile(priors, (len(y_te), 1))
        rows.append({
            "fe_version": fe_ver,
            "model": "MajorityPrior",
            "cv_logloss": np.nan,
            "best_params": "empirical_train_prior",
            **evaluate_predictions(y_te, probs_maj, n_classes),
        })

        # 2. Shuffled-Label Control (HistGBR on permuted y_train)
        y_shuf = np.random.default_rng(42).permutation(y_tr)
        clf_shuf = HistGradientBoostingClassifier(
            max_depth=4, learning_rate=0.05, l2_regularization=2.0, min_samples_leaf=40,
            max_iter=100, categorical_features="from_dtype", random_state=42,
        ).fit(X_tree_cat_tr, y_shuf)
        rows.append({
            "fe_version": fe_ver,
            "model": "ShuffledControl_HGB",
            "cv_logloss": np.nan,
            "best_params": "permuted_y_train",
            **evaluate_predictions(y_te, clf_shuf.predict_proba(X_tree_cat_te), n_classes),
        })

        # 3. Multinomial Logistic Regression (L2 tuned)
        bp, cv_ll, est = tune_via_group_cv(
            lambda p: LogisticRegression(C=p["C"], class_weight=p["class_weight"], max_iter=1000, random_state=42),
            {"C": [0.005, 0.01, 0.05, 0.1, 0.5], "class_weight": [None, "balanced"]},
            X_lin_tr, y_tr, groups, n_classes,
        )
        probs = est.predict_proba(X_lin_te)
        metrics = evaluate_predictions(y_te, probs, n_classes)
        rows.append({"fe_version": fe_ver, "model": "LogisticRegression", "cv_logloss": cv_ll, "best_params": json.dumps(bp), **metrics})
        if cv_ll < best_bundle["cv_logloss"]:
            best_bundle = {"cv_logloss": cv_ll, "log_loss": metrics["log_loss"], "model_name": "LogisticRegression", "fe_version": fe_ver, "est": est, "probs": probs, "y_te": y_te, "X_te": X_lin_te, "feats": lin_feats, "is_tree": False}

        # 4. Ordinal Cascade Classifier (Frank & Hall regularized binary logistic cascade)
        bp, cv_ll, est = tune_via_group_cv(
            lambda p: OrdinalCascadeClassifier(C=p["C"], random_state=42),
            {"C": [0.005, 0.01, 0.05, 0.1, 0.5]},
            X_lin_tr, y_tr, groups, n_classes,
        )
        probs = est.predict_proba(X_lin_te)
        metrics = evaluate_predictions(y_te, probs, n_classes)
        rows.append({"fe_version": fe_ver, "model": "OrdinalCascade", "cv_logloss": cv_ll, "best_params": json.dumps(bp), **metrics})
        if cv_ll < best_bundle["cv_logloss"]:
            best_bundle = {"cv_logloss": cv_ll, "log_loss": metrics["log_loss"], "model_name": "OrdinalCascade", "fe_version": fe_ver, "est": est, "probs": probs, "y_te": y_te, "X_te": X_lin_te, "feats": lin_feats, "is_tree": False}

        # 5. RandomForest (median imputer + OHE inside CV pipeline)
        print(f"  [{target_mode} | {fe_ver}] Tuning RandomForest...", flush=True)
        bp, cv_ll, est = tune_via_group_cv(
            lambda p: _rf_pipeline(p, tree_feats, cat_cols),
            {"max_depth": [4, 6, 8], "min_samples_leaf": [25, 50], "class_weight": [None]},
            X_tree_int_tr, y_tr, groups, n_classes,
        )
        probs = est.predict_proba(X_tree_int_te)
        metrics = evaluate_predictions(y_te, probs, n_classes)
        rows.append({"fe_version": fe_ver, "model": "RandomForest", "cv_logloss": cv_ll, "best_params": json.dumps(bp), **metrics})
        if cv_ll < best_bundle["cv_logloss"]:
            best_bundle = {"cv_logloss": cv_ll, "log_loss": metrics["log_loss"], "model_name": "RandomForest", "fe_version": fe_ver, "est": est, "probs": probs, "y_te": y_te, "X_te": X_tree_int_te, "feats": tree_feats, "is_tree": True}

        # 6. HistGradientBoostingClassifier (native NaN + categorical)
        print(f"  [{target_mode} | {fe_ver}] Tuning HistGBR...", flush=True)
        bp, cv_ll, est = tune_via_group_cv(
            lambda p: HistGradientBoostingClassifier(
                max_iter=120, max_depth=p["max_depth"], learning_rate=p["learning_rate"],
                l2_regularization=p["l2"], min_samples_leaf=p["min_samples_leaf"],
                categorical_features="from_dtype", random_state=42,
            ),
            {"max_depth": [3, 4], "learning_rate": [0.04], "l2": [2.0, 10.0], "min_samples_leaf": [30, 60]},
            X_tree_cat_tr, y_tr, groups, n_classes,
        )
        probs = est.predict_proba(X_tree_cat_te)
        metrics = evaluate_predictions(y_te, probs, n_classes)
        rows.append({"fe_version": fe_ver, "model": "HistGBR", "cv_logloss": cv_ll, "best_params": json.dumps(bp), **metrics})
        if cv_ll < best_bundle["cv_logloss"]:
            best_bundle = {"cv_logloss": cv_ll, "log_loss": metrics["log_loss"], "model_name": "HistGBR", "fe_version": fe_ver, "est": est, "probs": probs, "y_te": y_te, "X_te": X_tree_cat_te, "feats": tree_feats, "is_tree": True}

        # 7. XGBoost (native NaN + enable_categorical=True)
        print(f"  [{target_mode} | {fe_ver}] Tuning XGBoost...", flush=True)
        bp, cv_ll, est = tune_via_group_cv(
            lambda p: XGBClassifier(
                n_estimators=100, max_depth=p["max_depth"], learning_rate=p["learning_rate"],
                reg_alpha=p["reg_alpha"], reg_lambda=p["reg_lambda"],
                subsample=0.8, colsample_bytree=0.8, enable_categorical=True,
                tree_method="hist", eval_metric="mlogloss", n_jobs=1, random_state=42,
            ),
            {"max_depth": [2, 3], "learning_rate": [0.05], "reg_alpha": [1.0], "reg_lambda": [5.0, 15.0]},
            X_tree_cat_tr, y_tr, groups, n_classes,
        )
        probs = est.predict_proba(X_tree_cat_te)
        metrics = evaluate_predictions(y_te, probs, n_classes)
        rows.append({"fe_version": fe_ver, "model": "XGBoost", "cv_logloss": cv_ll, "best_params": json.dumps(bp), **metrics})
        if cv_ll < best_bundle["cv_logloss"]:
            best_bundle = {"cv_logloss": cv_ll, "log_loss": metrics["log_loss"], "model_name": "XGBoost", "fe_version": fe_ver, "est": est, "probs": probs, "y_te": y_te, "X_te": X_tree_cat_te, "feats": tree_feats, "is_tree": True}

        # 8. CatBoost (native cat_features + NaN)
        print(f"  [{target_mode} | {fe_ver}] Tuning CatBoost...", flush=True)
        bp, cv_ll, est = tune_via_group_cv(
            lambda p: CatBoostClassifier(
                iterations=100, depth=p["depth"], learning_rate=p["learning_rate"],
                l2_leaf_reg=p["l2_leaf_reg"], cat_features=cat_cols,
                one_hot_max_size=25, thread_count=1, random_seed=42, verbose=0, allow_writing_files=False,
            ),
            {"depth": [3, 4], "learning_rate": [0.05], "l2_leaf_reg": [5.0, 15.0]},
            X_tree_int_tr, y_tr, groups, n_classes,
        )
        probs = est.predict_proba(X_tree_int_te)
        metrics = evaluate_predictions(y_te, probs, n_classes)
        rows.append({"fe_version": fe_ver, "model": "CatBoost", "cv_logloss": cv_ll, "best_params": json.dumps(bp), **metrics})
        if cv_ll < best_bundle["cv_logloss"]:
            best_bundle = {"cv_logloss": cv_ll, "log_loss": metrics["log_loss"], "model_name": "CatBoost", "fe_version": fe_ver, "est": est, "probs": probs, "y_te": y_te, "X_te": X_tree_int_te, "feats": tree_feats, "is_tree": True}

    res_df = pd.DataFrame(rows).sort_values(["fe_version", "log_loss"]).reset_index(drop=True)
    return res_df, best_bundle


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Running Track 1: 5-Class Asset-Class Benchmark (v1 vs v2)...")
    df_5, best_5 = run_track("5_class", ORDER_5)
    df_5.to_csv(RESULTS_DIR / "benchmark_5class_v1_vs_v2.csv", index=False)
    print(df_5[["fe_version", "model", "cv_logloss", "accuracy", "macro_f1", "log_loss", "qwk", "stress_roc_auc", "merged_3c_acc", "merged_3c_macro_f1"]].round(4).to_string(index=False))

    print("\nRunning Track 2: Direct 3-Class (Standard / SMA / NPA) Benchmark (v1 vs v2)...")
    df_3, best_3 = run_track("3_class", ORDER_3)
    df_3.to_csv(RESULTS_DIR / "benchmark_3class_v1_vs_v2.csv", index=False)
    print(df_3[["fe_version", "model", "cv_logloss", "accuracy", "macro_f1", "log_loss", "qwk", "npa_f1", "npa_roc_auc"]].round(4).to_string(index=False))

    # Save best model predictions & permutation importances
    for tag, best, order in [("5class", best_5, ORDER_5), ("3class", best_3, ORDER_3)]:
        joblib.dump(best["est"], RESULTS_DIR / f"best_{tag}_model.joblib")
        pred_df = pd.DataFrame(best["probs"], columns=[f"prob_{c}" for c in order])
        pred_df["y_true"] = [order[i] for i in best["y_te"]]
        pred_df["y_pred"] = [order[i] for i in best["probs"].argmax(axis=1)]
        if tag == "5class":
            pred_df["p_stress_sma2_npa"] = best["probs"][:, 3] + best["probs"][:, 4]
        y_true_5 = [ORDER_5[i] for i in best_5["y_te"]]  # raw 5-class labels, same rows for both tracks
        pred_df = pd.concat(
            [pred_df, prediction_link_columns(len(pred_df), best["fe_version"], bool(best["is_tree"]), y_true=y_true_5)],
            axis=1,
        )
        pred_df.to_csv(RESULTS_DIR / f"best_model_test_predictions_{tag}.csv", index=False)

        pi = permutation_importance(
            best["est"], best["X_te"], best["y_te"], n_repeats=10, random_state=42, scoring="neg_log_loss"
        )
        pd.DataFrame({
            "feature": best["feats"],
            "perm_importance_logloss": pi.importances_mean,
            "std": pi.importances_std,
        }).sort_values("perm_importance_logloss", ascending=False).to_csv(
            RESULTS_DIR / f"feature_importance_best_{tag}.csv", index=False
        )
        print(f"\n[BEST {tag.upper()} by CV] {best['model_name']} on {best['fe_version']} | CV LogLoss={best['cv_logloss']:.4f} | Test LogLoss={best['log_loss']:.4f}")

    print(f"\n[SAVED] All Issue #72 model benchmark deliverables in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
