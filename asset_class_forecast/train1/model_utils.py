"""Shared model utilities, ordinal cascade, CV tuner, and evaluation metrics for Issue #72."""
from __future__ import annotations

from itertools import product
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    cohen_kappa_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

ORDER_5 = ["Standard", "SMA 0", "SMA 1", "SMA 2", "NPA"]
ORDER_3 = ["Standard", "SMA", "NPA"]
MAP_5_TO_3 = {"Standard": "Standard", "SMA 0": "SMA", "SMA 1": "SMA", "SMA 2": "SMA", "NPA": "NPA"}


class OrdinalCascadeClassifier:
    """
    Frank & Hall (2001) ordinal classification cascade for ordered classes 0..K-1.
    Fits K-1 binary logistic classifiers for P(y >= k) and derives normalized class probabilities.
    """

    def __init__(self, C: float = 0.05, class_weight: str | None = None, max_iter: int = 1000, random_state: int = 42):
        self.C = C
        self.class_weight = class_weight
        self.max_iter = max_iter
        self.random_state = random_state
        self.classifiers_: list[LogisticRegression] = []
        self.n_classes_: int = 0

    def fit(self, X: np.ndarray | pd.DataFrame, y: np.ndarray) -> "OrdinalCascadeClassifier":
        y_arr = np.asarray(y, dtype=int)
        self.n_classes_ = int(y_arr.max()) + 1
        self.classifiers_ = []
        for k in range(1, self.n_classes_):
            y_bin = (y_arr >= k).astype(int)
            clf = LogisticRegression(
                C=self.C,
                class_weight=self.class_weight,
                max_iter=self.max_iter,
                random_state=self.random_state,
            )
            clf.fit(X, y_bin)
            self.classifiers_.append(clf)
        return self

    def predict_proba(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        n = len(X)
        cum_ge = np.column_stack([clf.predict_proba(X)[:, 1] for clf in self.classifiers_])
        probs = np.zeros((n, self.n_classes_), dtype=float)
        probs[:, 0] = 1.0 - cum_ge[:, 0]
        for k in range(1, self.n_classes_ - 1):
            probs[:, k] = cum_ge[:, k - 1] - cum_ge[:, k]
        probs[:, self.n_classes_ - 1] = cum_ge[:, self.n_classes_ - 2]
        probs = np.clip(probs, 1e-7, 1.0)
        probs /= probs.sum(axis=1, keepdims=True)
        return probs

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)


def tune_via_group_cv(
    builder: Callable[[dict[str, Any]], Any],
    param_grid: dict[str, list[Any]],
    X_tr: pd.DataFrame | np.ndarray,
    y_tr: np.ndarray,
    groups: np.ndarray,
    n_classes: int,
    fit_kwargs_fn: Callable[[pd.DataFrame | np.ndarray, np.ndarray], dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], float, Any]:
    """
    Select hyperparameters strictly via GroupKFold (grouped by snapshot_year)
    minimizing mean validation log-loss, then refit on full training set.
    """
    keys = list(param_grid.keys())
    combos = [dict(zip(keys, vals)) for vals in product(*(param_grid[k] for k in keys))]
    gkf = GroupKFold(n_splits=len(np.unique(groups)))

    best_params: dict[str, Any] = combos[0]
    best_loss = float("inf")

    for params in combos:
        fold_losses = []
        for tr_idx, va_idx in gkf.split(X_tr, y_tr, groups):
            X_f_tr = X_tr.iloc[tr_idx] if isinstance(X_tr, pd.DataFrame) else X_tr[tr_idx]
            X_f_va = X_tr.iloc[va_idx] if isinstance(X_tr, pd.DataFrame) else X_tr[va_idx]
            y_f_tr, y_f_va = y_tr[tr_idx], y_tr[va_idx]

            est = builder(params)
            if fit_kwargs_fn is not None:
                est.fit(X_f_tr, y_f_tr, **fit_kwargs_fn(X_f_va, y_f_va))
            else:
                est.fit(X_f_tr, y_f_tr)
            probs_va = est.predict_proba(X_f_va)
            fold_losses.append(log_loss(y_f_va, probs_va, labels=list(range(n_classes))))

        mean_loss = float(np.mean(fold_losses))
        if mean_loss < best_loss:
            best_loss = mean_loss
            best_params = params

    final_est = builder(best_params)
    final_est.fit(X_tr, y_tr)
    return best_params, best_loss, final_est


def evaluate_predictions(y_true: np.ndarray, probs: np.ndarray, n_classes: int) -> dict[str, float]:
    """Compute classification, calibration, ordinal, and business-risk metrics."""
    preds = probs.argmax(axis=1)
    out: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, preds)),
        "macro_f1": float(f1_score(y_true, preds, average="macro")),
        "log_loss": float(log_loss(y_true, probs, labels=list(range(n_classes)))),
        "ordinal_mae": float(mean_absolute_error(y_true, preds)),
        "qwk": float(cohen_kappa_score(y_true, preds, weights="quadratic")),
    }
    if n_classes == 5:
        y_stress = np.isin(y_true, [3, 4]).astype(int)
        p_stress = probs[:, 3] + probs[:, 4]
        out["stress_roc_auc"] = float(roc_auc_score(y_stress, p_stress))
        out["stress_brier"] = float(brier_score_loss(y_stress, p_stress))

        # Merged 3-class view: Standard(0), SMA(1+2+3), NPA(4)
        y_3 = np.where(y_true == 0, 0, np.where(y_true == 4, 2, 1))
        probs_3 = np.column_stack([probs[:, 0], probs[:, 1] + probs[:, 2] + probs[:, 3], probs[:, 4]])
        preds_3 = probs_3.argmax(axis=1)
        out["merged_3c_acc"] = float(accuracy_score(y_3, preds_3))
        out["merged_3c_macro_f1"] = float(f1_score(y_3, preds_3, average="macro"))
        out["merged_3c_log_loss"] = float(log_loss(y_3, probs_3, labels=[0, 1, 2]))
    elif n_classes == 3:
        y_npa = (y_true == 2).astype(int)
        p_npa = probs[:, 2]
        out["npa_roc_auc"] = float(roc_auc_score(y_npa, p_npa))
        f1_per_cls = f1_score(y_true, preds, average=None, labels=[0, 1, 2])
        out["npa_f1"] = float(f1_per_cls[2])
    return out
