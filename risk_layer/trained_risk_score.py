"""Trained aggregate account risk scoring for the R5 synthetic research layer."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import GradientBoostingClassifier


TARGET_DEFINITION = "y_stress = 1 if asset class is SMA 2 or NPA, otherwise 0"
IDENTIFIER_COLUMNS = {
    "account number", "account_number", "customer ID", "customer_id",
    "customer name", "customer_name", "borrowers address", "borrowers_address",
    "account_ref", "account_ref_source", "pincode",
}
LEAKAGE_COLUMNS = {
    "asset class", "asset_class", "npa_flag", "overdue_amount",
    "days_past_due", "days_past_due_at_reporting", "raw_stress_rate_observed",
    "p_g_diff_model_minus_obs", "observed_stress_label", "y_stress",
    "split", "snapshot_year", "reporting_date",
}

FORBIDDEN_PII_OUTPUT = {
    "customer name", "customer_name", "customer ID", "customer_id",
    "borrowers address", "borrowers_address", "account number", "account_number",
    "pincode",
}


def pseudonymise_account(account_number: object) -> str:
    """Create a keyed HMAC-SHA256 account_ref; no account value is retained."""
    value = "" if account_number is None or pd.isna(account_number) else str(account_number).strip()
    if not value:
        return ""
    key = os.environ.get("QWRF_PSEUDONYM_KEY", "")
    if len(key.encode("utf-8")) < 16:
        raise RuntimeError("QWRF_PSEUDONYM_KEY must be set to at least 16 bytes")
    digest = hmac.new(key.encode("utf-8"), value.encode("utf-8"), hashlib.sha256)
    return digest.hexdigest()[:16]


def source_row_fingerprint(row: pd.Series, columns: Iterable[str] | None = None) -> str:
    """Return a reproducible source-row fingerprint, not an account identifier."""
    source_columns = list(columns or [
        "reporting_date", "asset class", "account open date", "scheme code",
        "facility type", "agri sector", "sanction amount", "interest rate",
        "balance outstanding",
    ])
    payload = "\x1f".join(
        "" if column not in row or pd.isna(row[column]) else str(row[column]).strip()
        for column in source_columns
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def verify_account_alignment(source: pd.DataFrame, upstream: pd.DataFrame) -> dict:
    """Verify explicit stable-row linkage; row order is never accepted as identity."""
    source_cols = set(source.columns)
    upstream_cols = set(upstream.columns)
    id_candidates = ["account_ref", "synthetic_row_id", "source_row_id", "source_row_fingerprint"]
    source_id = next((c for c in id_candidates if c in source_cols), None)
    upstream_id = next((c for c in id_candidates if c in upstream_cols), None)
    if source_id is None or upstream_id is None:
        raise ValueError(
            "Unsafe account alignment: no common explicit stable identifier "
            "(account_ref, synthetic_row_id, source_row_id, or source_row_fingerprint)"
        )
    source_values = source[source_id].dropna().astype(str).str.strip()
    upstream_values = upstream[upstream_id].dropna().astype(str).str.strip()
    if source_values.empty or upstream_values.empty:
        raise ValueError("Account alignment cannot be verified for empty identifier columns")
    if source_values.duplicated().any() or upstream_values.duplicated().any():
        raise ValueError("Account alignment failed: stable identifiers are not unique")
    if len(source_values) != len(upstream_values) or set(source_values) != set(upstream_values):
        raise ValueError(
            "Account alignment failed: source and prediction identifiers/counts do not correspond"
        )
    return {
        "passed": True,
        "identifier": source_id,
        "source_rows": len(source),
        "prediction_rows": len(upstream),
    }


def build_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Construct only explicitly eligible, pre/post-leakage-safe model features."""
    df = frame.copy()
    df.columns = [str(c).strip() for c in df.columns]

    insurance_status: pd.Series | None = None
    if "insurance_start_date" in df and "insurance_end_date" in df:
        reporting = pd.to_datetime(df.get("reporting_date"), errors="coerce")
        start = pd.to_datetime(df["insurance_start_date"], errors="coerce")
        end = pd.to_datetime(df["insurance_end_date"], errors="coerce")
        insurance_status = pd.Series("uninsured", index=df.index)
        insured = df.get("crop_insurance_available", pd.Series("N", index=df.index)).astype(str).str.upper().eq("Y")
        insurance_status = insurance_status.mask(insured & (end >= reporting) & (start <= reporting), "insured_active")
        insurance_status = insurance_status.mask(insured & (end < reporting), "expired")
        insurance_status = insurance_status.mask(insured & (start > reporting), "pending")
        df["insurance_status"] = insurance_status
        df["insurance_gap"] = (~insured).astype(int)
        df["insurance_expired"] = (insurance_status == "expired").astype(int)

    excluded = IDENTIFIER_COLUMNS | LEAKAGE_COLUMNS
    numeric_aliases = {
        "outstanding_balance": "outstanding_exposure",
        "balance outstanding": "outstanding_exposure",
        "sanction_amount": "sanction_amount",
        "sanction amount": "sanction_amount",
        "interest_rate": "interest_rate",
        "rate of interest": "interest_rate",
        "loan_age_days": "loan_age_days",
    }
    for source, alias in numeric_aliases.items():
        if source in df.columns:
            df[alias] = pd.to_numeric(df[source], errors="coerce")

    eligible = set([
        "p", "scenario_adjusted_stress", "outstanding_exposure", "district_code",
        "district", "zone", "climate_zone", "agri_sector", "agri sector",
        "facility_type", "facility type", "scheme_code", "scheme code",
        "crop", "yield_anomaly_zscore", "loan_age_days", "interest_rate",
        "sanction_amount", "insurance_status", "insurance_gap", "insurance_expired",
    ])
    for column in df.columns:
        if re.match(r"^wx_.+_z$", str(column)):
            eligible.add(str(column))

    feature_columns = [
        c for c in df.columns
        if c in eligible and c not in excluded
        and c not in {"source_row_fingerprint", "synthetic_row_id", "source_row_id"}
    ]
    if not feature_columns:
        raise ValueError("No eligible model features were found")
    for column in feature_columns:
        if df[column].dtype == object:
            df[column] = df[column].replace("", np.nan)
    return df[feature_columns], feature_columns


def temporal_split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the Issue 52 temporal convention: 2015-2017 / 2018-2019."""
    if "year" not in frame.columns:
        if "snapshot_year" in frame.columns:
            frame = frame.assign(year=pd.to_numeric(frame["snapshot_year"], errors="coerce"))
        elif "reporting_date" in frame.columns:
            frame = frame.assign(year=pd.to_datetime(frame["reporting_date"], errors="coerce").dt.year)
        else:
            raise ValueError("Temporal split requires year, snapshot_year, or reporting_date")
    train = frame[frame["year"].isin([2015, 2016, 2017])].copy()
    test = frame[frame["year"].isin([2018, 2019])].copy()
    if train.empty or test.empty:
        raise ValueError("Temporal split is empty; required train/test years are unavailable")
    if set(train["year"]) & set(test["year"]):
        raise ValueError("Temporal split overlap detected")
    return train, test


def make_pipeline(feature_frame: pd.DataFrame, model_type: str = "logistic") -> Pipeline:
    numeric = feature_frame.select_dtypes(include=["number"]).columns.tolist()
    categorical = [c for c in feature_frame.columns if c not in numeric]
    transformers = []
    if numeric:
        transformers.append((
            "numeric",
            Pipeline([
                ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", StandardScaler()),
            ]),
            numeric,
        ))
    if categorical:
        transformers.append((
            "categorical",
            Pipeline([
                ("impute", SimpleImputer(strategy="constant", fill_value="__MISSING__", add_indicator=True)),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical,
        ))
    preprocessor = ColumnTransformer(transformers, remainder="drop")
    if model_type == "gradient_boosted":
        model = GradientBoostingClassifier(random_state=2026)
        return Pipeline([("preprocess", preprocessor), ("model", model)])
    model = LogisticRegression(max_iter=2000, random_state=2026)
    return Pipeline([("preprocess", preprocessor), ("model", model)])


def train_and_compare(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Train logistic and gradient-boosted models only on training data."""
    X_train_raw, features = build_features(train)
    X_test_raw, _ = build_features(test)
    if "asset class" in train:
        y_train = train["asset class"].astype(str).isin(["SMA 2", "NPA"]).astype(int)
        y_test = test["asset class"].astype(str).isin(["SMA 2", "NPA"]).astype(int)
    elif "y_stress" in train:
        y_train = pd.to_numeric(train["y_stress"], errors="coerce").fillna(0).astype(int)
        y_test = pd.to_numeric(test["y_stress"], errors="coerce").fillna(0).astype(int)
    else:
        raise ValueError("Training data lacks asset class or y_stress")

    results = {}
    logistic = make_pipeline(X_train_raw, "logistic")
    logistic.fit(X_train_raw, y_train)
    logistic_prob = logistic.predict_proba(X_test_raw)[:, 1]

    boosted = make_pipeline(X_train_raw, "gradient_boosted")
    boosted.fit(X_train_raw, y_train)
    boosted_prob = boosted.predict_proba(X_test_raw)[:, 1]

    def metrics(probability: np.ndarray) -> dict:
        pred = (np.asarray(probability) >= 0.5).astype(int)
        cm = confusion_matrix(y_test, pred, labels=[0, 1])
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, pred, labels=[0, 1], average="binary", zero_division=0
        )
        roc = None
        pr_auc = None
        if len(np.unique(y_test)) > 1:
            try:
                roc = float(roc_auc_score(y_test, probability))
            except Exception:
                roc = None
            try:
                pr_auc = float(average_precision_score(y_test, probability))
            except Exception:
                pr_auc = None
        return {
            "brier_score": float(brier_score_loss(y_test, probability)),
            "log_loss": float(log_loss(y_test, probability, labels=[0, 1])),
            "roc_auc": roc,
            "pr_auc": pr_auc,
            "accuracy_at_0_5": float(accuracy_score(y_test, pred)),
            "precision_at_0_5": float(precision),
            "recall_at_0_5": float(recall),
            "f1_at_0_5": float(f1),
            "confusion_matrix_labels": ["non_stress_0", "stress_1"],
            "confusion_matrix": cm.tolist(),
            "positive_rate": float(np.mean(y_test)),
            "predicted_positive_rate_at_0_5": float(np.mean(pred)),
        }

    results["logistic"] = {"probabilities": logistic_prob, "metrics": metrics(logistic_prob), "model": logistic}
    results["gradient_boosted"] = {"probabilities": boosted_prob, "metrics": metrics(boosted_prob), "model": boosted}

    # Fixed-weight baseline (transparent, not trained). Uses only available safe inputs.
    fixed = pd.Series(0.5, index=test.index, dtype=float)
    fixed_parts = []
    if "crop_insurance_available" in test.columns:
        fixed_parts.append((~test["crop_insurance_available"].astype(str).str.upper().eq("Y")).astype(float) * 0.2)
    for col in ["rate of interest", "interest_rate"]:
        if col in test.columns:
            v = pd.to_numeric(test[col], errors="coerce")
            denom = (v.max() - v.min()) if pd.notna(v.max()) and pd.notna(v.min()) and v.max() > v.min() else 1.0
            fixed_parts.append(((v - v.min()) / denom).fillna(0.5).clip(0, 1) * 0.2)
            break
    for col in ["balance outstanding", "outstanding_exposure"]:
        if col in test.columns:
            v = pd.to_numeric(test[col], errors="coerce")
            vmax = float(v.max()) if pd.notna(v.max()) and float(v.max()) > 0 else 1.0
            fixed_parts.append((v / vmax).fillna(0.5).clip(0, 1) * 0.1)
            break
    if fixed_parts:
        fixed = sum(fixed_parts)
        fixed = fixed.clip(0, 1)
    else:
        fixed = pd.Series(0.5, index=test.index, dtype=float)
    results["fixed_weight_baseline"] = {"probabilities": fixed.to_numpy(dtype=float), "metrics": metrics(fixed.to_numpy(dtype=float)), "model": None}

    if "p" in test.columns:
        p_baseline = pd.to_numeric(test["p"], errors="coerce")
        if p_baseline.notna().any():
            p_baseline = p_baseline.fillna(float(p_baseline.median()))
            results["p_only_baseline"] = {"probabilities": p_baseline.to_numpy(dtype=float), "metrics": metrics(p_baseline.to_numpy(dtype=float)), "model": None}

    rng = np.random.default_rng(2026)
    shuffled = y_train.to_numpy().copy()
    rng.shuffle(shuffled)
    control = make_pipeline(X_train_raw, "logistic")
    control.fit(X_train_raw, shuffled)
    control_prob = control.predict_proba(X_test_raw)[:, 1]
    results["shuffled_label_control"] = {
        "probabilities": control_prob,
        "metrics": metrics(control_prob),
        "model": control,
    }
    results["features"] = features
    results["y_test"] = y_test
    return results


def calibrate_model(model: Pipeline, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Fit a sigmoid calibration model with training-only cross-validation."""
    calibrated = CalibratedClassifierCV(estimator=model, method="sigmoid", cv=3)
    calibrated.fit(X_train, y_train)
    return calibrated


def fit_priority_thresholds(probabilities: np.ndarray) -> dict:
    """Fit data-derived Medium/High/Critical cutoffs from training probabilities."""
    probability = np.asarray(probabilities, dtype=float)
    probability = probability[np.isfinite(probability)]
    if probability.size == 0:
        raise ValueError("Cannot fit priority thresholds from empty probabilities")
    low_high = float(np.quantile(probability, 0.50))
    medium_high = float(np.quantile(probability, 0.75))
    high_critical = float(np.quantile(probability, 0.90))
    thresholds = sorted(set([low_high, medium_high, high_critical]))
    while len(thresholds) < 3:
        thresholds.append(min(1.0, thresholds[-1] + 1e-6))
    return {
        "Low_max": thresholds[0],
        "Medium_max": thresholds[1],
        "High_max": thresholds[2],
    }


def priority_class(probability: float, thresholds: dict) -> str:
    probability = float(probability)
    if probability <= thresholds["Low_max"]:
        return "Low"
    if probability <= thresholds["Medium_max"]:
        return "Medium"
    if probability <= thresholds["High_max"]:
        return "High"
    return "Critical"


def validate_scenario_weights(weights: Iterable[float]) -> bool:
    values = np.asarray(list(weights), dtype=float)
    if values.size == 0 or np.isnan(values).any() or (values < 0).any():
        raise ValueError("Scenario weights must be non-empty, finite and non-negative")
    if not np.isclose(values.sum(), 1.0, rtol=0.0, atol=1e-12):
        raise ValueError("Scenario weights must sum to one")
    return True


def _join_exposure_before_scoring(account_frame: pd.DataFrame, exposure_frame: pd.DataFrame) -> pd.DataFrame:
    """Join R1 account-level exposure before feature construction/prediction.

    Strict join: account_ref must exist on both sides, be unique, and fully matched.
    Exposure is never silently filled with zero.
    """
    if "account_ref" not in account_frame.columns:
        raise ValueError("Exposure join requires account_ref in scoring frame")
    if "account_ref" not in exposure_frame.columns:
        raise ValueError("Exposure join requires account_ref in exposure frame")

    left = account_frame.copy()
    right = exposure_frame.copy()
    left["account_ref"] = left["account_ref"].astype(str).str.strip()
    right["account_ref"] = right["account_ref"].astype(str).str.strip()
    if left["account_ref"].eq("").any() or left["account_ref"].isna().any():
        raise ValueError("Exposure join failed: scoring frame has missing account_ref")
    if right["account_ref"].eq("").any() or right["account_ref"].isna().any():
        raise ValueError("Exposure join failed: exposure frame has missing account_ref")
    if left["account_ref"].duplicated().any():
        raise ValueError("Exposure join failed: scoring frame account_ref values are not unique")
    if right["account_ref"].duplicated().any():
        raise ValueError("Exposure join failed: exposure frame account_ref values are not unique")

    required = ["account_ref", "exposure_balance_outstanding"]
    missing = [c for c in required if c not in right.columns]
    if missing:
        raise ValueError(f"Exposure join failed: exposure frame missing columns {missing}")

    keep_cols = [c for c in ["account_ref", "exposure_balance_outstanding", "district", "agri sector", "branch ID"] if c in right.columns]
    merged = left.merge(right[keep_cols], on="account_ref", how="left", validate="one_to_one", indicator=True)
    unmatched = merged.loc[merged["_merge"] != "both", "account_ref"].astype(str).tolist()
    if unmatched:
        raise ValueError(f"Exposure join failed: unmatched account_ref values (sample): {unmatched[:5]}")
    merged = merged.drop(columns=["_merge"])
    merged["outstanding_exposure"] = pd.to_numeric(merged["exposure_balance_outstanding"], errors="coerce")
    if merged["outstanding_exposure"].isna().any():
        raise ValueError("Exposure join failed: exposure_balance_outstanding contains missing/non-numeric values")
    return merged


def _extract_linear_model(model):
    if hasattr(model, "named_steps") and "model" in model.named_steps:
        return model
    if hasattr(model, "calibrated_classifiers_"):
        for cc in model.calibrated_classifiers_:
            est = getattr(cc, "estimator", None) or getattr(cc, "base_estimator", None)
            if est is not None and hasattr(est, "named_steps") and "model" in est.named_steps:
                return est
    return None


def _feature_contributions(model, features: pd.DataFrame) -> tuple[list[dict], str]:
    """Per-row linear log-odds contributions for logistic models.

    Uses transformed features (after imputation/scaling/one-hot encoding) and the
    base logistic coefficients: contribution_j = coef_j * x_transformed_j.
    For calibrated logistic models, this explains the pre-calibration linear
    component; Platt/sigmoid calibration is nonlinear, so contributions are an
    approximation to the final calibrated probability.
    """
    base = _extract_linear_model(model)
    if base is None or not hasattr(base, "named_steps"):
        return ([{"contributions_unavailable": "unsupported_model_type"}] * len(features), "unavailable_unsupported_model")
    pre = base.named_steps.get("preprocess")
    est = base.named_steps.get("model")
    if pre is None or est is None or not hasattr(est, "coef_"):
        return ([{"contributions_unavailable": "linear_coefficients_unavailable"}] * len(features), "unavailable_linear_coefficients")

    Xt = pre.transform(features)
    try:
        feature_names = pre.get_feature_names_out().tolist()
    except Exception:
        feature_names = [f"f{i}" for i in range(Xt.shape[1])]
    coef = np.asarray(est.coef_)[0]
    if hasattr(Xt, "toarray"):
        Xt = Xt.toarray()
    Xt = np.asarray(Xt, dtype=float)
    n = min(len(feature_names), Xt.shape[1], len(coef))
    rows = []
    for i in range(Xt.shape[0]):
        row = {feature_names[j]: float(coef[j] * Xt[i, j]) for j in range(n)}
        row["_intercept"] = float(est.intercept_[0]) if hasattr(est, "intercept_") else 0.0
        row["_contribution_type"] = "logistic_linear_log_odds_component"
        rows.append(row)
    method = "logistic_linear_log_odds_component_pre_calibration"
    if hasattr(model, "calibrated_classifiers_"):
        method = "calibrated_logistic_base_linear_log_odds_component_pre_calibration"
    return rows, method


def score_accounts(
    model,
    account_frame: pd.DataFrame,
    thresholds: dict,
    exposure_frame: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Generate account-level outputs and documented per-input contributions."""
    scoring_frame = account_frame.copy()
    if exposure_frame is not None:
        scoring_frame = _join_exposure_before_scoring(scoring_frame, exposure_frame)

    features, _feature_names = build_features(scoring_frame)
    probabilities = model.predict_proba(features)[:, 1]
    account_ref = scoring_frame["account_ref"] if "account_ref" in scoring_frame else pd.Series("", index=scoring_frame.index)
    rows = pd.DataFrame({
        "account_ref": account_ref.astype(str),
        "predicted_stress_probability": probabilities,
        "risk_score": np.clip(probabilities * 100.0, 0.0, 100.0),
    })
    rows["priority_class"] = [priority_class(p, thresholds) for p in probabilities]
    for column in ["district", "district_code", "zone", "climate_zone"]:
        if column in scoring_frame.columns:
            rows[column] = scoring_frame[column].values
    for column in ["outstanding_exposure", "insurance_gap", "insurance_expired", "insurance_status"]:
        if column in features.columns:
            rows[column] = features[column].values
    if "exposure_balance_outstanding" in scoring_frame.columns:
        rows["exposure"] = pd.to_numeric(scoring_frame["exposure_balance_outstanding"], errors="coerce").values
    elif "outstanding_exposure" in rows.columns:
        rows["exposure"] = rows["outstanding_exposure"].values

    contribution_rows, contribution_method = _feature_contributions(model, features)
    rows["contributions"] = [json.dumps(r, sort_keys=True) for r in contribution_rows]
    rows["contribution_method"] = contribution_method
    pii = set(rows.columns) & FORBIDDEN_PII_OUTPUT
    if pii:
        raise ValueError(f"PII columns are forbidden in account-level output: {sorted(pii)}")
    return rows


def aggregate_risk_by_group(account_scores: pd.DataFrame, group_columns: Iterable[str]) -> pd.DataFrame:
    """Aggregate exposure and risk metrics by one or more explicit group identifiers."""
    groups = [c for c in group_columns if c in account_scores.columns]
    if not groups:
        raise ValueError("No valid risk group identifiers were supplied")
    if "exposure" not in account_scores:
        account_scores = account_scores.assign(exposure=0.0)
    return (
        account_scores.groupby(groups, as_index=False, dropna=False)
        .agg(
            account_count=("account_ref", "count"),
            total_exposure=("exposure", "sum"),
            average_risk_score=("risk_score", "mean"),
            p_g=("predicted_stress_probability", "mean"),
        )
        .sort_values(groups)
        .reset_index(drop=True)
    )


def run_risk_pipeline(
    train_path: str | Path,
    test_path: str | Path,
    exposure_path: str | Path | None = None,
    output_dir: str | Path = "risk_layer/outputs",
) -> dict:
    """Run reproducible R5 training, test scoring, and output validation."""
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    if "year" not in train.columns:
        if "snapshot_year" in train.columns:
            train = train.assign(year=pd.to_numeric(train["snapshot_year"], errors="coerce"))
        elif "reporting_date" in train.columns:
            train = train.assign(year=pd.to_datetime(train["reporting_date"], errors="coerce").dt.year)
    if "year" not in test.columns:
        if "snapshot_year" in test.columns:
            test = test.assign(year=pd.to_numeric(test["snapshot_year"], errors="coerce"))
        elif "reporting_date" in test.columns:
            test = test.assign(year=pd.to_datetime(test["reporting_date"], errors="coerce").dt.year)
    if "year" not in train.columns:
        raise ValueError("Training split lost year column")
    train_years = set(pd.to_numeric(train["year"], errors="coerce").dropna().astype(int))
    test_years = set(pd.to_numeric(test["year"], errors="coerce").dropna().astype(int))
    if not train_years.issubset({2015, 2016, 2017}) or not test_years.issubset({2018, 2019}):
        raise ValueError("Temporal split contains years outside the 2015-2017 / 2018-2019 convention")

    # Prepare scoring frame identity first so R1 exposure can be joined before features/prediction.
    scoring_frame = test.copy()
    if "account_ref" not in scoring_frame.columns:
        if "account number" in scoring_frame.columns:
            scoring_frame["account_ref"] = scoring_frame["account number"].map(pseudonymise_account)
        elif "synthetic_row_id" in scoring_frame.columns:
            scoring_frame["account_ref"] = scoring_frame["synthetic_row_id"].astype(str)
        else:
            raise ValueError(
                "No account_ref or stable synthetic row identifier is available for account scoring"
            )
    if scoring_frame["account_ref"].isna().any() or scoring_frame["account_ref"].astype(str).str.strip().eq("").any():
        raise ValueError("Account linkage is unsafe: account_ref values are missing")
    if scoring_frame["account_ref"].astype(str).duplicated().any():
        raise ValueError("Account linkage is unsafe: account_ref values are duplicated")

    exposure = pd.read_csv(exposure_path) if exposure_path else None
    if exposure is not None:
        scoring_frame = _join_exposure_before_scoring(scoring_frame, exposure)
        # Join exposure to train too when the same account_ref exists (safe, explicit only).
        if "account number" in train.columns and "account_ref" not in train.columns:
            train = train.copy()
            train["account_ref"] = train["account number"].map(pseudonymise_account)
        if "account_ref" in train.columns:
            train_refs = set(train["account_ref"].astype(str).str.strip())
            exp_refs = set(exposure["account_ref"].astype(str).str.strip()) if "account_ref" in exposure.columns else set()
            if train_refs and train_refs.issubset(exp_refs):
                train = _join_exposure_before_scoring(train, exposure)
            else:
                missing = sorted(train_refs - exp_refs)[:5]
                raise ValueError(
                    "Exposure join failed: training accounts missing from R1 exposure export; "
                    f"provide exposure for all scored/train accounts (sample missing): {missing}"
                )

    X_train, features = build_features(train)
    y_train = (
        train["asset class"].astype(str).isin(["SMA 2", "NPA"]).astype(int)
        if "asset class" in train.columns
        else pd.to_numeric(train["y_stress"], errors="coerce").fillna(0).astype(int)
    )
    results = train_and_compare(train, test if exposure is None else scoring_frame)
    logistic = results["logistic"]["model"]
    logistic.fit(X_train, y_train)
    calibrated_model = calibrate_model(logistic, X_train, y_train)

    train_prob = calibrated_model.predict_proba(X_train)[:, 1]
    thresholds = fit_priority_thresholds(train_prob)

    account_scores = score_accounts(calibrated_model, scoring_frame, thresholds, exposure_frame=None)
    if (account_scores["risk_score"] < 0).any() or (account_scores["risk_score"] > 100).any():
        raise ValueError("Risk scores outside [0, 100]")
    allowed = {"Low", "Medium", "High", "Critical"}
    if not set(account_scores["priority_class"]).issubset(allowed):
        raise ValueError("Invalid priority class")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    account_scores.to_csv(out / "risk_scores_by_account_v1.csv", index=False)
    group_columns = [c for c in ["district", "district_code", "zone", "climate_zone"] if c in account_scores.columns]
    groups = aggregate_risk_by_group(account_scores, group_columns or ["district"]) if group_columns or "district" in account_scores.columns else pd.DataFrame()
    if not groups.empty:
        groups.to_csv(out / "risk_summary_by_group_v1.csv", index=False)

    config = {
        "target_definition": TARGET_DEFINITION,
        "dataset_version": "v5 (Issue #72 currently uses synthetic v6 upstream; v6 is unavailable on this branch)",
        "training_years": [2015, 2016, 2017],
        "test_years": [2018, 2019],
        "feature_list": features,
        "excluded_columns": sorted(IDENTIFIER_COLUMNS | LEAKAGE_COLUMNS),
        "model_type": "logistic_regression",
        "model_selection": {
            "selected_model": "logistic_regression",
            "selection_rule": "Selected before final test scoring for interpretability and stable calibrated probabilities; gradient-boosted comparison is reported on the fixed 2018-2019 test split but was not used for selection/tuning.",
            "test_set_used_for_selection": False,
        },
        "model_parameters": {"max_iter": 2000, "random_state": 2026},
        "calibration_method": "sigmoid calibration via CalibratedClassifierCV with 3 training-only folds",
        "class_thresholds": thresholds,
        "contribution_method": account_scores["contribution_method"].iloc[0] if len(account_scores) else "unavailable",
        "data_provenance": "Synthetic/public data only; upstream predictions are experimental.",
        "random_seeds": {"numpy": 2026, "model": 2026},
        "limitations": [
            "Association does not establish causation.",
            "Not an RBI/PNB asset classification or validated real-world default predictor.",
            "Issue #72 test-set model-selection limitation is documented upstream; this pipeline does not tune on test data.",
            "No account-level scenario-adjusted probability is constructed; p_s is unavailable.",
            "Scenario weights are design assumptions, not measured probabilities.",
            "Missing values are explicitly handled with median/category missing indicators; they are not treated as zero.",
            "If R1 exposure is supplied, it is joined by verified account_ref before feature construction; unmatched/duplicate refs fail loudly.",
        ],
    }
    (out / "risk_score_config_v1.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    metrics = {
        name: value["metrics"] for name, value in results.items()
        if isinstance(value, dict) and "metrics" in value
    }
    (out / "risk_model_metrics_v1.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    comparison_rows = []
    for name, value in metrics.items():
        row = {"model": name}
        row.update(value)
        comparison_rows.append(row)
    comparison = pd.DataFrame(comparison_rows)
    if not comparison.empty:
        sort_cols = [c for c in ["log_loss", "brier_score"] if c in comparison.columns]
        if sort_cols:
            comparison = comparison.sort_values(sort_cols, ascending=True)
    comparison.to_csv(out / "risk_model_baseline_comparison_v1.csv", index=False)
    (out / "risk_model_baseline_comparison_v1.json").write_text(comparison.to_json(orient="records", indent=2), encoding="utf-8")

    return {
        "account_scores": account_scores,
        "group_summary": groups,
        "thresholds": thresholds,
        "metrics": metrics,
        "features": features,
    }
