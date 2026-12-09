"""Trained aggregate account risk scoring for the R5 synthetic research layer."""

from __future__ import annotations

import hashlib
import json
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

from risk_layer.exposure_aggregation import (
    IRULE_30DAY_WINDOW,
    _classify_insurance,
    _pseudonymise_account,
    _validate_insurance_record,
)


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
    """Keyed HMAC-SHA256 account_ref, using the single R1/R2 implementation.

    Missing values (None/NaN) map to an empty reference instead of hashing "nan".
    """
    if account_number is None or (not isinstance(account_number, str) and pd.isna(account_number)):
        return ""
    return _pseudonymise_account(str(account_number))


INSURANCE_GAP_STATUSES = {"uninsured", "expired", "pending", "expiring_within_30_days"}
INVALID_INSURANCE_STATUS = "invalid_insurance_record"


def _text(value: object) -> str:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return ""
    return str(value).strip()


def r2_insurance_status(row: pd.Series) -> str:
    """Classify one row with the R2 rules, so R5 and R2 never disagree.

    Records that R2 would reject (blank flag, missing or invalid dates, start
    after end, invalid reporting date) get ``invalid_insurance_record`` instead
    of being treated as uninsured.
    """
    flag = _text(row.get("crop_insurance_available"))
    start = _text(row.get("insurance_start_date"))
    end = _text(row.get("insurance_end_date"))
    reporting = _text(row.get("reporting_date"))
    if _validate_insurance_record(flag, start, end) is not None:
        return INVALID_INSURANCE_STATUS
    status, _ = _classify_insurance(flag, start, end, reporting, IRULE_30DAY_WINDOW)
    return status if status is not None else INVALID_INSURANCE_STATUS


def stress_labels(frame: pd.DataFrame) -> pd.Series:
    """Return y_stress (SMA 2 or NPA) and refuse missing labels instead of imputing 0."""
    if "asset class" in frame.columns:
        raw = frame["asset class"]
        missing = raw.isna() | raw.astype(str).str.strip().eq("")
        if missing.any():
            raise ValueError(f"{int(missing.sum())} rows have a missing asset class; labels are never imputed")
        return raw.astype(str).str.strip().isin(["SMA 2", "NPA"]).astype(int)
    if "y_stress" in frame.columns:
        values = pd.to_numeric(frame["y_stress"], errors="coerce")
        if values.isna().any() or not values.isin([0, 1]).all():
            raise ValueError("y_stress must be 0 or 1 on every row; labels are never imputed")
        return values.astype(int)
    raise ValueError("Training data lacks asset class or y_stress")


def binary_metrics(y_true: pd.Series, probability: np.ndarray) -> dict:
    """Threshold and probability metrics for one model on one evaluation set."""
    probability = np.asarray(probability, dtype=float)
    pred = (probability >= 0.5).astype(int)
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, pred, labels=[0, 1], average="binary", zero_division=0
    )
    roc = None
    pr_auc = None
    if len(np.unique(y_true)) > 1:
        roc = float(roc_auc_score(y_true, probability))
        pr_auc = float(average_precision_score(y_true, probability))
    return {
        "brier_score": float(brier_score_loss(y_true, probability)),
        "log_loss": float(log_loss(y_true, probability, labels=[0, 1])),
        "roc_auc": roc,
        "pr_auc": pr_auc,
        "accuracy_at_0_5": float(accuracy_score(y_true, pred)),
        "precision_at_0_5": float(precision),
        "recall_at_0_5": float(recall),
        "f1_at_0_5": float(f1),
        "confusion_matrix_labels": ["non_stress_0", "stress_1"],
        "confusion_matrix": cm.tolist(),
        "positive_rate": float(np.mean(y_true)),
        "predicted_positive_rate_at_0_5": float(np.mean(pred)),
    }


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

    insurance_columns = {"crop_insurance_available", "insurance_start_date", "insurance_end_date"}
    if insurance_columns <= set(df.columns):
        status = df.apply(r2_insurance_status, axis=1).astype(str)
        df["insurance_status"] = status
        # Gap = roadmap coverage-gap statuses. Invalid records stay missing (NaN)
        # so the imputer's missing indicator carries them; they are not "no gap".
        gap = status.isin(INSURANCE_GAP_STATUSES).astype(float)
        gap[status == INVALID_INSURANCE_STATUS] = np.nan
        df["insurance_gap"] = gap
        expired = (status == "expired").astype(float)
        expired[status == INVALID_INSURANCE_STATUS] = np.nan
        df["insurance_expired"] = expired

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
        "outstanding_exposure", "district_code",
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
    y_train = stress_labels(train)
    y_test = stress_labels(test)

    results = {}
    logistic = make_pipeline(X_train_raw, "logistic")
    logistic.fit(X_train_raw, y_train)
    logistic_prob = logistic.predict_proba(X_test_raw)[:, 1]

    boosted = make_pipeline(X_train_raw, "gradient_boosted")
    boosted.fit(X_train_raw, y_train)
    boosted_prob = boosted.predict_proba(X_test_raw)[:, 1]

    def metrics(probability: np.ndarray) -> dict:
        return binary_metrics(y_test, probability)

    results["logistic"] = {"probabilities": logistic_prob, "metrics": metrics(logistic_prob), "model": logistic}
    results["gradient_boosted"] = {"probabilities": boosted_prob, "metrics": metrics(boosted_prob), "model": boosted}

    # Fixed-weight baseline (transparent, not trained). Scaling statistics come
    # from the training split only, so the test set never shapes the baseline.
    fixed = pd.Series(0.5, index=test.index, dtype=float)
    fixed_parts = []
    if "crop_insurance_available" in test.columns:
        fixed_parts.append((~test["crop_insurance_available"].astype(str).str.upper().eq("Y")).astype(float) * 0.2)
    for col in ["rate of interest", "interest_rate"]:
        if col in test.columns and col in train.columns:
            ref = pd.to_numeric(train[col], errors="coerce")
            v = pd.to_numeric(test[col], errors="coerce")
            lo, hi = ref.min(), ref.max()
            denom = (hi - lo) if pd.notna(lo) and pd.notna(hi) and hi > lo else 1.0
            if v.isna().any():
                raise ValueError(f"Fixed-weight rule: {int(v.isna().sum())} test rows lack {col!r}; values are never invented")
            fixed_parts.append(((v - lo) / denom).clip(0, 1) * 0.2)
            break
    for col in ["balance outstanding", "outstanding_exposure"]:
        if col in test.columns and col in train.columns:
            ref = pd.to_numeric(train[col], errors="coerce")
            v = pd.to_numeric(test[col], errors="coerce")
            vmax = float(ref.max()) if pd.notna(ref.max()) and float(ref.max()) > 0 else 1.0
            if v.isna().any():
                raise ValueError(f"Fixed-weight rule: {int(v.isna().sum())} test rows lack {col!r}; values are never invented")
            fixed_parts.append((v / vmax).clip(0, 1) * 0.1)
            break
    if fixed_parts:
        fixed = sum(fixed_parts)
        fixed = fixed.clip(0, 1)
    else:
        fixed = pd.Series(0.5, index=test.index, dtype=float)
    results["fixed_weight_baseline"] = {"probabilities": fixed.to_numpy(dtype=float), "metrics": metrics(fixed.to_numpy(dtype=float)), "model": None}

    if "p" in test.columns:
        # Upstream (#72) stress probability, evaluated as a comparison only; it is
        # never a model feature. It is evaluated only when every test row has p:
        # missing p is never filled in.
        p_baseline = pd.to_numeric(test["p"], errors="coerce")
        if p_baseline.notna().all():
            results["p_only_baseline"] = {"probabilities": p_baseline.to_numpy(dtype=float), "metrics": metrics(p_baseline.to_numpy(dtype=float)), "model": None}
        else:
            results["p_only_baseline_skipped"] = f"{int(p_baseline.isna().sum())} test rows lack p; not evaluated (no imputation)"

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
        "model_stress_score": np.clip(probabilities * 100.0, 0.0, 100.0),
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
        # Missing exposure is unknown, not zero.
        account_scores = account_scores.assign(exposure=np.nan)
    return (
        account_scores.groupby(groups, as_index=False, dropna=False)
        .agg(
            account_count=("account_ref", "count"),
            total_exposure=("exposure", lambda s: s.sum(min_count=len(s))),
            average_model_stress_score=("model_stress_score", "mean"),
            p_g=("predicted_stress_probability", "mean"),
        )
        .sort_values(groups)
        .reset_index(drop=True)
    )


def _sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _dataset_version(train_path: str | Path, test_path: str | Path) -> str:
    """Infer the dataset version from file names; never hardcode it."""
    found = {m.group(0) for p in (train_path, test_path) for m in re.finditer(r"v\d+", Path(p).name)}
    return sorted(found)[0] if len(found) == 1 else "unknown (no single version tag in input file names)"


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
    y_train = stress_labels(train)
    evaluation_frame = test if exposure is None else scoring_frame
    results = train_and_compare(train, evaluation_frame)
    calibrated_model = calibrate_model(make_pipeline(X_train, "logistic"), X_train, y_train)

    # Evaluate the model that actually produces the scores (calibrated logistic),
    # not only its uncalibrated parent.
    X_eval, _ = build_features(evaluation_frame)
    calibrated_prob = calibrated_model.predict_proba(X_eval)[:, 1]
    results["logistic_calibrated_shipped"] = {
        "probabilities": calibrated_prob,
        "metrics": binary_metrics(stress_labels(evaluation_frame), calibrated_prob),
        "model": calibrated_model,
    }

    train_prob = calibrated_model.predict_proba(X_train)[:, 1]
    thresholds = fit_priority_thresholds(train_prob)

    account_scores = score_accounts(calibrated_model, scoring_frame, thresholds, exposure_frame=None)
    if (account_scores["model_stress_score"] < 0).any() or (account_scores["model_stress_score"] > 100).any():
        raise ValueError("Risk scores outside [0, 100]")
    allowed = {"Low", "Medium", "High", "Critical"}
    if not set(account_scores["priority_class"]).issubset(allowed):
        raise ValueError("Invalid priority class")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    account_scores.to_csv(out / "comparison_model_scores_by_account_v1.csv", index=False)
    group_columns = [c for c in ["district", "district_code", "zone", "climate_zone"] if c in account_scores.columns]
    groups = aggregate_risk_by_group(account_scores, group_columns or ["district"]) if group_columns or "district" in account_scores.columns else pd.DataFrame()
    if not groups.empty:
        groups.to_csv(out / "comparison_model_summary_by_group_v1.csv", index=False)

    config = {
        "target_definition": TARGET_DEFINITION,
        "dataset_version": _dataset_version(train_path, test_path),
        "input_files": {
            "train": {"name": Path(train_path).name, "sha256": _sha256_file(train_path)},
            "test": {"name": Path(test_path).name, "sha256": _sha256_file(test_path)},
        },
        "score_definition": (
            "model_stress_score = 100 x calibrated P(SMA 2 or NPA) from the logistic model (comparison model; NOT the R5 risk_score, see aggregate_risk_score.py). "
            "Insurance status, insurance gap and exposure enter as model features and "
            "appear in the per-account contributions; they are not separately weighted "
            "terms. The R5 deliverable score follows roadmap section 3.1 instead: "
            "risk_layer/aggregate_risk_score.py."
        ),
        "priority_class_definition": (
            "Relative bands from the training-split distribution of calibrated "
            "probabilities: Low <= 50th percentile, Medium <= 75th, High <= 90th, "
            "Critical above. By construction about 10% of training accounts are "
            "Critical; the bands are ranks, not absolute risk levels."
        ),
        "training_years": [2015, 2016, 2017],
        "test_years": [2018, 2019],
        "feature_list": features,
        "excluded_columns": sorted(IDENTIFIER_COLUMNS | LEAKAGE_COLUMNS),
        "model_type": "logistic_regression",
        "model_selection": {
            "selected_model": "logistic_regression (sigmoid-calibrated)",
            "selection_rule": "Fixed before test scoring for interpretability and stable calibrated probabilities; gradient-boosted results are comparison-only and were not used for selection or tuning in this pipeline.",
            "test_set_used_for_selection_in_this_pipeline": False,
            "upstream_issue_72_used_test_set_for_selection": True,
        },
        "evaluated_shipped_model": "logistic_calibrated_shipped",
        "model_parameters": {"max_iter": 2000, "random_state": 2026},
        "calibration_method": "sigmoid calibration via CalibratedClassifierCV with 3 training-only folds",
        "class_thresholds": thresholds,
        "contribution_method": account_scores["contribution_method"].iloc[0] if len(account_scores) else "unavailable",
        "data_provenance": "Synthetic/public data only; upstream predictions are experimental.",
        "random_seeds": {"numpy": 2026, "model": 2026},
        "limitations": [
            "Association does not establish causation.",
            "Not an RBI/PNB asset classification or validated real-world default predictor.",
            "Issue #72 selected its model on the test set; this pipeline does not tune on test data, but any upstream p inherits that limitation.",
            "Upstream probabilities (p, scenario_adjusted_stress) are never used as features, to avoid stacking leakage; p is reported only as a comparison baseline.",
            "No account-level scenario-adjusted probability is constructed; p_s is unavailable.",
            "Scenario weights are design assumptions, not measured probabilities.",
            "Missing feature values are handled with median/category missing indicators; they are not treated as zero. Missing labels raise an error.",
            "Insurance status follows the R2 rules exactly; records R2 rejects are kept as invalid_insurance_record, not counted as uninsured.",
            "If R1 exposure is supplied, it is joined by verified account_ref before feature construction; unmatched/duplicate refs fail loudly.",
        ],
    }
    (out / "comparison_model_config_v1.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    metrics = {
        name: value["metrics"] for name, value in results.items()
        if isinstance(value, dict) and "metrics" in value
    }
    (out / "comparison_model_metrics_v1.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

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
    comparison.to_csv(out / "comparison_model_baseline_comparison_v1.csv", index=False)
    (out / "comparison_model_baseline_comparison_v1.json").write_text(comparison.to_json(orient="records", indent=2), encoding="utf-8")

    return {
        "account_scores": account_scores,
        "group_summary": groups,
        "thresholds": thresholds,
        "metrics": metrics,
        "features": features,
    }
