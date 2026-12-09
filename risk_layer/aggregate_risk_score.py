"""R5 aggregated account risk score and priority class (Issue #75), built on R3 (#74).

The score combines the four parts of R3 exposure at risk into one number per account,
with every part shown beside the total:

    gross_rate  = min(1, p + k * shortfall)            # R3 (#74), k from risk_ear/ear_config_v1.json
    net_rate    = gross_rate * insurance_residual       # R3 insurance residual factor (never 0)

    risk_score  = 100 * net_rate
                = stress_points + shortfall_points - insurance_discount_points
      stress_points             = 100 * p                         (M6 #72: P(SMA 2) + P(NPA))
      shortfall_points          = 100 * (gross_rate - p)          (M3 #51 forecast shortfall uplift)
      insurance_discount_points = 100 * gross_rate * (1 - residual) (R2 #73 status)

`risk_score` is the share of the balance at risk after insurance, in percent: a
forecast-adjusted risk index (M3 point forecast and range; the C1-C4 scenarios are
not used yet), not a calibrated probability and not an expected loss.
No new weights are introduced: k and the insurance frictions are R3's documented
synthetic assumptions.

Stress view:
  * `risk_score_high` is the same score with the shortfall measured against the M3
    production scenario-range LOW bound (the downside case) instead of the point
    forecast. `stress_view_class` is its class on the same bands. It shows how far an
    account would move if production came in at the bottom of the forecast range. It
    reflects forecast uncertainty width, not a specific weather event, and it ranks
    the synthetic labels slightly worse than the point score.

Priority:
  * `priority_class` bands are absolute, anchored to the training-split stress rate b
    (share of SMA 2 / NPA in 2015-2017): Low < 0.5b, Medium < b, High < 1.5b,
    Critical >= 1.5b (in score points). Only training labels are used.
  * `priority_rank` orders accounts by net exposure at risk in rupees (1 = act first).

The trained calibrated logistic model from `trained_risk_score.py` is retrained on v7
and reported as a comparison, together with p alone, the fixed-weight rule and a
shuffled-label control, on the v7 2018-2019 test accounts.

Run (from the repository root):
    export QWRF_PSEUDONYM_KEY='<secret of at least 16 bytes>'
    python3 -m risk_layer.aggregate_risk_score
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from risk_ear.exposure_at_risk import compute_exposure_at_risk, load_ear_config  # noqa: E402
from risk_ear.inputs_loader import DEFAULT_PORTFOLIO_PATH, load_upstream_inputs  # noqa: E402
from risk_layer.trained_risk_score import (  # noqa: E402
    pseudonymise_account,
    calibrate_model,
    build_features,
    make_pipeline,
    stress_labels,
    train_and_compare,
)

TRAIN_PATH = REPO_ROOT / "asset_class_forecast" / "v7_dataset" / "results" / "synthetic_training_v7_train.csv"
TEST_PATH = DEFAULT_PORTFOLIO_PATH
RESULTS_DIR = REPO_ROOT / "risk_layer" / "results"

BAND_MULTIPLIERS = {"Low_below": 0.5, "Medium_below": 1.0, "High_below": 1.5}
PRIORITY_CLASSES = ("Low", "Medium", "High", "Critical")
UNSCORED_CLASS = "Unscored_missing_forecast"
# Excluded from the comparison model, matching the #72 v7 leakage rule.
COMPARISON_MODEL_DROP_COLUMNS = ("balance outstanding",)
TOP_SHARES = (0.10, 0.20)
FORBIDDEN_OUTPUT_COLUMNS = {"customer ID", "customer name", "borrowers address", "account number", "pincode"}


# --- Score -------------------------------------------------------------------------

def compute_score_parts(ear: pd.DataFrame, k_shortfall: float) -> pd.DataFrame:
    """Per-account score and its additive parts from an R3 exposure-at-risk table.

    Parts are computed from R3's inputs (p, shortfall, residual factor) with R3's
    formula, then checked against R3's rounded net_ear_point to within 1 rupee.
    """
    bal = ear["balance_outstanding"].astype(float)
    if (bal <= 0).any():
        raise ValueError("R5 needs a positive balance for every account to express EaR as a rate.")
    p = ear["p_stress_m6"].astype(float)
    r = ear["insurance_residual_factor"].astype(float)
    gross_rate = np.minimum(1.0, p + float(k_shortfall) * ear["shortfall_point"].astype(float))

    out = pd.DataFrame(index=ear.index)
    out["stress_points"] = 100.0 * p
    out["shortfall_points"] = 100.0 * (gross_rate - p)
    out["insurance_discount_points"] = 100.0 * gross_rate * (1.0 - r)
    out["risk_score"] = out["stress_points"] + out["shortfall_points"] - out["insurance_discount_points"]
    for tag, col in (("low", "shortfall_low_risk"), ("high", "shortfall_high_risk")):
        rate = np.minimum(1.0, p + float(k_shortfall) * ear[col].astype(float))
        out[f"risk_score_{tag}"] = 100.0 * rate * r

    # The additive parts must reproduce R3's net EaR exactly (R3 rounds money to 2 dp).
    implied = out["risk_score"] * bal / 100.0
    covered = implied.notna()
    if not np.allclose(implied[covered], ear.loc[covered, "net_ear_point"].astype(float), rtol=0.0, atol=1.0):
        raise ValueError("Score parts do not reproduce R3 net_ear_point.")
    if (out.loc[covered, "shortfall_points"] < 0).any():
        raise ValueError("Shortfall part is negative; shortfall must add on top of stress.")
    return out


def fit_band_cutoffs(train_labels: pd.Series) -> dict:
    """Absolute band cut-offs (score points) anchored to the training stress rate."""
    base = float(pd.Series(train_labels).mean())
    if not 0.0 < base < 1.0:
        raise ValueError(f"Training stress rate {base} must be strictly between 0 and 1.")
    cut = {name: round(100.0 * base * mult, 4) for name, mult in BAND_MULTIPLIERS.items()}
    return {"training_stress_rate": round(base, 6), "multipliers": dict(BAND_MULTIPLIERS), "cutoffs_points": cut}


def priority_class(score: float, cutoffs: dict) -> str:
    if score is None or not np.isfinite(score):
        return UNSCORED_CLASS
    c = cutoffs["cutoffs_points"]
    if score < c["Low_below"]:
        return "Low"
    if score < c["Medium_below"]:
        return "Medium"
    if score < c["High_below"]:
        return "High"
    return "Critical"


def build_account_scores(ear: pd.DataFrame, cutoffs: dict, k_shortfall: float) -> pd.DataFrame:
    parts = compute_score_parts(ear, k_shortfall)
    keep = [
        "account_ref", "snapshot_year", "district_code", "district_name", "climate_zone", "branch ID",
        "agri sector", "crop", "balance_outstanding", "insurance_status", "p_stress_m6",
        "shortfall_point", "insurance_residual_factor", "credit_ear", "net_ear_low", "net_ear_point", "net_ear_high",
    ]
    out = pd.concat([ear[keep].reset_index(drop=True), parts.reset_index(drop=True)], axis=1)
    for col in ("stress_points", "shortfall_points", "insurance_discount_points", "risk_score", "risk_score_low", "risk_score_high"):
        out[col] = out[col].round(4)
    # Classify the published (rounded) score, so the class always matches the number shown.
    out["priority_class"] = [priority_class(s, cutoffs) for s in out["risk_score"]]
    # Stress view: same bands on the downside-bound score.
    out["stress_view_points_added"] = (out["risk_score_high"] - out["risk_score"]).round(4)
    out["stress_view_class"] = [priority_class(s, cutoffs) for s in out["risk_score_high"]]
    rank = out["net_ear_point"].rank(method="first", ascending=False, na_option="bottom")
    out["priority_rank"] = rank.astype(int)
    leaked = set(out.columns) & FORBIDDEN_OUTPUT_COLUMNS
    if leaked:
        raise ValueError(f"Identifier columns in R5 output: {sorted(leaked)}")
    return out.sort_values("priority_rank").reset_index(drop=True)


def group_summary(scores: pd.DataFrame) -> pd.DataFrame:
    """Per-group p_g (Problem A input), mean score, class counts and net EaR."""
    frames = []
    for level, cols in (("district", ["district_code", "district_name"]), ("district_crop", ["district_code", "district_name", "crop"])):
        if scores[cols].isna().any().any():
            raise ValueError(f"Missing values in R5 grouping columns {cols}.")
        g = scores.groupby(cols, as_index=False, dropna=False)
        agg = g.agg(
            account_count=("account_ref", "count"),
            total_balance=("balance_outstanding", "sum"),
            p_g=("p_stress_m6", "mean"),
            mean_risk_score=("risk_score", "mean"),
            net_ear_point=("net_ear_point", lambda s: s.sum(min_count=len(s))),
            mean_risk_score_stress_view=("risk_score_high", "mean"),
            net_ear_stress_view=("net_ear_high", lambda s: s.sum(min_count=len(s))),
            stress_view_critical_count=("stress_view_class", lambda c: int((c == "Critical").sum())),
        )
        counts = pd.crosstab(
            [scores[c] for c in cols], scores["priority_class"]
        ).reindex(columns=[*PRIORITY_CLASSES, UNSCORED_CLASS], fill_value=0).add_suffix("_count").reset_index()
        agg = agg.merge(counts, on=cols, how="left", validate="one_to_one")
        agg.insert(0, "group_level", level)
        frames.append(agg)
    out = pd.concat(frames, ignore_index=True)
    lead = ["group_level", "district_code", "district_name", "crop"]
    out = out[lead + [c for c in out.columns if c not in lead]]
    for col in ("p_g", "mean_risk_score", "mean_risk_score_stress_view"):
        out[col] = out[col].round(6)
    for col in ("net_ear_point", "net_ear_stress_view"):
        out[col] = out[col].round(2)
    return out


# --- Evaluation ----------------------------------------------------------------------

def stressed_balance_capture(y: np.ndarray, balance: np.ndarray, ranking: np.ndarray, share: float) -> float:
    """Share of the balance on stressed loans that sits in the top `share` of accounts by `ranking`.

    Ties at the cut-off are split neutrally: the tied block that straddles the cut-off
    contributes pro rata (the expected value over random tie orders), so the result never
    depends on row order or on another ranking's order.
    """
    y = np.asarray(y, dtype=float)
    balance = np.asarray(balance, dtype=float)
    ranking = np.asarray(ranking, dtype=float)
    total = float((balance * y).sum())
    if total <= 0:
        return float("nan")
    n_top = max(1, int(round(share * len(y))))
    stressed = balance * y
    captured, taken = 0.0, 0
    for value in np.unique(ranking)[::-1]:  # descending distinct values
        block = ranking == value
        size = int(block.sum())
        if taken + size <= n_top:
            captured += float(stressed[block].sum())
            taken += size
        else:
            captured += float(stressed[block].sum()) * (n_top - taken) / size
            break
        if taken == n_top:
            break
    return captured / total


def ranking_metrics(name: str, y: np.ndarray, balance: np.ndarray, ranking: np.ndarray, kind: str) -> dict:
    row = {"ranking": name, "kind": kind, "n": int(len(y))}
    row["roc_auc"] = float(roc_auc_score(y, ranking)) if len(np.unique(y)) > 1 else float("nan")
    row["pr_auc"] = float(average_precision_score(y, ranking)) if len(np.unique(y)) > 1 else float("nan")
    for share in TOP_SHARES:
        row[f"stressed_balance_in_top_{int(share * 100)}pct"] = stressed_balance_capture(y, balance, ranking, share)
    return row


def comparison_rankings(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    """Retrain the #90 comparison models on v7 train and score the v7 test rows (test order)."""
    drop = [c for c in COMPARISON_MODEL_DROP_COLUMNS if c in train.columns]
    tr = train.drop(columns=drop)
    te = test.drop(columns=drop)
    res = train_and_compare(tr, te)
    X_tr, _ = build_features(tr)
    calibrated = calibrate_model(make_pipeline(X_tr, "logistic"), X_tr, stress_labels(tr))
    X_te, _ = build_features(te)
    return {
        "trained_logistic_calibrated": calibrated.predict_proba(X_te)[:, 1],
        "trained_logistic_uncalibrated": np.asarray(res["logistic"]["probabilities"], dtype=float),
        "trained_gradient_boosted": np.asarray(res["gradient_boosted"]["probabilities"], dtype=float),
        "fixed_weight_rule": np.asarray(res["fixed_weight_baseline"]["probabilities"], dtype=float),
        "shuffled_label_control": np.asarray(res["shuffled_label_control"]["probabilities"], dtype=float),
        "_features": res["features"],
    }


def labelled_test_frame(test: pd.DataFrame, comparisons: dict) -> pd.DataFrame:
    """Key every test row by account_ref and attach its label and comparison scores.

    The comparison arrays come from the same `test` frame (same rows, same order), so
    keying them here, from that frame's own account numbers, is exact. Everything is
    then joined to R5 by account_ref, never by position.
    """
    refs = test["account number"].map(pseudonymise_account)
    if refs.eq("").any() or refs.duplicated().any():
        raise ValueError("Test account numbers are missing or not unique; cannot key comparison scores.")
    lab = pd.DataFrame({"account_ref": refs.to_numpy(), "y_stress": stress_labels(test).to_numpy()})
    for name, values in comparisons.items():
        if name.startswith("_"):
            continue
        values = np.asarray(values, dtype=float)
        if len(values) != len(test):
            raise ValueError(f"Comparison {name!r} has {len(values)} scores for {len(test)} test rows.")
        lab[name] = values
    return lab


def evaluate(scores: pd.DataFrame, lab: pd.DataFrame) -> pd.DataFrame:
    """Compare R5 with the baselines on the same v7 test accounts (joined by account_ref)."""
    df = scores.merge(lab, on="account_ref", how="left", validate="one_to_one")
    if df["y_stress"].isna().any():
        raise ValueError("Some scored accounts have no label in the v7 test set.")
    df = df[df["risk_score"].notna()]
    y = df["y_stress"].to_numpy(int)
    bal = df["balance_outstanding"].to_numpy(float)
    rows = [
        ranking_metrics("R5_risk_score", y, bal, df["risk_score"].to_numpy(float), "R5 aggregated score (rate)"),
        ranking_metrics("R5_priority_rank_net_ear_inr", y, bal, df["net_ear_point"].to_numpy(float), "R5 priority (rupees)"),
        ranking_metrics("R5_stress_view_score", y, bal, df["risk_score_high"].to_numpy(float), "R5 stress view (downside bound)"),
        ranking_metrics("p_stress_m6_only", y, bal, df["p_stress_m6"].to_numpy(float), "baseline"),
        ranking_metrics("credit_ear_balance_x_p", y, bal, df["credit_ear"].to_numpy(float), "baseline (rupees)"),
    ]
    for name in ("trained_logistic_calibrated", "trained_logistic_uncalibrated", "trained_gradient_boosted", "fixed_weight_rule", "shuffled_label_control"):
        kind = "control" if name == "shuffled_label_control" else ("baseline" if name == "fixed_weight_rule" else "trained comparison")
        rows.append(ranking_metrics(name, y, bal, df[name].to_numpy(float), kind))
    out = pd.DataFrame(rows)
    num = out.select_dtypes("number").columns.drop("n")
    out[num] = out[num].round(4)
    return out


# --- Pipeline ------------------------------------------------------------------------

@dataclass
class R5Result:
    scores: pd.DataFrame
    groups: pd.DataFrame
    evaluation: pd.DataFrame
    config: dict


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(output_dir: Path = RESULTS_DIR, train_path: Path = TRAIN_PATH, test_path: Path = TEST_PATH) -> R5Result:
    ear_cfg = load_ear_config()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        bundle = load_upstream_inputs(
            portfolio_path=test_path,
            staging_dir=tmp / "staging",
            m3_model=str(ear_cfg["m3_model"]),
            insurance_window_days=int(ear_cfg["insurance_30day_window_days"]),
        )
        ear, _ = compute_exposure_at_risk(bundle, ear_cfg, output_dir=tmp / "r3")

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    if set(train["snapshot_year"]) - {2015, 2016, 2017} or set(test["snapshot_year"]) - {2018, 2019}:
        raise ValueError("R5 expects train years 2015-2017 and test years 2018-2019.")
    cutoffs = fit_band_cutoffs(stress_labels(train))

    scores = build_account_scores(ear, cutoffs, float(ear_cfg["shortfall_uplift"]["k_shortfall"]))
    groups = group_summary(scores)

    comparisons = comparison_rankings(train, test)
    evaluation = evaluate(scores, labelled_test_frame(test, comparisons))

    config = {
        "score_definition": (
            "risk_score = 100 x net_ear_point / balance = stress_points + shortfall_points - insurance_discount_points; "
            "stress_points = 100 p; shortfall_points = 100 (min(1, p + k shortfall) - p); "
            "insurance_discount_points = 100 min(1, p + k shortfall) (1 - insurance_residual_factor)"
        ),
        "interpretation": "Forecast-adjusted share of balance at risk after insurance (percent), using the M3 point forecast and range; the C1-C4 scenarios are not used yet. Not a calibrated probability, not an expected loss.",
        "parameters_source": "risk_ear/ear_config_v1.json (synthetic_assumption)",
        "k_shortfall": ear_cfg["shortfall_uplift"]["k_shortfall"],
        "insurance_frictions": {k: v for k, v in ear_cfg["insurance_frictions"].items() if k != "provenance"},
        "priority_class_definition": (
            "Absolute bands in score points anchored to the training-split stress rate b (share of SMA 2 or NPA, "
            "2015-2017): Low < 0.5b, Medium < b, High < 1.5b, Critical >= 1.5b. Training labels only; no test data. "
            "b is a before-insurance stress rate while the score is after the insurance discount, so insurance "
            "deliberately lowers the class: an actively insured loan with p = 2b scores about 0.9b x 100 (Medium)."
        ),
        "priority_bands": cutoffs,
        "priority_rank_definition": "Order by net_ear_point in rupees, descending (1 = act first).",
        "stress_view_definition": (
            "risk_score_high = 100 x min(1, p + k x shortfall_high) x residual, where shortfall_high is measured against "
            "the M3 production scenario-range LOW bound. stress_view_class applies the same bands. It shows the downside "
            "if production comes in at the bottom of the forecast range; it reflects forecast-uncertainty width, not a "
            "named weather event (C1-C4 scenarios are not used yet)."
        ),
        "unscored_class": UNSCORED_CLASS,
        "dataset": "v7 (synthetic)",
        "input_files": {
            "train": {"name": Path(train_path).name, "sha256": _sha256(train_path)},
            "test": {"name": Path(test_path).name, "sha256": _sha256(test_path)},
        },
        "comparison_model_features": comparisons["_features"],
        "comparison_model_excluded_columns": list(COMPARISON_MODEL_DROP_COLUMNS),
        "provenance": "synthetic_assumption",
        "limitations": [
            "Synthetic portfolio and synthetic labels: results show the pipeline works, not real-world predictive skill.",
            "k_shortfall and insurance frictions are synthetic assumptions needing PNB agreement.",
            "M6 uses the realised yield_anomaly_zscore, so the shortfall uplift may double count part of the weather effect.",
            "Insurance cover is applied to the whole balance; the insured amount is not in the data.",
            "Scenario engine C1-C4 (#76) is not used yet: p is the present-value stress probability, not p_s.",
            "Descriptive decision support only; not an RBI or PNB asset classification. No banking action is automatic.",
        ],
    }

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out / "risk_scores_by_account_v1.csv", index=False)
    groups.to_csv(out / "risk_summary_by_group_v1.csv", index=False)
    evaluation.to_csv(out / "risk_score_evaluation_v1.csv", index=False)
    (out / "risk_score_config_v1.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return R5Result(scores=scores, groups=groups, evaluation=evaluation, config=config)


def main() -> int:
    res = run()
    s = res.scores
    print("=== R5 aggregated risk score (Issue #75) ===")
    print(f"Accounts scored: {int(s['risk_score'].notna().sum())} / {len(s)}")
    print(f"Mean score: {s['risk_score'].mean():.2f} | bands (points): {res.config['priority_bands']['cutoffs_points']}")
    print("Priority classes:", s["priority_class"].value_counts().reindex([*PRIORITY_CLASSES, UNSCORED_CLASS], fill_value=0).to_dict())
    print("Stress view classes:", s["stress_view_class"].value_counts().reindex([*PRIORITY_CLASSES, UNSCORED_CLASS], fill_value=0).to_dict())
    print(f"Net EaR point / stress view (INR): {s['net_ear_point'].sum():,.0f} / {s['net_ear_high'].sum():,.0f}")
    print(res.evaluation.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
