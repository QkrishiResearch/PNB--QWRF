"""C5 scenario re-scoring: scenario-adjusted stress probability p_s (Issue #93).

Why a separate model. Re-scoring the #72 asset-class model (M6) under the C2 weather
scenarios moves stress in the wrong direction: for C2_DRY_KHARIF it lowers P(SMA 2 or NPA)
on average and agrees with the data-generating weather rule on only about a third of the
accounts that rule moves. Weather enters M6's training data at district-year level only
(13 districts x 3 years), and the yield anomaly dominates, so the trees learn spurious
weather patterns.

Method.
  * Directions come from the synthetic generator's documented crop-weather stress rules
    (asset_class_forecast/v6_dataset/synthetic_training_config_v6.json): every crop that
    uses a weather variable gives it the same sign (less kharif rain, more dry days, higher
    temperature, more hot days, more extreme rain -> more stress). Yield shortfall raises
    stress (`yield_shortfall` term). These are assumptions of the synthetic data, not
    proven agronomic effects.
  * A binary stress model, P(SMA 2 or NPA), is fitted on the v7 training years with the
    same features and tuned XGBoost settings as M6, plus monotonic constraints with those
    signs. An unconstrained twin is fitted for comparison.
  * A scenario sets each dimension it names to "at least this extreme in the scenario's own
    direction": max(observed, target) for a positive target, min(observed, target) for a
    negative one; a missing observation stays missing. This is not always "more stressful":
    the flood scenario raises total kharif rain, which the generator treats as relieving
    rain-limited crops, so flood can lower p for some accounts (as it does in the generator).
  * p_s = sigmoid(logit(p_M6) + logit(q(scenario)) - logit(q(observed))), where q is the
    constrained model: the scenario's change is applied as a log-odds shift, so it is
    proportionate to each account's own M6 risk and stays inside (0, 1) even though the
    two models are calibrated differently. The baseline scenario reproduces M6's p, and
    the change can only follow the documented directions.
  * Weather-to-yield link: none by default, matching the generator (yield anomaly is an
    independent input there). `--yield-link-z` sets the yield anomaly to at most that
    value in stressed scenarios, as an explicit, documented assumption.

Run (from the repository root):
    python -m scenario_engine.scenario_rescoring
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
TRAIN1 = ROOT / "asset_class_forecast" / "train1"
if str(TRAIN1) not in sys.path:
    sys.path.insert(0, str(TRAIN1))

from fe_data import PREDICTION_LINK_COLUMNS, _prep_tree_cats, load_fe_bundle  # noqa: E402  (no model imports)

OUT_DIR = Path(__file__).resolve().parent
GENERATOR_CONFIG = ROOT / "asset_class_forecast" / "v6_dataset" / "synthetic_training_config_v6.json"
WEATHER_SCENARIOS = OUT_DIR / "weather_scenarios_c2_v1.csv"
TEST_PORTFOLIO = ROOT / "asset_class_forecast" / "v7_dataset" / "results" / "synthetic_training_v7_test.csv"
M6_PREDICTIONS = TRAIN1 / "results" / "best_model_test_predictions_5class.csv"
FE_VERSION = "feature_engineering_v1"  # the feature set of the CV-selected M6

STRESS_CLASSES = ("SMA 2", "NPA")
YIELD_FEATURE = "yield_anomaly_zscore"
# #89 C2 dimension -> FE v1 weather feature (weather_scenarios.py WEATHER_COLUMNS, kharif window).
DIM_FEATURE = {
    "rainfall_anomaly_z": "wx_kharif__rain_sum_z",
    "dry_spell_anomaly_z": "wx_kharif__longest_dry_z",
    "extreme_rain_anomaly_z": "wx_kharif__max_5day_rain_z",
    "temperature_anomaly_z": "wx_kharif__tmax_mean_z",
    "hot_days_anomaly_z": "wx_kharif__hot_days_z",
}
STRESS_SCENARIOS = ("C2_DRY_KHARIF", "C2_HEAVY_RAIN_FLOOD", "C2_HEAT_STRESS", "C2_COMPOUND_DRY_HEAT")
# Same tuned settings as the CV-selected M6 XGBoost (benchmark_5class_v1_vs_v2.csv, FE v1).
XGB_PARAMS = dict(n_estimators=100, max_depth=3, learning_rate=0.05, reg_alpha=1.0, reg_lambda=15.0,
                  subsample=0.8, colsample_bytree=0.8, enable_categorical=True, tree_method="hist",
                  eval_metric="logloss", n_jobs=1, random_state=42)


# --- Directions --------------------------------------------------------------------------

def documented_signs(config_path: Path = GENERATOR_CONFIG) -> dict[str, int]:
    """Monotone sign per model feature from the generator's crop-weather rules.

    Raises if two crops give the same weather variable opposite signs.
    """
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    signs: dict[str, int] = {}
    for crop, rule in cfg["crop_weather_stress_rules"].items():
        for var, weight in rule["weights"].items():
            feat, s = f"wx_{var}_z", int(np.sign(weight))
            if s == 0:
                continue
            if signs.get(feat, s) != s:
                raise ValueError(f"Crops disagree on the direction of {var} (crop {crop}).")
            signs[feat] = s
    if float(cfg["risk_score"]["yield_shortfall"]) > 0:
        signs[YIELD_FEATURE] = -1  # shortfall = -yield z raises stress
    return signs


# --- Data and models -------------------------------------------------------------------

ORDER_CHECK_COLUMNS = ("snapshot_year", "sanction amount", "loan_age_days", "rate of interest")


def check_matrix_order(xt_te: pd.DataFrame, raw: pd.DataFrame) -> None:
    """The FE test matrix must be in the v7 test portfolio's row order (scenario changes are added by position)."""
    if len(xt_te) != len(raw):
        raise ValueError(f"FE test matrix has {len(xt_te)} rows, portfolio {len(raw)}.")
    for col in ORDER_CHECK_COLUMNS:
        if not np.array_equal(xt_te[col].to_numpy(), raw[col].to_numpy()):
            raise ValueError(f"FE test matrix is not in portfolio row order (column {col!r}).")


def load_matrices(raw: pd.DataFrame | None = None):
    """FE v1 tree matrices in the form M6 was trained on, plus binary stress labels.

    With `raw`, the test matrix's row order is checked against the portfolio.
    """
    _, _, xt_tr, xt_te, _, feats = load_fe_bundle(FE_VERSION)
    if raw is not None:
        check_matrix_order(xt_te, raw)
    X_tr, X_te, _ = _prep_tree_cats(xt_tr, xt_te, feats, as_int=False)
    y_tr = xt_tr["asset_class"].astype(str).isin(STRESS_CLASSES).astype(int).to_numpy()
    y_te = xt_te["asset_class"].astype(str).isin(STRESS_CLASSES).astype(int).to_numpy()
    return X_tr, X_te, y_tr, y_te, xt_tr["snapshot_year"].to_numpy(), feats


def make_model(feats: list[str], signs: dict[str, int] | None) -> XGBClassifier:
    params = dict(XGB_PARAMS)
    if signs:
        params["monotone_constraints"] = {f: s for f, s in signs.items() if f in feats}
    return XGBClassifier(**params)


def cv_log_loss(feats, signs, X, y, groups) -> float:
    """GroupKFold by training year (training years only)."""
    losses = []
    for tr, va in GroupKFold(n_splits=len(np.unique(groups))).split(X, y, groups):
        m = make_model(feats, signs).fit(X.iloc[tr], y[tr])
        losses.append(log_loss(y[va], m.predict_proba(X.iloc[va])[:, 1], labels=[0, 1]))
    return float(np.mean(losses))


# --- Scenarios -------------------------------------------------------------------------------

def apply_scenario(X: pd.DataFrame, scenario: pd.Series, yield_link_z: float | None = None) -> pd.DataFrame:
    """Push each named dimension to at least the scenario target in the target's direction.

    Values already beyond the target are kept; missing values stay missing. This follows
    the scenario's direction, which is not always the stress direction (flood raises rain).
    """
    out = X.copy()
    stressed = False
    for dim, feat in DIM_FEATURE.items():
        target = scenario.get(dim)
        if target is None or pd.isna(target) or float(target) == 0.0 or feat not in out.columns:
            continue
        stressed = True
        t = float(target)
        col = out[feat]
        # Missing weather stays missing (no imputation); NaN comparisons keep NaN via where(isna).
        shocked = col.clip(lower=t) if t > 0 else col.clip(upper=t)
        out[feat] = shocked.where(col.notna())
    if stressed and yield_link_z is not None and YIELD_FEATURE in out.columns:
        col = out[YIELD_FEATURE]
        out[YIELD_FEATURE] = col.clip(upper=yield_link_z).where(col.notna())
    return out


def _logit(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=float), 1e-9, 1 - 1e-9)
    return np.log(x / (1 - x))


def logit_shift(p_base: np.ndarray, q_obs: np.ndarray, q_scen: np.ndarray) -> np.ndarray:
    """p_base moved by the scenario's log-odds change in q (exactly p_base when q_scen == q_obs)."""
    shift = _logit(q_scen) - _logit(q_obs)
    out = 1.0 / (1.0 + np.exp(-(_logit(p_base) + shift)))
    return np.where(np.abs(shift) == 0.0, p_base, out)


def check_crop_coverage(crops: pd.Series, config_path: Path = GENERATOR_CONFIG) -> None:
    rules = json.loads(Path(config_path).read_text(encoding="utf-8"))["crop_weather_stress_rules"]
    missing = sorted(set(crops.astype(str)) - set(rules))
    if missing:
        raise ValueError(f"No generator weather rule for crop(s) {missing}; cannot check scenario directions.")


def generator_stress(frame: pd.DataFrame, crops: pd.Series, config_path: Path = GENERATOR_CONFIG) -> np.ndarray:
    """The generator's crop_stress term (generate_v7.py) for direction checks."""
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    rules, clip = cfg["crop_weather_stress_rules"], float(cfg["anomaly_z_clip"])
    out = np.zeros(len(frame))
    for i, crop in enumerate(crops.astype(str).to_numpy()):
        num = den = 0.0
        for var, wt in rules[crop]["weights"].items():
            v = frame[f"wx_{var}_z"].iloc[i]
            if pd.notna(v):
                num += wt * float(np.clip(v, -clip, clip))
                den += abs(wt)
        out[i] = rules[crop]["sensitivity"] * (num / den if den else 0.0)
    return out


# --- Pipeline ----------------------------------------------------------------------------

M6_MODEL = TRAIN1 / "results" / "best_5class_model.joblib"
M6_CHECK_FILE = "scenario_stress_m6_direct_check_c5_v1.csv"


def run(out_dir: Path = OUT_DIR, yield_link_z: float | None = None) -> dict:
    out = Path(out_dir)
    if yield_link_z is not None and out.resolve() == OUT_DIR.resolve():
        raise ValueError("--yield-link-z is an optional assumption: write it to its own --outdir, "
                         "not over the committed default (no-link) outputs.")
    signs = documented_signs()
    raw = pd.read_csv(TEST_PORTFOLIO)
    check_crop_coverage(raw["crop"])
    X_tr, X_te, y_tr, y_te, years, feats = load_matrices(raw)
    m6 = pd.read_csv(M6_PREDICTIONS)
    link = raw[PREDICTION_LINK_COLUMNS]
    if not link.reset_index(drop=True).equals(m6[PREDICTION_LINK_COLUMNS].reset_index(drop=True)):
        raise ValueError("M6 predictions are not in v7 test order (link columns differ).")
    p_m6 = m6["p_stress_sma2_npa"].to_numpy(float)
    m6_model = load_verified_m6(X_te, p_m6)

    constrained = make_model(feats, signs).fit(X_tr, y_tr)
    free = make_model(feats, None).fit(X_tr, y_tr)
    q_obs = constrained.predict_proba(X_te)[:, 1]

    scen = pd.read_csv(WEATHER_SCENARIOS).set_index("scenario_id")
    weights = scen["weight"].astype(float)
    account = link.copy()
    account["crop"] = raw["crop"].to_numpy()
    account["district_code"] = raw["district_code"].to_numpy()
    account["district_name"] = raw["district_name"].to_numpy()
    account["p_m6"] = p_m6
    summary, m6_check = [], []
    g_obs = generator_stress(raw, raw["crop"])
    p_m6_model = m6_p(m6_model, X_te) if m6_model is not None else None
    p_weighted = np.zeros(len(raw))
    for sid, row in scen.iterrows():
        Xs = apply_scenario(X_te, row, yield_link_z)
        p_s = logit_shift(p_m6, q_obs, constrained.predict_proba(Xs)[:, 1])
        account[f"p_s__{sid}"] = p_s
        p_weighted += float(weights[sid]) * p_s
        raw_s = apply_scenario(raw, row)  # generator check uses weather only (no yield link)
        dg = generator_stress(raw_s, raw["crop"]) - g_obs
        moved = np.abs(dg) > 1e-9
        if m6_model is not None:
            # Weather only, like the generator check: the optional yield link is not applied here.
            dp_m6 = m6_p(m6_model, apply_scenario(X_te, row)) - p_m6_model
            m6_check.append({"scenario_id": sid, "mean_dp_m6_direct": float(dp_m6.mean()),
                             "share_down_m6_direct": float((dp_m6 < -1e-9).mean()),
                             "direction_agreement_m6_direct": _agreement(dp_m6, dg, moved),
                             "wrong_direction_m6_direct": _wrong(dp_m6, dg, moved)})
        summary.append({
            "scenario_id": sid, "weight": float(weights[sid]),
            "mean_p_m6": float(p_m6.mean()), "mean_p_s": float(p_s.mean()),
            "mean_dp": float((p_s - p_m6).mean()),
            "share_up": float((p_s - p_m6 > 1e-9).mean()), "share_down": float((p_s - p_m6 < -1e-9).mean()),
            "generator_share_up": float((dg > 1e-9).mean()),
            # Of the accounts the generator moves: same direction among those C5 moves (no change excluded),
            # share C5 leaves unchanged, and share moved the opposite way.
            "direction_agreement_c5": _agreement(p_s - p_m6, dg, moved),
            "unresponsive_c5": _unresponsive(p_s - p_m6, moved),
            "wrong_direction_c5": _wrong(p_s - p_m6, dg, moved),
            "yield_link_z": yield_link_z,
        })
    account["p_s__weighted"] = p_weighted

    q_free = free.predict_proba(X_te)[:, 1]
    metrics = {
        "constraints": signs,
        "cv_log_loss_constrained": cv_log_loss(feats, signs, X_tr, y_tr, years),
        "cv_log_loss_unconstrained": cv_log_loss(feats, None, X_tr, y_tr, years),
        "test_auc_constrained": float(roc_auc_score(y_te, q_obs)),
        "test_auc_unconstrained": float(roc_auc_score(y_te, q_free)),
        "test_auc_m6_p": float(roc_auc_score(y_te, p_m6)),
        "test_log_loss_constrained": float(log_loss(y_te, q_obs)),
        "test_log_loss_m6_p": float(log_loss(y_te, np.clip(p_m6, 1e-9, 1 - 1e-9))),
        "selection_note": "Constrained model settings fixed to M6's CV-selected XGBoost; test metrics reported, not used to choose.",
        "yield_link_z": yield_link_z,
        "xgboost_version": __import__("xgboost").__version__,
    }

    groups = account.groupby(["district_code", "district_name", "crop"], as_index=False).agg(
        account_count=("p_m6", "size"), p_g=("p_m6", "mean"),
        **{f"p_g_s__{sid}": (f"p_s__{sid}", "mean") for sid in [*scen.index, "weighted"]},
    )
    out.mkdir(parents=True, exist_ok=True)
    if m6_check:
        pd.DataFrame(m6_check).round(6).to_csv(out / M6_CHECK_FILE, index=False)
    else:
        state = "left unchanged" if (out / M6_CHECK_FILE).exists() else "not written in this folder"
        print(f"Note: {M6_MODEL.name} not available, incompatible or not matching the committed "
              f"predictions; {M6_CHECK_FILE} {state}.")
    account.round(6).to_csv(out / "scenario_stress_by_account_c5_v1.csv", index=False)
    groups.round(6).to_csv(out / "scenario_stress_by_group_c5_v1.csv", index=False)
    summary_df = pd.DataFrame(summary).round(6)
    summary_df.to_csv(out / "scenario_stress_summary_c5_v1.csv", index=False)
    (out / "scenario_stress_model_c5_v1.json").write_text(json.dumps(_rounded(metrics), indent=2) + "\n", encoding="utf-8")
    return {"account": account, "groups": groups, "summary": summary_df, "metrics": metrics}


def m6_p(model, X: pd.DataFrame) -> np.ndarray:
    pr = model.predict_proba(X)
    return pr[:, 3] + pr[:, 4]


def load_verified_m6(X_te: pd.DataFrame, p_m6: np.ndarray):
    """The git-ignored M6 model, only if it reproduces the committed p (else None).

    Used only for the M6-direct comparison file; never for p_s.
    """
    if not M6_MODEL.exists():
        return None
    import joblib

    try:
        model = joblib.load(M6_MODEL)
        p = m6_p(model, X_te)
    except Exception as exc:  # stale or incompatible file (other features, 3-class, versions)
        print(f"Note: ignoring {M6_MODEL.name}: {type(exc).__name__}: {exc}")
        return None
    if p.shape != p_m6.shape or not np.allclose(p, p_m6, atol=1e-6):
        return None
    return model


def _agreement(dp: np.ndarray, dg: np.ndarray, moved: np.ndarray) -> float:
    """Same direction as the generator, among accounts both move (no change excluded)."""
    both = moved & (np.abs(dp) > 1e-9)
    if not both.any():
        return float("nan")
    return float((np.sign(dp[both]) == np.sign(dg[both])).mean())


def _unresponsive(dp: np.ndarray, moved: np.ndarray) -> float:
    if not moved.any():
        return float("nan")
    return float((np.abs(dp[moved]) <= 1e-9).mean())


def _wrong(dp: np.ndarray, dg: np.ndarray, moved: np.ndarray) -> float:
    if not moved.any() or np.isnan(dp).all():
        return float("nan")
    d, g = dp[moved], dg[moved]
    return float(((np.sign(d) * np.sign(g)) < 0).mean())


def _rounded(obj):
    if isinstance(obj, float):
        return round(obj, 6)
    if isinstance(obj, dict):
        return {k: _rounded(v) for k, v in obj.items()}
    return obj


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="C5: scenario-adjusted stress probability p_s (Issue #93).")
    ap.add_argument("--yield-link-z", type=float, default=None,
                    help="Optional assumed weather-to-yield link: in stressed scenarios set the yield anomaly z to at most this.")
    ap.add_argument("--outdir", type=Path, default=OUT_DIR,
                    help="Output folder. Required (and must differ from the default) with --yield-link-z.")
    a = ap.parse_args(argv)
    res = run(a.outdir, a.yield_link_z)
    pd.set_option("display.width", 220)
    print(res["summary"].to_string(index=False))
    print(json.dumps(_rounded(res["metrics"]), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
