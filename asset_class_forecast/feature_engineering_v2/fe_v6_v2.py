"""
Feature engineering, selection, and transformation (v2) for the v6 asset-class model.

Planned updates over v1 (issue_72/feature_engineering_v1/fe_v6.py):
  1. Insurance completeness: add `ins_expired` and `ins_pending` flags alongside `ins_active` and `ins_days_to_expiry`.
  2. Drought dry-spell & window fix: add `dry_spell_kharif` (`wx_kharif__longest_dry_z`) and align
     chickpea `crop_win_rain_z` to pre-sowing `wx_kharif__rain_sum_z`.
  3. Linear-scale financial transform: use `log_sanction` in `X_linear` (matching log-scale credit signal),
     while keeping raw `sanction amount` in `X_tree`.
  4. Un-throttled validation probes: evaluate TRAIN-only LOYO (2015-2017) with
     HistGBR(max_iter=100, max_depth=4, l2=2.0, min_samples_leaf=40) AND Multinomial LogisticRegression,
     plus explicit ablation of `circle` alongside `climate_zone`.

Rules: selection and fitting use TRAIN years (2015-2017) only; TEST (2018-2019) is only transformed.
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

ORDER = ["Standard", "SMA 0", "SMA 1", "SMA 2", "NPA"]
ASSET_DIR = Path(__file__).resolve().parents[1]
# v7: no 2018-2019 information in training anomaly baselines (v6 used 5-year LOYO).
DEFAULT_TRAIN = ASSET_DIR / "v7_dataset" / "results" / "synthetic_training_v7_train.csv"
DEFAULT_TEST = ASSET_DIR / "v7_dataset" / "results" / "synthetic_training_v7_test.csv"
DEFAULT_OUT = Path(__file__).resolve().parent

EXCLUDE = {
    "split": "constant / bookkeeping",
    "zone": "constant (one value)",
    "facility type": "constant",
    "scheme code": "constant",
    "agri sector": "constant (100% Crop Production)",
    "yield_anomaly_status": "constant (all calculated)",
    "branch ID": "identifier (185 levels)",
    "branch name": "identifier",
    "customer ID": "identifier",
    "customer name": "identifier",
    "borrowers address": "identifier",
    "account number": "identifier",
    "pincode": "geo identifier (1,207 levels, nested in district)",
    "days_past_due": "LEAKAGE: determines the asset class one-to-one",
    "overdue amount": "LEAKAGE: determined by the class",
    "asset class": "target",
    "npa_flag": "target-derived",
    "snapshot_year": "time index: test years never seen in training, cannot generalise",
    "district_code": "identity: only 39 district-year weather values, lets a model memorise district-year (climate_zone/circle kept)",
    "district_name": "same as district_code",
    "reporting_date": "raw date: used only to derive features",
    "account open date": "raw date: loan_age_days already given",
    "insurance_start_date": "raw date: used only to derive features",
    "insurance_end_date": "raw date: used only to derive features",
}

CROP_GROUP = {
    "rice": "cereal",
    "maize": "cereal",
    "finger_millet": "cereal",
    "pearl_millet": "cereal",
    "rabi_sorghum": "cereal",
    "pigeonpea": "pulse",
    "chickpea": "pulse",
    "groundnut": "oilseed",
    "sesamum": "oilseed",
    "sunflower": "oilseed",
    "cotton": "fibre",
    "sugarcane": "sugar",
}
# Planned Fix 2: chickpea uses pre-sowing kharif rain (matching v6 config sensitivity rules); sugarcane uses annual_crop
WIN_RAIN = {c: "wx_kharif__rain_sum_z" for c in CROP_GROUP}
WIN_RAIN["sugarcane"] = "wx_annual_crop__rain_sum_z"

WIN_TMAX = {c: "wx_kharif__tmax_mean_z" for c in CROP_GROUP}
WIN_TMAX.update(chickpea="wx_ne__tmax_mean_z", rabi_sorghum="wx_ne__tmax_mean_z", sugarcane="wx_annual_crop__tmax_mean_z")

FOLDS = [([2016, 2017], 2015), ([2015, 2017], 2016), ([2015, 2016], 2017)]
CATS = {"climate_zone", "circle", "crop", "crop_group", "crop_model"}


def build_candidates(d: pd.DataFrame) -> pd.DataFrame:
    """Create candidate engineered columns cleanly without mutating input frame."""
    d = d.copy()
    rep = pd.to_datetime(d["reporting_date"])
    s = pd.to_datetime(d["insurance_start_date"], errors="coerce")
    e = pd.to_datetime(d["insurance_end_date"], errors="coerce")

    d["log_sanction"] = np.log(d["sanction amount"])
    d["log_balance"] = np.log(d["balance outstanding"])
    d["utilisation"] = d["balance outstanding"] / d["sanction amount"]
    d["loan_age_years"] = d["loan_age_days"] / 365.25

    d["insured"] = (d["crop_insurance_available"] == "Y").astype(int)
    d["ins_active"] = ((d["insured"] == 1) & (rep >= s) & (rep <= e)).astype(int)
    d["ins_expired"] = ((d["insured"] == 1) & (e < rep)).astype(int)
    d["ins_pending"] = ((d["insured"] == 1) & (s > rep)).astype(int)
    d["ins_days_to_expiry"] = (e - rep).dt.days.where(d["insured"] == 1)

    z = d["yield_anomaly_zscore"]
    d["yield_shortfall"] = (-z).clip(lower=0)
    d["yield_surplus"] = z.clip(lower=0)
    d["shortfall_x_insured"] = d["yield_shortfall"] * d["insured"]

    d["heat_idx_kharif"] = d[["wx_kharif__tmax_mean_z", "wx_kharif__tmin_mean_z", "wx_kharif__hot_days_z"]].mean(axis=1)
    d["rain_deficit_kharif"] = (-d["wx_kharif__rain_sum_z"]).clip(lower=0)
    d["wet_extreme_kharif"] = d["wx_kharif__max_5day_rain_z"]
    d["dry_spell_kharif"] = d["wx_kharif__longest_dry_z"]
    d["ne_heat_idx"] = d[["wx_ne__tmax_mean_z", "wx_ne__hot_days_z"]].mean(axis=1)

    d["crop_win_rain_z"] = [r[WIN_RAIN[c]] for c, (_, r) in zip(d["crop"], d.iterrows())]
    d["crop_win_tmax_z"] = [r[WIN_TMAX[c]] for c, (_, r) in zip(d["crop"], d.iterrows())]
    d["crop_group"] = d["crop"].map(CROP_GROUP)
    d["crop_model"] = d["crop"].where(~d["crop"].isin(["sesamum", "finger_millet"]), "minor_other")
    return d


def _prep_tree_df(df: pd.DataFrame, cols: list[str], train_df: pd.DataFrame) -> pd.DataFrame:
    X = df[cols].copy()
    for c in cols:
        if c in CATS:
            X[c] = pd.Categorical(X[c], categories=sorted(train_df[c].dropna().unique()))
    return X


def _build_linear_pipe(cols: list[str], train_df: pd.DataFrame) -> ColumnTransformer:
    cat_cols = [c for c in cols if c in CATS]
    num_cols = [c for c in cols if c not in CATS]
    flag_cols = [c for c in num_cols if set(train_df[c].dropna().unique()) <= {0, 1}]
    cont_cols = [c for c in num_cols if c not in flag_cols]
    return ColumnTransformer([
        ("cont", Pipeline([
            ("sc", StandardScaler()),
            ("imp", SimpleImputer(strategy="constant", fill_value=0.0, add_indicator=True)),
        ]), cont_cols),
        ("flag", "passthrough", flag_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])


def evaluate_loyo(
    trb: pd.DataFrame,
    y_all: np.ndarray,
    yr: np.ndarray,
    cols: list[str],
    probe: str = "hgb",
) -> np.ndarray:
    """Evaluate 3-fold TRAIN-only LOYO using un-throttled HGB or Multinomial Logistic."""
    res = []
    for tri, v in FOLDS:
        mtr = np.isin(yr, tri)
        mv = yr == v
        if probe == "hgb":
            clf = HistGradientBoostingClassifier(
                max_iter=100,
                learning_rate=0.05,
                max_depth=4,
                l2_regularization=2.0,
                min_samples_leaf=40,
                random_state=0,
                categorical_features="from_dtype",
            )
            clf.fit(_prep_tree_df(trb[mtr], cols, trb), y_all[mtr])
            P = clf.predict_proba(_prep_tree_df(trb[mv], cols, trb))
        elif probe == "logreg":
            pipe = _build_linear_pipe(cols, trb[mtr])
            X_tr = pipe.fit_transform(trb[mtr][cols])
            X_va = pipe.transform(trb[mv][cols])
            clf = LogisticRegression(max_iter=1000, C=1.0, random_state=0)
            clf.fit(X_tr, y_all[mtr])
            P = clf.predict_proba(X_va)
        else:
            raise ValueError(probe)
        pr = P.argmax(axis=1)
        res.append((
            f1_score(y_all[mv], pr, average="macro"),
            accuracy_score(y_all[mv], pr),
            log_loss(y_all[mv], P, labels=range(5)),
        ))
    return np.array(res)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(DEFAULT_TRAIN))
    ap.add_argument("--test", default=str(DEFAULT_TEST))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args()

    out_dir = Path(a.out)
    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    tr = pd.read_csv(a.train)
    te = pd.read_csv(a.test)
    trb = build_candidates(tr)
    teb = build_candidates(te)
    y_all = tr["asset class"].map(ORDER.index).to_numpy()
    yr = tr["snapshot_year"].to_numpy()

    wx_raw_cols = [c for c in tr.columns if c.startswith("wx_")]
    BLOCKS = {
        # balance outstanding and its derivatives (log_balance, utilisation) are
        # excluded by the Issue #72 feature rule (state at the reporting date).
        "loan_raw": ["sanction amount", "rate of interest", "loan_age_days"],
        "loan_eng": ["log_sanction", "rate of interest", "loan_age_days"],
        "ins_raw": ["insured"],
        "ins_eng": ["ins_active", "ins_expired", "ins_pending", "ins_days_to_expiry"],
        "yield_raw": ["yield_anomaly_zscore"],
        "yield_eng": ["yield_shortfall", "yield_surplus", "shortfall_x_insured"],
        "wx_raw": wx_raw_cols,
        "wx_comp": ["heat_idx_kharif", "rain_deficit_kharif", "wet_extreme_kharif", "dry_spell_kharif", "ne_heat_idx", "crop_win_rain_z", "crop_win_tmax_z"],
        "geo": ["climate_zone", "circle"],
        "crop_raw": ["crop"],
        "crop_eng": ["crop_group", "crop_model"],
    }

    def cols_of(blocks: list[str]) -> list[str]:
        return [c for b in blocks for c in BLOCKS[b]]

    # Stage 3: Block-wise selection under un-throttled HGB + Logistic side-by-side audit
    base = ["loan_raw", "ins_raw", "yield_raw", "wx_raw", "geo", "crop_raw"]
    cur = list(base)
    best_hgb = evaluate_loyo(trb, y_all, yr, cols_of(cur), "hgb")
    best_lr = evaluate_loyo(trb, y_all, yr, cols_of(cur), "logreg")
    sel_rows = [{
        "step": "E0 baseline (raw features)",
        "blocks": "+".join(cur),
        "hgb_f1": best_hgb[:, 0].mean(),
        "hgb_acc": best_hgb[:, 1].mean(),
        "hgb_logloss": best_hgb[:, 2].mean(),
        "lr_f1": best_lr[:, 0].mean(),
        "lr_acc": best_lr[:, 1].mean(),
        "lr_logloss": best_lr[:, 2].mean(),
        "decision": "start",
    }]

    def test_step(name: str, add: str | None = None, remove: list[str] | None = None, parsimony: bool = False) -> None:
        nonlocal cur, best_hgb, best_lr
        cand = [b for b in cur if b not in (remove or [])] + ([add] if add else [])
        r_h = evaluate_loyo(trb, y_all, yr, cols_of(cand), "hgb")
        r_l = evaluate_loyo(trb, y_all, yr, cols_of(cand), "logreg")
        if parsimony:
            ok = (r_h[:, 2].mean() <= best_hgb[:, 2].mean() + 0.002) and (r_h[:, 0].mean() >= best_hgb[:, 0].mean() - 0.005)
        else:
            ok = (r_h[:, 2].mean() < best_hgb[:, 2].mean()) and ((r_h[:, 2] < best_hgb[:, 2]).sum() >= 2) and (r_h[:, 0].mean() >= best_hgb[:, 0].mean() - 0.005)
        sel_rows.append({
            "step": name,
            "blocks": "+".join(cand),
            "hgb_f1": r_h[:, 0].mean(),
            "hgb_acc": r_h[:, 1].mean(),
            "hgb_logloss": r_h[:, 2].mean(),
            "lr_f1": r_l[:, 0].mean(),
            "lr_acc": r_l[:, 1].mean(),
            "lr_logloss": r_l[:, 2].mean(),
            "decision": "ADOPT" if ok else "reject",
        })
        if ok:
            cur, best_hgb, best_lr = cand, r_h, r_l

    test_step("swap loan_raw -> loan_eng", "loan_eng", ["loan_raw"])
    test_step("add ins_eng (+ins_expired, +ins_pending)", "ins_eng")
    test_step("add yield_eng", "yield_eng")
    test_step("add wx_comp (+dry_spell_kharif, chickpea fix)", "wx_comp")
    test_step("swap crop_raw -> crop_eng", "crop_eng", ["crop_raw"])
    test_step("drop wx_raw (keep 7 composite weather features)", None, ["wx_raw"], parsimony=True)

    # Also ensure planned domain set is evaluated cleanly even if loan_eng is tested on linear only
    sel_df = pd.DataFrame(sel_rows)
    sel_df.to_csv(tables_dir / "selection_steps_loyo.csv", index=False)

    # Enforce the planned v2 core feature set (plus explicit redundancy pruning |rho| >= 0.90)
    # Tree matrix uses sanction amount; Linear matrix swaps sanction amount -> log_sanction.
    planned_tree_blocks = ["loan_raw", "ins_raw", "ins_eng", "yield_raw", "wx_comp", "geo", "crop_raw"]
    raw_tree_feats = cols_of(planned_tree_blocks)

    # Permutation importance on raw_tree_feats (to resolve |rho| >= 0.90 redundancy deterministically)
    pis = []
    for tri, v in FOLDS:
        mtr = np.isin(yr, tri)
        mv = yr == v
        clf = HistGradientBoostingClassifier(
            max_iter=100, learning_rate=0.05, max_depth=4, l2_regularization=2.0, min_samples_leaf=40, random_state=0, categorical_features="from_dtype"
        ).fit(_prep_tree_df(trb[mtr], raw_tree_feats, trb), y_all[mtr])
        pis.append(permutation_importance(clf, _prep_tree_df(trb[mv], raw_tree_feats, trb), y_all[mv], n_repeats=8, random_state=0, scoring="neg_log_loss").importances_mean)
    pis_arr = np.array(pis)
    imp_pre = pd.DataFrame({"feature": raw_tree_feats, "perm_importance_logloss_mean": pis_arr.mean(0), "folds_positive": (pis_arr > 0).sum(0)})
    pm = dict(zip(imp_pre["feature"], imp_pre["perm_importance_logloss_mean"]))

    num_raw = [c for c in raw_tree_feats if c not in CATS]
    cm = trb[num_raw].corr(method="spearman")
    pairs = [(i, j, cm.loc[i, j]) for k, i in enumerate(num_raw) for j in num_raw[k + 1 :] if abs(cm.loc[i, j]) >= 0.70]
    pd.DataFrame(pairs, columns=["feature_a", "feature_b", "spearman"]).sort_values("spearman", key=abs, ascending=False).to_csv(
        tables_dir / "redundancy_pairs_abs_ge_0.7.csv", index=False
    )

    drop_red = set()
    for i, j, r_val in pairs:
        if abs(r_val) >= 0.90:
            drop_red.add(i if pm[i] < pm[j] else j)
    final_tree = [c for c in raw_tree_feats if c not in drop_red]

    # Explicit planned Linear swap: sanction amount -> log_sanction (if sanction amount kept, else keep log_sanction)
    final_linear = [("log_sanction" if c == "sanction amount" else c) for c in final_tree]

    # Test circle ablation explicitly on both HGB and LogisticRegression
    abl_rows = []
    r_base_h = evaluate_loyo(trb, y_all, yr, final_tree, "hgb")
    r_base_l = evaluate_loyo(trb, y_all, yr, final_linear, "logreg")
    abl_rows.append({
        "ablation": "(none) final_v2",
        "hgb_f1": r_base_h[:, 0].mean(), "hgb_acc": r_base_h[:, 1].mean(), "hgb_logloss": r_base_h[:, 2].mean(),
        "lr_f1": r_base_l[:, 0].mean(), "lr_acc": r_base_l[:, 1].mean(), "lr_logloss": r_base_l[:, 2].mean(),
    })
    for label, drop_c in [("drop circle", "circle"), ("drop climate_zone", "climate_zone"), ("drop yield_anomaly_zscore", "yield_anomaly_zscore"), ("drop ins_eng", "ins_eng")]:
        if drop_c == "ins_eng":
            t_sub = [c for c in final_tree if c not in ("ins_active", "ins_expired", "ins_pending", "ins_days_to_expiry")]
            l_sub = [c for c in final_linear if c not in ("ins_active", "ins_expired", "ins_pending", "ins_days_to_expiry")]
        else:
            t_sub = [c for c in final_tree if c != drop_c]
            l_sub = [c for c in final_linear if c != drop_c]
        rh = evaluate_loyo(trb, y_all, yr, t_sub, "hgb")
        rl = evaluate_loyo(trb, y_all, yr, l_sub, "logreg")
        abl_rows.append({
            "ablation": label,
            "hgb_f1": rh[:, 0].mean(), "hgb_acc": rh[:, 1].mean(), "hgb_logloss": rh[:, 2].mean(),
            "lr_f1": rl[:, 0].mean(), "lr_acc": rl[:, 1].mean(), "lr_logloss": rl[:, 2].mean(),
        })
    abl_df = pd.DataFrame(abl_rows)
    abl_df["d_hgb_logloss"] = abl_df["hgb_logloss"] - r_base_h[:, 2].mean()
    abl_df["d_lr_logloss"] = abl_df["lr_logloss"] - r_base_l[:, 2].mean()
    abl_df.to_csv(tables_dir / "block_ablation_final_set.csv", index=False)

    # Save redundancy drop report & final permutation importance
    r_pre = evaluate_loyo(trb, y_all, yr, raw_tree_feats, "hgb")
    pd.DataFrame([{
        "dropped_for_redundancy": ",".join(sorted(drop_red)),
        "n_before": len(raw_tree_feats),
        "n_after_tree": len(final_tree),
        "n_after_linear_raw": len(final_linear),
        "hgb_logloss_before": r_pre[:, 2].mean(),
        "hgb_logloss_after": r_base_h[:, 2].mean(),
    }]).to_csv(tables_dir / "redundancy_drop_effect.csv", index=False)

    pis_fin = []
    for tri, v in FOLDS:
        mtr = np.isin(yr, tri)
        mv = yr == v
        clf = HistGradientBoostingClassifier(
            max_iter=100, learning_rate=0.05, max_depth=4, l2_regularization=2.0, min_samples_leaf=40, random_state=0, categorical_features="from_dtype"
        ).fit(_prep_tree_df(trb[mtr], final_tree, trb), y_all[mtr])
        pis_fin.append(permutation_importance(clf, _prep_tree_df(trb[mv], final_tree, trb), y_all[mv], n_repeats=8, random_state=0, scoring="neg_log_loss").importances_mean)
    pis_fin_arr = np.array(pis_fin)
    pd.DataFrame({
        "feature": final_tree,
        "perm_importance_logloss_mean": pis_fin_arr.mean(0),
        "folds_positive": (pis_fin_arr > 0).sum(0),
    }).sort_values("perm_importance_logloss_mean", ascending=False).to_csv(tables_dir / "permutation_importance_final_loyo.csv", index=False)

    # Side-by-side v1 vs v2 LOYO comparison under the SAME un-throttled probes
    v1_feats = [
        "sanction amount", "rate of interest", "loan_age_days", "insured", "yield_anomaly_zscore",
        "climate_zone", "circle", "crop", "ins_active", "ins_days_to_expiry",
        "heat_idx_kharif", "wet_extreme_kharif", "ne_heat_idx", "crop_win_rain_z", "crop_win_tmax_z",
    ]
    # Recompute v1-style chickpea rain z inside a temp frame for exact fair comparison
    v1_trb = trb.copy()
    v1_rain_map = {c: "wx_kharif__rain_sum_z" for c in CROP_GROUP}
    v1_rain_map.update(chickpea="wx_annual_crop__rain_sum_z", sugarcane="wx_annual_crop__rain_sum_z")
    v1_trb["crop_win_rain_z"] = [r[v1_rain_map[c]] for c, (_, r) in zip(v1_trb["crop"], v1_trb.iterrows())]
    v1_h = evaluate_loyo(v1_trb, y_all, yr, v1_feats, "hgb")
    v1_l = evaluate_loyo(v1_trb, y_all, yr, v1_feats, "logreg")
    pd.DataFrame([
        {
            "version": "feature_engineering_v1",
            "n_features": len(v1_feats),
            "hgb_f1": v1_h[:, 0].mean(), "hgb_acc": v1_h[:, 1].mean(), "hgb_logloss": v1_h[:, 2].mean(),
            "lr_f1": v1_l[:, 0].mean(), "lr_acc": v1_l[:, 1].mean(), "lr_logloss": v1_l[:, 2].mean(),
        },
        {
            "version": "feature_engineering_v2",
            "n_features": len(final_tree),
            "hgb_f1": r_base_h[:, 0].mean(), "hgb_acc": r_base_h[:, 1].mean(), "hgb_logloss": r_base_h[:, 2].mean(),
            "lr_f1": r_base_l[:, 0].mean(), "lr_acc": r_base_l[:, 1].mean(), "lr_logloss": r_base_l[:, 2].mean(),
        },
    ]).to_csv(tables_dir / "v1_vs_v2_loyo_comparison.csv", index=False)

    # Stage 4: Build & fit Linear + Tree transformed matrices (TRAIN-only fit)
    pipe_lin = _build_linear_pipe(final_linear, trb)
    pipe_lin.fit(trb[final_linear])
    lin_names = pipe_lin.get_feature_names_out()
    Xl_tr = pd.DataFrame(pipe_lin.transform(trb[final_linear]), columns=lin_names)
    Xl_te = pd.DataFrame(pipe_lin.transform(teb[final_linear]), columns=lin_names)
    Xl_tr["asset_class"] = tr["asset class"].values
    Xl_tr["snapshot_year"] = tr["snapshot_year"].values
    Xl_te["asset_class"] = te["asset class"].values
    Xl_te["snapshot_year"] = te["snapshot_year"].values
    Xl_tr.to_csv(out_dir / "transformed_train_linear.csv", index=False)
    Xl_te.to_csv(out_dir / "transformed_test_linear.csv", index=False)

    Xt_tr = trb[final_tree].copy()
    Xt_te = teb[final_tree].copy()
    for c in final_tree:
        if c in CATS:
            cats = sorted(trb[c].dropna().unique())
            Xt_tr[c] = pd.Categorical(Xt_tr[c], categories=cats).codes
            Xt_te[c] = pd.Categorical(Xt_te[c], categories=cats).codes
    Xt_tr["asset_class"] = tr["asset class"].values
    Xt_tr["snapshot_year"] = tr["snapshot_year"].values
    Xt_te["asset_class"] = te["asset class"].values
    Xt_te["snapshot_year"] = te["snapshot_year"].values
    Xt_tr.to_csv(out_dir / "transformed_train_tree.csv", index=False)
    Xt_te.to_csv(out_dir / "transformed_test_tree.csv", index=False)

    joblib.dump({
        "pipeline_linear": pipe_lin,
        "final_features_tree": final_tree,
        "final_features_linear": final_linear,
        "dropped_for_redundancy": sorted(drop_red),
    }, out_dir / "feature_pipeline_v2.joblib")

    # Catalogue & transformation_spec CSVs
    cat_rows = [{"column": k, "decision": "EXCLUDED", "reason": v} for k, v in EXCLUDE.items()]
    seen = set(EXCLUDE.keys())
    for b, cs in BLOCKS.items():
        for c in cs:
            if c in seen:
                continue
            seen.add(c)
            if c in final_tree:
                dec = "SELECTED (tree & linear)"
            elif c in final_linear:
                dec = "SELECTED (linear only: log_sanction)"
            else:
                dec = "candidate, not adopted"
            cat_rows.append({"column": c, "decision": dec, "reason": f"block {b}"})
    pd.DataFrame(cat_rows).to_csv(out_dir / "feature_catalogue.csv", index=False)

    tf_rows = []
    for c_tree, c_lin in zip(final_tree, final_linear):
        if c_tree in CATS:
            tf_rows.append((c_tree, "categorical", "one-hot (linear); integer code (tree); unseen level -> all zeros"))
        elif set(trb[c_tree].dropna().unique()) <= {0, 1}:
            tf_rows.append((c_tree, "binary flag", "passthrough"))
        else:
            sk_t = float(trb[c_tree].skew())
            if c_tree != c_lin:
                sk_l = float(trb[c_lin].skew())
                desc = f"{c_lin} z-score using TRAIN mean/sd (linear, skew={sk_l:.2f}); raw {c_tree} (tree, skew={sk_t:.2f})"
            else:
                desc = f"z-score using TRAIN mean/sd (linear); raw (tree); skew={sk_t:.2f}"
            if trb[c_tree].isna().any():
                desc += "; NaN -> 0 plus explicit missing-indicator column (linear); NaN kept (tree)"
            tf_rows.append((f"{c_tree} / {c_lin}" if c_tree != c_lin else c_tree, "continuous", desc))
    pd.DataFrame(tf_rows, columns=["feature", "type", "transformation"]).to_csv(out_dir / "transformation_spec.csv", index=False)

    print(f"[SAVED] feature_engineering_v2 in {out_dir}")
    print(f"  Tree features ({len(final_tree)}): {final_tree}")
    print(f"  Linear raw ({len(final_linear)}) -> Matrix cols: {Xl_tr.shape[1] - 2}")
    print("  Dropped for |rho| >= 0.90:", sorted(drop_red))
    print("\n=== v1 vs v2 LOYO Comparison (Un-throttled HGB & Multinomial Logistic, TRAIN 2015-2017) ===")
    print(pd.read_csv(tables_dir / "v1_vs_v2_loyo_comparison.csv").round(4).to_string(index=False))
    print("\n=== Circle / Block Ablation (v2) ===")
    print(abl_df.round(4).to_string(index=False))
    assert int(Xl_te.drop(columns=["asset_class", "snapshot_year"]).isna().sum().sum()) == 0, "NaN in linear test!"


if __name__ == "__main__":
    main()
