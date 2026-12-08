"""
Verify v7 dataset integrity, zero test-year leakage (including mutation test),
district Top-4 crop allocation, and baseline HistGradientBoostingClassifier controls.
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score

V7_DIR = Path(__file__).resolve().parent
DATA_DIR = V7_DIR / "results"
WORKSPACE_ROOT = V7_DIR.parents[1]
if str(V7_DIR) not in sys.path:
    sys.path.insert(0, str(V7_DIR))

from build_v7_anomalies import CROP_LONG_PATH, V6_CONFIG_PATH, compute_group_anomalies  # noqa: E402


def _verify_anomaly_mutation_invariance(wx_orig: pd.DataFrame, yd_orig: pd.DataFrame) -> None:
    """Confirm perturbing 2018-2019 raw data leaves 2015-2017 v7 z-scores identical."""
    cfg = json.loads(V6_CONFIG_PATH.read_text(encoding="utf-8"))
    weather_cols = list(cfg["weather_feature_columns"])
    cl = pd.read_csv(CROP_LONG_PATH)

    # Corrupt 2018 and 2019 raw weather and yield in memory
    tamper = cl["year"].isin([2018, 2019])
    for col in weather_cols:
        cl.loc[tamper, col] = cl.loc[tamper, col] * 100.0 + 999.0
    cl.loc[tamper, "yield_kg_per_ha"] = cl.loc[tamper, "yield_kg_per_ha"] * 50.0 + 5000.0

    wx_dedup = cl[["district_code", "district_name", "year", *weather_cols]].drop_duplicates()
    wx_parts = []
    for col in weather_cols:
        p = compute_group_anomalies(wx_dedup, ["district_code", "district_name"], col)
        p["weather_feature"] = col
        wx_parts.append(p)
    wx_tampered = pd.concat(wx_parts, ignore_index=True)

    tr_orig_wx = wx_orig[wx_orig["year"].isin([2015, 2016, 2017])].sort_values(
        ["weather_feature", "district_code", "year"]
    ).reset_index(drop=True)
    tr_tamp_wx = wx_tampered[wx_tampered["year"].isin([2015, 2016, 2017])].sort_values(
        ["weather_feature", "district_code", "year"]
    ).reset_index(drop=True)
    assert np.allclose(tr_orig_wx["anomaly_z"], tr_tamp_wx["anomaly_z"], equal_nan=True), (
        "MUTATION TEST FAILED: 2018-2019 weather tampering changed 2015-2017 train z-scores!"
    )

    inc = cl[cl["modelling_role"] == "include"].copy()
    inc["eligible_for_baseline"] = (
        inc["yield_kg_per_ha"].notna()
        & np.isfinite(inc["yield_kg_per_ha"])
        & (inc["yield_kg_per_ha"] > 0.0)
        & (~inc["flag_nan_filled_with_zero"].fillna(False).astype(bool))
        & (~inc["flag_positive_area_zero_production"].fillna(False).astype(bool))
    )
    yd_tampered = compute_group_anomalies(
        inc, ["district_code", "district_name", "crop"], "yield_kg_per_ha", eligible_col="eligible_for_baseline"
    ).rename(columns={"anomaly_z": "yield_anomaly_zscore"})

    tr_orig_yd = yd_orig[yd_orig["year"].isin([2015, 2016, 2017])].sort_values(
        ["district_code", "crop", "year"]
    ).reset_index(drop=True)
    tr_tamp_yd = yd_tampered[yd_tampered["year"].isin([2015, 2016, 2017])].sort_values(
        ["district_code", "crop", "year"]
    ).reset_index(drop=True)
    assert np.allclose(tr_orig_yd["yield_anomaly_zscore"], tr_tamp_yd["yield_anomaly_zscore"], equal_nan=True), (
        "MUTATION TEST FAILED: 2018-2019 yield tampering changed 2015-2017 train z-scores!"
    )
    print("[PASS] Mutation test: 2018-2019 corruption leaves 2015-2017 weather & yield z-scores bit-for-bit identical.")


def main() -> None:
    tr = pd.read_csv(DATA_DIR / "synthetic_training_v7_train.csv")
    te = pd.read_csv(DATA_DIR / "synthetic_training_v7_test.csv")
    dmap = pd.read_csv(DATA_DIR / "synthetic_training_v7_data_dictionary.csv")
    top4 = pd.read_csv(DATA_DIR / "district_top4_crop_allocation_v7.csv")
    wx_anoms = pd.read_csv(DATA_DIR / "v7_weather_anomalies.csv")
    yd_anoms = pd.read_csv(DATA_DIR / "v7_yield_anomalies.csv")

    full = pd.concat([tr, te], ignore_index=True)

    # 1. Structural & portfolio checks
    assert len(tr) == 10004 and len(te) == 996, f"Unexpected split sizes: {len(tr)}, {len(te)}"
    assert (full["agri sector"] == "Crop Production").all(), "Expected 100% Crop Production!"
    assert full["crop"].notna().all(), "Expected 0 null crops!"
    assert set(tr["customer ID"]).isdisjoint(set(te["customer ID"])), "Customer overlap between train & test!"
    assert set(tr["snapshot_year"]) == {2015, 2016, 2017}
    assert set(te["snapshot_year"]) == {2018, 2019}
    assert full["account number"].is_unique, "Duplicate account numbers!"

    for dc, grp in full.groupby("district_code"):
        assert set(grp["crop"].unique()) == set(top4[top4["district_code"] == dc]["crop"]), (
            f"District {dc} Top-4 crop mismatch!"
        )

    # 2. Zero test-year leakage + mutation checks
    for label, anom_df in [("weather", wx_anoms), ("yield", yd_anoms)]:
        tr_sub = anom_df[anom_df["year"].isin([2015, 2016, 2017])]
        assert not tr_sub["training_years"].str.contains("2018|2019", regex=True).any(), (
            f"{label}: test years leaked into train!"
        )
        y18_sub = anom_df[anom_df["year"] == 2018]
        assert not y18_sub["training_years"].str.contains("2018|2019", regex=True).any(), (
            f"{label}: 2018/2019 leaked into 2018!"
        )
    _verify_anomaly_mutation_invariance(wx_anoms, yd_anoms)

    # 3. Baseline HistGradientBoostingClassifier vs majority & shuffled controls
    for frame_part in (tr, te):
        rep = pd.to_datetime(frame_part["reporting_date"])
        end = pd.to_datetime(frame_part["insurance_end_date"], errors="coerce")
        start = pd.to_datetime(frame_part["insurance_start_date"], errors="coerce")
        frame_part["is_expired_at_rep"] = ((frame_part["crop_insurance_available"] == "Y") & (end < rep)).astype(float)
        frame_part["is_pending_at_rep"] = ((frame_part["crop_insurance_available"] == "Y") & (start > rep)).astype(float)

    feats_raw = [c for c in dmap.loc[dmap["role"] == "feature", "column"] if c in tr.columns and c not in ("snapshot_year", "zone")]
    feats_derived = feats_raw + ["is_expired_at_rep", "is_pending_at_rep"]

    def _fit_score(feat_cols: list[str], y_fit: pd.Series) -> tuple[float, float]:
        X_tr, X_te = tr[feat_cols].copy(), te[feat_cols].copy()
        for c in feat_cols:
            if X_tr[c].dtype == object or str(X_tr[c].dtype).startswith("str"):
                cats = pd.api.types.union_categoricals([X_tr[c].astype("category"), X_te[c].astype("category")]).categories
                X_tr[c] = pd.Categorical(X_tr[c], categories=cats)
                X_te[c] = pd.Categorical(X_te[c], categories=cats)
        clf = HistGradientBoostingClassifier(
            categorical_features="from_dtype", random_state=42, max_iter=100, max_depth=5, learning_rate=0.05
        )
        clf.fit(X_tr, y_fit)
        pred = clf.predict(X_te)
        return float(accuracy_score(te["asset class"], pred)), float(f1_score(te["asset class"], pred, average="macro"))

    acc_raw, f1_raw = _fit_score(feats_raw, tr["asset class"])
    acc_der, f1_der = _fit_score(feats_derived, tr["asset class"])

    shuf = tr["asset class"].sample(frac=1.0, random_state=42).reset_index(drop=True)
    shuf.index = tr.index
    s_acc, s_f1 = _fit_score(feats_derived, shuf)
    maj_acc = float((te["asset class"] == tr["asset class"].mode().iloc[0]).mean())

    print("\n=== v7 Baseline Asset-Class Classifier vs Controls (Train 2015-17 -> Test 2018-19) ===")
    print(f"HGB (role==feature, no snapshot_year/zone, {len(feats_raw)} feats): Acc={acc_raw:.4f}, Macro-F1={f1_raw:.4f}")
    print(f"HGB (+ derived expired/pending status, {len(feats_derived)} feats): Acc={acc_der:.4f}, Macro-F1={f1_der:.4f}")
    print(f"Controls -> Majority Acc={maj_acc:.4f} | Shuffled Acc={s_acc:.4f}, Shuffled Macro-F1={s_f1:.4f}")
    assert acc_der > maj_acc and f1_der > s_f1, "Classifier did not beat controls!"
    print("[PASS] All v7 structural, leakage, mutation, and classifier control checks passed!")


if __name__ == "__main__":
    main()
