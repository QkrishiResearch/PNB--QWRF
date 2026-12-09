"""Verify v6 dataset integrity, crop area allocation, within-district crop differentiation, and baseline ML skill."""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score

V6_DIR = Path(__file__).resolve().parent
DATA_DIR = V6_DIR / "results"


def main() -> None:
    tr = pd.read_csv(DATA_DIR / "synthetic_training_v6_train.csv")
    te = pd.read_csv(DATA_DIR / "synthetic_training_v6_test.csv")
    dmap = pd.read_csv(DATA_DIR / "synthetic_training_v6_data_dictionary.csv")
    top4 = pd.read_csv(DATA_DIR / "district_top4_crop_allocation_v6.csv")

    full = pd.concat([tr, te], ignore_index=True)

    # 1. Basic structural & leakage checks
    assert (full["agri sector"] == "Crop Production").all(), "Expected 100% Crop Production!"
    assert full["crop"].notna().all(), "Expected 0 null crops!"
    assert set(tr["customer ID"]).isdisjoint(set(te["customer ID"])), "Customer overlap between train & test!"
    assert set(tr["snapshot_year"]) == {2015, 2016, 2017}
    assert set(te["snapshot_year"]) == {2018, 2019}
    assert full["account number"].is_unique, "Duplicate account numbers!"

    # 2. Verify every district has strictly <= 4 crops matching its Top-4 allocation
    for dc, grp in full.groupby("district_code"):
        allowed_crops = set(top4[top4["district_code"] == dc]["crop"])
        actual_crops = set(grp["crop"].unique())
        assert actual_crops == allowed_crops, f"District {dc} crop mismatch: {actual_crops} vs {allowed_crops}"

    # 3. Verify same weather in district produces different stress across crops
    full["is_stressed"] = full["asset class"].isin(["SMA 2", "NPA"])
    print("\n=== Sample Same-District, Same-Year Crop Differentiation in v6 ===")
    for dc, yr in [(502, 2018), (506, 2018), (511, 2019), (517, 2018)]:
        sub = full[(full["district_code"] == dc) & (full["snapshot_year"] == yr)]
        tbl = sub.groupby("crop", as_index=False).agg(
            n=("asset class", "count"),
            share_pct=("asset class", lambda s: round(len(s) / len(sub) * 100, 1)),
            stress_rate=("is_stressed", lambda s: round(s.mean() * 100, 1)),
            mean_yield_z=("yield_anomaly_zscore", lambda s: round(s.mean(), 2)),
        ).sort_values("n", ascending=False)
        dname = sub["district_name"].iloc[0]
        print(f"\nDistrict {dc} ({dname}) | Year {yr} (n={len(sub)}):")
        print(tbl.to_string(index=False))

    # 4. Baseline HistGradientBoosting check (zero forbidden cols, native NaNs)
    # Derive leakage-free insurance status flags from (reporting_date, insurance_start_date, insurance_end_date)
    for frame_part in (tr, te):
        rep = pd.to_datetime(frame_part["reporting_date"])
        end = pd.to_datetime(frame_part["insurance_end_date"], errors="coerce")
        start = pd.to_datetime(frame_part["insurance_start_date"], errors="coerce")
        frame_part["is_expired_at_rep"] = ((frame_part["crop_insurance_available"] == "Y") & (end < rep)).astype(float)
        frame_part["is_pending_at_rep"] = ((frame_part["crop_insurance_available"] == "Y") & (start > rep)).astype(float)

    feats_raw = [c for c in dmap.loc[dmap["role"] == "feature", "column"] if c in tr.columns and c not in ("snapshot_year", "zone")]
    feats_derived = feats_raw + ["is_expired_at_rep", "is_pending_at_rep"]

    def _fit_score(feat_cols: list[str], y_fit: pd.Series):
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
        return accuracy_score(te["asset class"], pred), f1_score(te["asset class"], pred, average="macro")

    acc_raw, f1_raw = _fit_score(feats_raw, tr["asset class"])
    acc_der, f1_der = _fit_score(feats_derived, tr["asset class"])

    shuf = tr["asset class"].sample(frac=1.0, random_state=42).reset_index(drop=True)
    shuf.index = tr.index
    s_acc, s_f1 = _fit_score(feats_derived, shuf)
    maj_acc = float((te["asset class"] == tr["asset class"].mode().iloc[0]).mean())

    print("\n=== v6 Baseline Asset-Class Classifier vs Controls (Train 2015-17 -> Test 2018-19) ===")
    print(f"HGB (role==feature, no snapshot_year, {len(feats_raw)} feats): Acc={acc_raw:.4f}, Macro-F1={f1_raw:.4f}")
    print(f"HGB (+ derived expired/pending status, {len(feats_derived)} feats): Acc={acc_der:.4f}, Macro-F1={f1_der:.4f}")
    print(f"Controls -> Majority Acc={maj_acc:.4f} | Shuffled Acc={s_acc:.4f}, Shuffled Macro-F1={s_f1:.4f}")
    assert acc_der > maj_acc and f1_der > s_f1, "Classifier did not beat controls!"
    print("[PASS] All v6 verification checks passed!")


if __name__ == "__main__":
    main()
