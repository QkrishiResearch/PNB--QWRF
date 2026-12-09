"""
Generate Synthetic Training Dataset v6 (Crop-Only, District Top-4 Area-Weighted,
Crop-Specific Weather Sensitivity Across Kharif / NE / Annual Crop Windows).

Outputs saved to:
  - github_repo/financial_train_test_data/v6/
  - train1/v6_synthetic_crops/results/
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
GITHUB_REPO = (REPO_ROOT / "github_repo") if (REPO_ROOT / "github_repo").exists() else REPO_ROOT
if str(GITHUB_REPO) not in sys.path:
    sys.path.insert(0, str(GITHUB_REPO))
if str(GITHUB_REPO / "synthetic_portfolio") not in sys.path:
    sys.path.insert(0, str(GITHUB_REPO / "synthetic_portfolio"))
if str(GITHUB_REPO / "synthetic_training_dataset") not in sys.path:
    sys.path.insert(0, str(GITHUB_REPO / "synthetic_training_dataset"))

from generate_synthetic_portfolio import (  # noqa: E402
    apportion,
    expand_counts,
    generate,
    sha256_of,
)
from generate_training_dataset import (  # noqa: E402
    ASSET_ORDER,
    assign_snapshots,
    load_crop_table,
    load_district_codes,
    load_weather,
    make_insurance,
    wx_name,
)

V6_DIR = Path(__file__).resolve().parent
CONFIG_PATH = V6_DIR / "synthetic_training_config_v6.json"


def _load_top4_crop_weights(
    crop_long_path: Path,
    ref_years: list[int],
    top_k: int = 4,
) -> tuple[dict[int, dict[str, float]], pd.DataFrame]:
    """
    Compute each district's Top-K eligible individual crops by mean cultivated area
    strictly over ref_years (2015-2017 training years) and return normalized weights.
    """
    elig_path = GITHUB_REPO / "CropModelEligibility" / "crop_model_eligibility_v1.csv"
    elig = pd.read_csv(elig_path)
    eligible_crops = set(elig.loc[elig["proceed_to_modelling"].astype(bool), "crop"].astype(str))

    cl = pd.read_csv(crop_long_path)
    ind = cl[
        cl["year"].isin(ref_years)
        & (~cl["is_aggregate"].fillna(False).astype(bool))
        & (~cl["is_group_category"].fillna(False).astype(bool))
        & (~cl["is_seasonal_component"].fillna(False).astype(bool))
        & (cl["crop"].astype(str).isin(eligible_crops))
    ].copy()

    mean_area = (
        ind.groupby(["district_code", "district_name", "crop"], as_index=False)["area_1000_ha"]
        .mean()
    )

    weights_by_dist: dict[int, dict[str, float]] = {}
    rows = []
    for (dc, dn), grp in mean_area.groupby(["district_code", "district_name"]):
        top = grp.sort_values(["area_1000_ha", "crop"], ascending=[False, True]).head(top_k)
        tot_area = float(top["area_1000_ha"].sum())
        w_map = {str(r.crop): float(r.area_1000_ha) / tot_area for r in top.itertuples(index=False)}
        weights_by_dist[int(dc)] = w_map
        for rank, r in enumerate(top.itertuples(index=False), start=1):
            rows.append(
                {
                    "district_code": int(dc),
                    "district_name": str(dn),
                    "rank": rank,
                    "crop": str(r.crop),
                    "mean_area_2015_2017_1000_ha": round(float(r.area_1000_ha), 4),
                    "top4_share_pct": round(float(r.area_1000_ha) / tot_area * 100.0, 2),
                }
            )
    return weights_by_dist, pd.DataFrame(rows)


def _load_yield_loyo(yield_path: Path) -> pd.DataFrame:
    """Load LOYO yield anomalies per (district_code, year, crop)."""
    yc = pd.read_csv(yield_path)
    keep = ["district_code", "year", "crop", "yield_anomaly_zscore", "anomaly_status"]
    return yc[keep].copy()


def _build_v6_columns(cfg: dict) -> list[str]:
    """Assemble full ordered output column list for v6."""
    wx_cols = [wx_name(c) for c in cfg["weather_feature_columns"]]
    return [
        "split", "snapshot_year", "reporting_date", "zone", "circle",
        "branch ID", "branch name", "customer ID", "customer name",
        "borrowers address", "pincode", "account number", "account open date",
        "facility type", "scheme code", "agri sector",
        "sanction amount", "rate of interest", "balance outstanding", "loan_age_days",
        "district_code", "district_name", "climate_zone",
        *wx_cols,
        "crop", "yield_anomaly_zscore", "yield_anomaly_status",
        "crop_insurance_available", "insurance_start_date", "insurance_end_date",
        "days_past_due", "overdue amount", "asset class", "npa_flag",
    ]


def _pnb_columns(cfg: dict) -> list[str]:
    return [
        "reporting_date", "zone", "circle", "branch ID", "branch name",
        "customer ID", "customer name", "borrowers address", "pincode",
        "account number", "account open date", "facility type", "scheme code",
        "agri sector", "sanction amount", "rate of interest", "balance outstanding",
        "overdue amount", "days_past_due", "asset class",
        *cfg["insurance_output_fields"],
    ]


def build_v6_dataset(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    cand_cfg = (V6_DIR / cfg["base_config"]).resolve()
    base_cfg_path = cand_cfg if cand_cfg.exists() else (GITHUB_REPO / "synthetic_portfolio" / "synthetic_config_v1.json")
    base_cfg = json.loads(base_cfg_path.read_text(encoding="utf-8"))

    # Expand synthetic name lists cleanly in memory so 11,000 crop accounts (>600 in Anantapuramu)
    # have unique synthetic names without touching v1's tracked config.
    base = json.loads(json.dumps(base_cfg))
    pnl = base["place_name_lists"]
    pnl["given_names"] = list(dict.fromkeys(pnl["given_names"] + cfg["extra_given_names"]))
    pnl["surnames"] = list(dict.fromkeys(pnl["surnames"] + cfg["extra_surnames"]))
    for key in ("product_mix_percent", "asset_class_percent"):
        base[key] = cfg[f"{key}_override"]
    seed = int(cfg["seed"])
    base["seed"] = seed
    base["total_accounts"] = int(cfg["total_accounts"])

    years = [int(s["year"]) for s in cfg["snapshots"]]
    weather_path = GITHUB_REPO / "weather_feature_engineering" / "weather_anomalies_v1.csv"
    yield_path = GITHUB_REPO / "yield_feature_engineering" / "yield_anomalies_v1.csv"

    reference = pd.read_csv(GITHUB_REPO / "address_expansion" / "pincode_reference_v1.csv", dtype=str)
    district_codes = load_district_codes(weather_path)
    weather = load_weather(weather_path, cfg["weather_feature_columns"], years, cfg["anomaly_method"])
    zones = pd.read_csv(GITHUB_REPO / "District Climate Zonal Clustering" / "district_zone_map_v1.csv")[
        ["district_code", "climate_zone"]
    ]
    yield_loyo = load_crop_table(yield_path, years)[
        ["district_code", "year", "crop", "yield_anomaly_zscore", "anomaly_status"]
    ]

    top4_weights, top4_table = _load_top4_crop_weights(
        GITHUB_REPO / "CropLongFormatv1" / "crop_long_v1.csv",
        ref_years=[int(y) for y in cfg["crop_allocation"]["area_reference_years"]],
        top_k=int(cfg["crop_allocation"]["top_k"]),
    )

    frame = generate(base, reference, district_codes)
    rng = np.random.default_rng(seed + 1)

    snapshots = cfg["snapshots"]
    frame["snapshot_year"] = assign_snapshots(frame, snapshots, rng)
    split_of = {s["year"]: s["split"] for s in snapshots}
    frame["split"] = frame["snapshot_year"].map(split_of)
    frame["reporting_date"] = frame["snapshot_year"].astype(str) + "-" + cfg["reporting_month_day"]

    rep = pd.to_datetime(frame["reporting_date"])
    start = pd.Timestamp(cfg["open_date_start"])
    latest = rep - pd.Timedelta(days=int(cfg["min_account_age_days"]))
    span = (latest - start).dt.days.to_numpy()
    offset = np.floor(rng.random(len(frame)) * (span + 1)).astype(int)
    opened = start + pd.to_timedelta(offset, unit="D")
    frame["account open date"] = opened.strftime("%Y-%m-%d")
    frame["loan_age_days"] = (rep - opened).dt.days

    frame["district_code"] = frame["_district"].map(district_codes).astype(int)
    frame = frame.rename(columns={"_district": "district_name"})
    frame = frame.merge(weather, how="left", left_on=["district_code", "snapshot_year"], right_on=["district_code", "year"]).drop(columns="year")
    frame = frame.merge(zones, how="left", on="district_code")

    # ---- Exact Area-Weighted Top-4 Crop Assignment per (district_code, snapshot_year) ----
    frame["crop"] = None
    for (dc, sy), grp in frame.groupby(["district_code", "snapshot_year"], sort=True):
        w_map = top4_weights[int(dc)]
        counts = apportion(len(grp), w_map)
        assigned_crops = expand_counts(counts, rng)
        frame.loc[grp.index, "crop"] = assigned_crops

    # Merge actual LOYO yield anomaly per (district_code, snapshot_year, crop), preserving NaNs
    y_join = yield_loyo.rename(columns={"year": "snapshot_year", "anomaly_status": "yield_anomaly_status"})
    frame = frame.merge(y_join, how="left", on=["district_code", "snapshot_year", "crop"])
    frame["yield_anomaly_status"] = frame["yield_anomaly_status"].fillna("no_crop_data")

    # ---- Crop-Specific Weather Stress Calculation (same district weather -> crop-distinct risk!) ----
    clip = float(cfg["anomaly_z_clip"])
    rules = cfg["crop_weather_stress_rules"]
    crop_stress = np.zeros(len(frame), dtype=float)

    for i in range(len(frame)):
        c_name = str(frame.at[i, "crop"])
        rule = rules[c_name]
        sens = float(rule["sensitivity"])
        w_dict = rule["weights"]
        num = 0.0
        den = 0.0
        for feat, wt in w_dict.items():
            val = frame.at[i, wx_name(feat)]
            if pd.notna(val):
                z_clipped = float(np.clip(float(val), -clip, clip))
                num += float(wt) * z_clipped
                den += abs(float(wt))
        raw_idx = (num / den) if den > 0.0 else 0.0
        crop_stress[i] = sens * raw_idx

    # ---- Insurance Generation (3 PNB-supplied fields as in v5) ----
    yield_z = frame["yield_anomaly_zscore"].to_numpy(dtype=float)
    ins_rows = [
        make_insurance(frame.iloc[i], float(crop_stress[i]), float(yield_z[i]), cfg, rng)
        for i in range(len(frame))
    ]
    ins_frame = pd.DataFrame(ins_rows)
    frame = pd.concat([frame.reset_index(drop=True), ins_frame[["crop_insurance_available", "insurance_start_date", "insurance_end_date", "insurance_coverage_status"]]], axis=1)

    # ---- Credit Risk Score & Within-Year Asset-Class Ranking ----
    rs = cfg["risk_score"]
    status = frame["insurance_coverage_status"]
    uncovered = status.isin(["Not Insured", "Pending"]).to_numpy()
    expired = (status == "Expired").to_numpy()
    outstanding = frame["balance outstanding"].to_numpy(dtype=float)

    def _z(vals: np.ndarray) -> np.ndarray:
        return (vals - vals.mean()) / vals.std()

    yshort = np.where(np.isnan(yield_z), 0.0, np.clip(-yield_z, -clip, clip))
    signal = (
        rs["weather"] * crop_stress
        + rs["yield_shortfall"] * yshort
        + rs["uninsured_agri"] * uncovered
        + rs["expired_policy"] * expired
        + rs["log_sanction"] * _z(np.log(frame["sanction amount"].to_numpy(dtype=float)))
        + rs["interest_rate"] * _z(frame["rate of interest"].to_numpy(dtype=float))
        + rs["account_age"] * _z(frame["loan_age_days"].to_numpy(dtype=float))
    )
    noise = rng.normal(0.0, rs["noise_sd"], len(frame))
    score = signal + noise

    shares = {k: float(v) for k, v in base["asset_class_percent"].items()}
    asset = np.empty(len(frame), dtype=object)
    for y_val in sorted(frame["snapshot_year"].unique()):
        idx = np.flatnonzero(frame["snapshot_year"].to_numpy() == y_val)
        order = idx[np.argsort(score[idx], kind="stable")]
        counts = apportion(len(idx), shares)
        cursor = 0
        for cls in ASSET_ORDER:
            asset[order[cursor : cursor + counts[cls]]] = cls
            cursor += counts[cls]

    frame["asset class"] = asset
    frame["npa_flag"] = (frame["asset class"] == "NPA").astype(int)

    dpd = np.zeros(len(frame), dtype=int)
    overdue = np.zeros(len(frame), dtype=int)
    for i, cls in enumerate(asset):
        lo, hi = base_cfg["dpd_range"][cls]
        dpd[i] = int(rng.integers(lo, hi + 1))
        olo, ohi = base_cfg["overdue_to_outstanding_range"][cls]
        overdue[i] = round(outstanding[i] * float(rng.uniform(olo, ohi))) if dpd[i] else 0
    frame["days_past_due"] = dpd
    frame["overdue amount"] = overdue

    diag = {
        "signal_variance_share": float(np.var(signal) / np.var(score)),
        "noise_sd": float(rs["noise_sd"]),
        "crop_stress_std": float(np.std(crop_stress)),
    }
    return frame, top4_table, diag


def _write_data_dictionary(out_path: Path, cfg: dict) -> None:
    rows = [
        ("split", "split", "train or test (out-of-time: 2015-2017 train, 2018-2019 test)."),
        ("snapshot_year", "feature", "Reporting year of the snapshot."),
        ("reporting_date", "feature_raw_date", "Snapshot reporting date."),
        ("zone", "feature", "Administrative zone."),
        ("circle", "feature", "Administrative circle."),
        ("branch ID", "identifier_exclude", "Branch identifier."),
        ("branch name", "identifier_exclude", "Branch name."),
        ("customer ID", "identifier_exclude", "Synthetic customer id."),
        ("customer name", "identifier_exclude", "Synthetic customer name."),
        ("borrowers address", "identifier_exclude", "Synthetic address."),
        ("pincode", "geo_id", "Mapped district pincode."),
        ("account number", "identifier_exclude", "Synthetic account number."),
        ("account open date", "feature_raw_date", "Account opening date (2015-2019)."),
        ("facility type", "feature", "Facility type (Kisan Credit Card)."),
        ("scheme code", "feature", "Scheme code (KCC02)."),
        ("agri sector", "feature", "Crop Production (100% of v6 accounts)."),
        ("sanction amount", "feature", "Sanctioned amount (INR)."),
        ("rate of interest", "feature", "Interest rate (%)."),
        ("balance outstanding", "feature", "Outstanding balance (INR)."),
        ("loan_age_days", "feature", "Days from account open date to reporting date."),
        ("district_code", "feature", "Official AP district code (502-523)."),
        ("district_name", "feature", "Official district name."),
        ("climate_zone", "feature", "District climate cluster (similarity group)."),
    ]
    for w in cfg["weather_feature_columns"]:
        rows.append((wx_name(w), "feature", f"LOYO weather anomaly z-score for {w} (not imputed)."))
    rows.extend([
        ("crop", "feature", "Top-4 area-weighted crop for that district."),
        ("yield_anomaly_zscore", "feature", "LOYO yield anomaly z-score; blank when unavailable (not imputed)."),
        ("yield_anomaly_status", "feature", "Yield anomaly calculation status."),
        ("crop_insurance_available", "feature", "Y or N."),
        ("insurance_start_date", "feature_raw_date", "Policy start date (blank when N)."),
        ("insurance_end_date", "feature_raw_date", "Policy expiry date (blank when N)."),
        ("days_past_due", "leakage_exclude", "Target-derived DPD; exclude from predictors."),
        ("overdue amount", "leakage_exclude", "Target-derived overdue amount; exclude from predictors."),
        ("asset class", "target", "Standard, SMA 0, SMA 1, SMA 2, NPA."),
        ("npa_flag", "target_binary", "1 if NPA else 0."),
    ])
    pd.DataFrame(rows, columns=["column", "role", "description"]).to_csv(out_path, index=False)


def main() -> None:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    frame, top4_table, diag = build_v6_dataset(cfg)

    cols_full = _build_v6_columns(cfg)
    cols_pnb = _pnb_columns(cfg)

    train_df = frame[frame["split"] == "train"].reset_index(drop=True)
    test_df = frame[frame["split"] == "test"].reset_index(drop=True)

    out_dirs = [
        V6_DIR / "results",
    ]
    hashes = {}
    for od in out_dirs:
        od.mkdir(parents=True, exist_ok=True)
        tr_p = od / "synthetic_training_v6_train.csv"
        te_p = od / "synthetic_training_v6_test.csv"
        train_df[cols_full].to_csv(tr_p, index=False)
        test_df[cols_full].to_csv(te_p, index=False)
        train_df[cols_pnb].to_csv(od / "Financial_data_PNB_SYNTHETIC_train.csv", index=False)
        test_df[cols_pnb].to_csv(od / "Financial_data_PNB_SYNTHETIC_test.csv", index=False)
        _write_data_dictionary(od / "synthetic_training_v6_data_dictionary.csv", cfg)
        top4_table.to_csv(od / "district_top4_crop_allocation_v6.csv", index=False)
        hashes = {
            "train_sha256": sha256_of(tr_p),
            "test_sha256": sha256_of(te_p),
        }

    # Build concise summary report CSV
    rep_rows = [
        ("meta", "label", cfg["label"]),
        ("meta", "seed", str(cfg["seed"])),
        ("meta", "config_sha256", sha256_of(CONFIG_PATH)),
        ("meta", "rows", str(len(frame))),
        ("meta", "n_features_weather_windows", str(len(cfg["weather_feature_columns"]))),
        ("meta", "signal_variance_share", f"{diag['signal_variance_share']:.4f}"),
        ("meta", "noise_sd", str(diag["noise_sd"])),
        ("file_sha256", "synthetic_training_v6_train.csv", hashes["train_sha256"]),
        ("file_sha256", "synthetic_training_v6_test.csv", hashes["test_sha256"]),
        ("rows_by_split", "train", str(len(train_df))),
        ("rows_by_split", "test", str(len(test_df))),
    ]
    for crop_val, cnt in frame["crop"].value_counts().sort_index().items():
        rep_rows.append(("crop_counts", str(crop_val), str(int(cnt))))
    for cls_val, cnt in frame["asset class"].value_counts().items():
        rep_rows.append(("asset_class_all", str(cls_val), str(int(cnt))))

    rep_df = pd.DataFrame(rep_rows, columns=["section", "key", "value"])
    for od in out_dirs:
        rep_df.to_csv(od / "synthetic_training_report_v6.csv", index=False)

    print(f"[SAVED] v6 generated: train={len(train_df)} rows, test={len(test_df)} rows, cols={len(cols_full)}")
    print(f"  signal_variance_share={diag['signal_variance_share']:.4f} | weather cols={len(cfg['weather_feature_columns'])}")
    print("  Unique crops in v6:", sorted(frame["crop"].unique().tolist()))


if __name__ == "__main__":
    main()
