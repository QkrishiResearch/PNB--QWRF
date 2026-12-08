"""
Generate Synthetic Training Dataset v7 (Issue #72 — Zero Test-Year Leakage).

Identical in portfolio structure, seed, Top-4 district crop allocation (2015-2017),
and crop-specific weather sensitivity rules to v6, but replaces full-5-year LOYO
weather and yield z-scores with:
  - Train (2015-2017): LOYO strictly within {2015, 2016, 2017}
  - Test  (2018-2019): strictly prior-year expanding normals (< test_year)

All deliverables are written strictly inside issue_72/v7_dataset/results/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
GITHUB_REPO = (REPO_ROOT / "github_repo") if (REPO_ROOT / "github_repo").exists() else REPO_ROOT
V7_DIR = Path(__file__).resolve().parent
V6_SCRIPT_DIR = V7_DIR.parent / "v6_dataset"
RESULTS_DIR = V7_DIR / "results"

for p in (
    GITHUB_REPO,
    GITHUB_REPO / "synthetic_portfolio",
    GITHUB_REPO / "synthetic_training_dataset",
    V6_SCRIPT_DIR,
    V7_DIR,
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from build_v7_anomalies import build_v7_anomalies  # noqa: E402
from generate_synthetic_portfolio import apportion, expand_counts, generate, sha256_of  # noqa: E402
from generate_training_dataset import ASSET_ORDER, assign_snapshots, make_insurance, wx_name  # noqa: E402
from generate_v6 import _build_v6_columns, _load_top4_crop_weights, _pnb_columns  # noqa: E402

V6_CONFIG_PATH = V6_SCRIPT_DIR / "synthetic_training_config_v6.json"


def _load_v7_weather_pivot(wx_df: pd.DataFrame, weather_cols: list[str]) -> pd.DataFrame:
    """Pivot v7 weather anomalies to one row per (district_code, year) with wx_* names."""
    piv = wx_df.pivot(index=["district_code", "year"], columns="weather_feature", values="anomaly_z")
    piv = piv[weather_cols].rename(columns={c: wx_name(c) for c in weather_cols}).reset_index()
    piv.columns.name = None
    return piv


def _write_v7_data_dictionary(out_path: Path, cfg: dict) -> None:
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
        ("agri sector", "feature", "Crop Production (100% of v7 accounts)."),
        ("sanction amount", "feature", "Sanctioned amount (INR)."),
        ("rate of interest", "feature", "Interest rate (%)."),
        ("balance outstanding", "feature", "Outstanding balance (INR)."),
        ("loan_age_days", "feature", "Days from account open date to reporting date."),
        ("district_code", "feature", "Official AP district code (502-523)."),
        ("district_name", "feature", "Official district name."),
        ("climate_zone", "feature", "District climate cluster (similarity group)."),
    ]
    for w in cfg["weather_feature_columns"]:
        rows.append((
            wx_name(w),
            "feature",
            f"Zero-test-leakage anomaly z-score for {w}: train-only LOYO (2015-17) / prior-year (<T) test (2018-19); not imputed.",
        ))
    rows.extend([
        ("crop", "feature", "Top-4 area-weighted crop for that district (2015-17 reference)."),
        ("yield_anomaly_zscore", "feature", "Zero-test-leakage yield anomaly z-score: train-only LOYO (2015-17) / prior-year (<T) test (2018-19); not imputed."),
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


def build_v7_dataset(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    cand_cfg = (V6_SCRIPT_DIR / cfg["base_config"]).resolve()
    base_cfg_path = cand_cfg if cand_cfg.exists() else (GITHUB_REPO / "synthetic_portfolio" / "synthetic_config_v1.json")
    base_cfg = json.loads(base_cfg_path.read_text(encoding="utf-8"))

    base = json.loads(json.dumps(base_cfg))
    pnl = base["place_name_lists"]
    pnl["given_names"] = list(dict.fromkeys(pnl["given_names"] + cfg["extra_given_names"]))
    pnl["surnames"] = list(dict.fromkeys(pnl["surnames"] + cfg["extra_surnames"]))
    for key in ("product_mix_percent", "asset_class_percent"):
        base[key] = cfg[f"{key}_override"]
    seed = int(cfg["seed"])
    base["seed"] = seed
    base["total_accounts"] = int(cfg["total_accounts"])

    wx_anoms, yd_anoms = build_v7_anomalies(out_dir=RESULTS_DIR)
    wx_piv = _load_v7_weather_pivot(wx_anoms, cfg["weather_feature_columns"])
    district_codes = (
        wx_anoms[["district_name", "district_code"]]
        .drop_duplicates()
        .set_index("district_name")["district_code"]
        .to_dict()
    )
    reference = pd.read_csv(GITHUB_REPO / "address_expansion" / "pincode_reference_v1.csv", dtype=str)
    zones = pd.read_csv(GITHUB_REPO / "District Climate Zonal Clustering" / "district_zone_map_v1.csv")[
        ["district_code", "climate_zone"]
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
    frame = frame.merge(wx_piv, how="left", left_on=["district_code", "snapshot_year"], right_on=["district_code", "year"]).drop(columns="year")
    frame = frame.merge(zones, how="left", on="district_code")

    # Assign Top-4 area-weighted crops strictly from 2015-2017 district shares
    frame["crop"] = None
    for (dc, _sy), grp in frame.groupby(["district_code", "snapshot_year"], sort=True):
        counts = apportion(len(grp), top4_weights[int(dc)])
        frame.loc[grp.index, "crop"] = expand_counts(counts, rng)

    y_join = (
        yd_anoms[["district_code", "year", "crop", "yield_anomaly_zscore", "anomaly_status"]]
        .rename(columns={"year": "snapshot_year", "anomaly_status": "yield_anomaly_status"})
    )
    frame = frame.merge(y_join, how="left", on=["district_code", "snapshot_year", "crop"])
    frame["yield_anomaly_status"] = frame["yield_anomaly_status"].fillna("no_crop_data")

    clip = float(cfg["anomaly_z_clip"])
    rules = cfg["crop_weather_stress_rules"]
    crop_stress = np.zeros(len(frame), dtype=float)
    for i in range(len(frame)):
        rule = rules[str(frame.at[i, "crop"])]
        num = 0.0
        den = 0.0
        for feat, wt in rule["weights"].items():
            val = frame.at[i, wx_name(feat)]
            if pd.notna(val):
                num += float(wt) * float(np.clip(float(val), -clip, clip))
                den += abs(float(wt))
        crop_stress[i] = float(rule["sensitivity"]) * ((num / den) if den > 0.0 else 0.0)

    yield_z = frame["yield_anomaly_zscore"].to_numpy(dtype=float)
    ins_rows = [
        make_insurance(frame.iloc[i], float(crop_stress[i]), float(yield_z[i]), cfg, rng)
        for i in range(len(frame))
    ]
    ins_frame = pd.DataFrame(ins_rows)
    frame = pd.concat(
        [frame.reset_index(drop=True), ins_frame[["crop_insurance_available", "insurance_start_date", "insurance_end_date", "insurance_coverage_status"]]],
        axis=1,
    )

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
    score = signal + rng.normal(0.0, rs["noise_sd"], len(frame))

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


def main() -> None:
    cfg = json.loads(V6_CONFIG_PATH.read_text(encoding="utf-8"))
    frame, top4_table, diag = build_v7_dataset(cfg)

    cols_full = _build_v6_columns(cfg)
    cols_pnb = _pnb_columns(cfg)

    train_df = frame[frame["split"] == "train"].reset_index(drop=True)
    test_df = frame[frame["split"] == "test"].reset_index(drop=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tr_p = RESULTS_DIR / "synthetic_training_v7_train.csv"
    te_p = RESULTS_DIR / "synthetic_training_v7_test.csv"
    train_df[cols_full].to_csv(tr_p, index=False)
    test_df[cols_full].to_csv(te_p, index=False)
    train_df[cols_pnb].to_csv(RESULTS_DIR / "Financial_data_PNB_SYNTHETIC_v7_train.csv", index=False)
    test_df[cols_pnb].to_csv(RESULTS_DIR / "Financial_data_PNB_SYNTHETIC_v7_test.csv", index=False)
    _write_v7_data_dictionary(RESULTS_DIR / "synthetic_training_v7_data_dictionary.csv", cfg)
    top4_table.to_csv(RESULTS_DIR / "district_top4_crop_allocation_v7.csv", index=False)

    rep_rows = [
        ("meta", "label", cfg["label"]),
        ("meta", "dataset_version", "v7"),
        ("meta", "anomaly_protocol", "train_only_loyo_2015_2017__forward_chaining_2018_2019"),
        ("meta", "seed", str(cfg["seed"])),
        ("meta", "base_config_sha256", sha256_of(V6_CONFIG_PATH)),
        ("meta", "rows", str(len(frame))),
        ("meta", "n_features_weather_windows", str(len(cfg["weather_feature_columns"]))),
        ("meta", "signal_variance_share", f"{diag['signal_variance_share']:.4f}"),
        ("meta", "noise_sd", str(diag["noise_sd"])),
        ("file_sha256", "synthetic_training_v7_train.csv", sha256_of(tr_p)),
        ("file_sha256", "synthetic_training_v7_test.csv", sha256_of(te_p)),
        ("rows_by_split", "train", str(len(train_df))),
        ("rows_by_split", "test", str(len(test_df))),
    ]
    for crop_val, cnt in frame["crop"].value_counts().sort_index().items():
        rep_rows.append(("crop_counts", str(crop_val), str(int(cnt))))
    for cls_val, cnt in frame["asset class"].value_counts().items():
        rep_rows.append(("asset_class_all", str(cls_val), str(int(cnt))))
    pd.DataFrame(rep_rows, columns=["section", "key", "value"]).to_csv(
        RESULTS_DIR / "synthetic_training_report_v7.csv", index=False
    )

    print(f"[SAVED] v7 generated in {RESULTS_DIR}: train={len(train_df)}, test={len(test_df)}, cols={len(cols_full)}")
    print(f"  signal_variance_share={diag['signal_variance_share']:.4f} | weather cols={len(cfg['weather_feature_columns'])}")


if __name__ == "__main__":
    main()
