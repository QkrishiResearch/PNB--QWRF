"""Code-path tests for Issue #74 (R3/R4): M6 linkage, M3 baseline, shortfall, reproducibility.

These exercise the functions directly and re-run the full pipeline in a temporary
directory, instead of only reading the committed result files.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

RISK_EAR_DIR = Path(__file__).resolve().parents[1]
if str(RISK_EAR_DIR.parent) not in sys.path:
    sys.path.insert(0, str(RISK_EAR_DIR.parent))

from risk_ear.exposure_at_risk import (  # noqa: E402
    RESULTS_DIR,
    _shortfall_share,
    compute_exposure_at_risk,
    load_ear_config,
)
from risk_ear.inputs_loader import (  # noqa: E402
    DEFAULT_M6_PREDS_PATH,
    DEFAULT_PORTFOLIO_PATH,
    attach_m6_predictions,
    baseline_production_1000_tons,
    load_upstream_inputs,
)
from risk_ear.risk_summaries import compute_r4_summaries  # noqa: E402

PII_COLUMNS = {"customer ID", "customer name", "borrowers address", "account number"}


@pytest.fixture(scope="module")
def portfolio() -> pd.DataFrame:
    return pd.read_csv(DEFAULT_PORTFOLIO_PATH)


@pytest.fixture(scope="module")
def m6_preds() -> pd.DataFrame:
    return pd.read_csv(DEFAULT_M6_PREDS_PATH)


# --- M6 linkage -----------------------------------------------------------------

def test_default_portfolio_is_v7_test_set():
    assert DEFAULT_PORTFOLIO_PATH.name == "synthetic_training_v7_test.csv"
    assert DEFAULT_PORTFOLIO_PATH.exists()


def test_attach_m6_accepts_aligned_v7_predictions(portfolio, m6_preds):
    out = attach_m6_predictions(portfolio, m6_preds)
    assert len(out) == len(portfolio)
    np.testing.assert_allclose(out["p_stress_m6"].to_numpy(), m6_preds["p_stress_sma2_npa"].to_numpy())
    assert out["account_ref"].str.fullmatch(r"[0-9a-f]{16}").all()
    assert out["account_ref"].is_unique


def test_attach_m6_rejects_row_count_mismatch(portfolio, m6_preds):
    with pytest.raises(ValueError, match="row count mismatch"):
        attach_m6_predictions(portfolio, m6_preds.iloc[:-1])


def test_attach_m6_rejects_reordered_predictions(portfolio, m6_preds):
    labels = m6_preds["y_true"].astype(str)
    i = 0
    j = int(np.flatnonzero(labels.to_numpy() != labels.iloc[i])[0])
    order = list(range(len(m6_preds)))
    order[i], order[j] = order[j], order[i]
    with pytest.raises(ValueError, match="does not align row-for-row"):
        attach_m6_predictions(portfolio, m6_preds.iloc[order].reset_index(drop=True))


def test_attach_m6_rejects_duplicate_or_missing_accounts(portfolio, m6_preds):
    dup = portfolio.copy()
    dup.loc[1, "account number"] = dup.loc[0, "account number"]
    with pytest.raises(ValueError, match="not unique"):
        attach_m6_predictions(dup, m6_preds)
    miss = portfolio.copy()
    miss["account number"] = miss["account number"].astype(object)
    miss.loc[0, "account number"] = np.nan
    with pytest.raises(ValueError, match="missing account numbers"):
        attach_m6_predictions(miss, m6_preds)


def test_attach_m6_rejects_invalid_probabilities(portfolio, m6_preds):
    bad = m6_preds.copy()
    bad.loc[0, "prob_NPA"] = np.nan
    with pytest.raises(ValueError, match="missing probabilities"):
        attach_m6_predictions(portfolio, bad)
    bad = m6_preds.copy()
    bad.loc[0, "p_stress_sma2_npa"] += 0.1
    with pytest.raises(ValueError, match="P\\(SMA 2\\) \\+ P\\(NPA\\)"):
        attach_m6_predictions(portfolio, bad)


# --- M3 baseline and shortfall ----------------------------------------------------

def test_baseline_uses_forecast_area_not_realised_area():
    m3 = pd.DataFrame(
        {
            "area_1000_ha": [999.0, 999.0, 999.0],  # realised target-year area: must not be used
            "predicted_area_1000_ha": [10.0, 0.0, np.nan],
            "baseline_mean_kg_per_ha": [500.0, 500.0, 500.0],
        }
    )
    base = baseline_production_1000_tons(m3)
    assert base.iloc[0] == pytest.approx(5.0)
    assert pd.isna(base.iloc[1]) and pd.isna(base.iloc[2])


def test_shortfall_is_clipped_to_unit_interval():
    base = pd.Series([100.0, 100.0, 100.0])
    fcst = pd.Series([-50.0, 120.0, 60.0])  # negative scenario low bound, surplus, normal
    sf = _shortfall_share(base, fcst)
    assert sf.tolist() == pytest.approx([1.0, 0.0, 0.4])


# --- Full pipeline -------------------------------------------------------------------

@pytest.fixture(scope="module")
def pipeline_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("risk_ear_run")
    cfg = load_ear_config()
    with pytest.MonkeyPatch.context() as mp:  # module scope: the autouse key fixture is not active yet
        mp.setenv("QWRF_PSEUDONYM_KEY", "test-only-key-0123456789abcdef")
        bundle = load_upstream_inputs(
            staging_dir=tmp / "staging",
            m3_model=str(cfg["m3_model"]),
            insurance_window_days=int(cfg["insurance_30day_window_days"]),
        )
    ear_df, summary = compute_exposure_at_risk(bundle, cfg, output_dir=tmp / "results")
    dist_df, branch_df, recon_df = compute_r4_summaries(ear_df, bundle.r1_district_totals, output_dir=tmp / "results")
    return {"bundle": bundle, "ear": ear_df, "summary": summary, "dist": dist_df, "branch": branch_df,
            "recon": recon_df, "out": tmp / "results"}


def test_pipeline_reproduces_committed_results(pipeline_run):
    out = pipeline_run["out"]
    for name in ("district_risk_summary_v1.csv", "branch_risk_summary_v1.csv", "ear_reconciliation_v1.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(out / name), pd.read_csv(RESULTS_DIR / name), check_exact=False, rtol=1e-9)
    # account_ref depends on the pseudonym key, so compare everything else.
    fresh = pd.read_csv(out / "exposure_at_risk_v1.csv").drop(columns=["account_ref"])
    committed = pd.read_csv(RESULTS_DIR / "exposure_at_risk_v1.csv").drop(columns=["account_ref"])
    pd.testing.assert_frame_equal(fresh, committed, check_exact=False, rtol=1e-9)


def test_pipeline_reconciles_to_r1_and_uses_every_account(pipeline_run, portfolio):
    s = pipeline_run["summary"]
    assert s["reconciliation_diff_inr"] == 0
    assert s["n_accounts"] == len(portfolio) - len(pipeline_run["bundle"].r1_exclusions)
    assert (pipeline_run["recon"]["status"] == "pass").all()


def test_pipeline_outputs_hold_no_raw_identifiers(pipeline_run, portfolio):
    ear = pipeline_run["ear"]
    for df in (ear, pipeline_run["dist"], pipeline_run["branch"]):
        assert not set(df.columns) & PII_COLUMNS
    raw_accounts = set(portfolio["account number"].astype(str).str.strip())
    text = (pipeline_run["out"] / "exposure_at_risk_v1.csv").read_text(encoding="utf-8")
    assert not any(acc in text for acc in raw_accounts)


def test_pipeline_ear_invariants(pipeline_run):
    ear = pipeline_run["ear"]
    bal = ear["balance_outstanding"]
    for tag in ("low", "point", "high"):
        assert (ear[f"gross_ear_{tag}"] <= bal + 0.01).all()
        assert (ear[f"net_ear_{tag}"] <= ear[f"gross_ear_{tag}"] + 0.01).all()
        assert (ear[f"net_ear_{tag}"] > 0).all()
    for col in ("shortfall_low_risk", "shortfall_point", "shortfall_high_risk"):
        assert ear[col].between(0.0, 1.0).all()
    assert (ear["shortfall_low_risk"] <= ear["shortfall_point"] + 1e-9).all()
    assert (ear["shortfall_point"] <= ear["shortfall_high_risk"] + 1e-9).all()
