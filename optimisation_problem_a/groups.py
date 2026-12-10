"""Q1: Problem A account groups, scenario-weighted benefit and hard limits (Issue #77).

SYNTHETIC. Groups are district x agri sector x coverage-gap status at one reporting date.

    U_gs = E_g x P_gs x (1 - kappa_gs)          uninsured shortfall of group g in scenario s
    a_g  = alpha x sum_s w_s x U_gs              benefit of following group g up

P_gs is the balance-weighted mean of the C5 scenario-adjusted stress probability p_s of the
group's accounts under the weather part of s. kappa_gs = rho x outcome factor of the
insurance part of s for groups whose policies are still active at the reporting date
(expiring within 30 days), and 0 for uninsured, expired and pending groups. Insurance never
removes credit risk: kappa_gs < 1 always.

Missing values are not filled: an account without a C5 probability stops the run.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path(__file__).with_name("optimisation_config_v1.json")
PORTFOLIO = Path("asset_class_forecast") / "v7_dataset" / "results" / "synthetic_training_v7_test.csv"
C5_ACCOUNTS = ROOT / "scenario_engine" / "scenario_stress_by_account_c5_v1.csv"
SCENARIO_SET = ROOT / "scenario_engine" / "scenario_set_v1.csv"
# #72 writes these non-identifying loan attributes beside every prediction; together they are unique.
LINK = ["snapshot_year", "branch ID", "sanction amount", "rate of interest", "loan_age_days"]
GROUP_KEYS = ["district_code", "district_name", "agri_sector", "insurance_status"]


def load_config(path: Path = CONFIG) -> dict:
    """Read and check the optimisation config (every parameter is a labelled synthetic assumption)."""
    cfg = json.loads(Path(path).read_text())
    if cfg.get("provenance") != "synthetic_assumption":
        raise ValueError("optimisation config must be labelled provenance = synthetic_assumption")
    for key in ("alpha", "rho", "hours_per_account", "capacity", "manager_unit", "qubo_weights", "insurance_outcome_factor"):
        if cfg[key].get("provenance") != "synthetic_assumption":
            raise ValueError(f"{key} must be labelled as a synthetic assumption")
    if not 0 < cfg["alpha"]["value"] <= 1:
        raise ValueError("alpha must be in (0, 1]")
    if not 0 <= cfg["rho"]["value"] < 1:
        raise ValueError("rho must be in [0, 1): insurance never removes credit risk")
    cap = cfg["capacity"]
    if not 0 < cap["K_share"] <= cap["K_max_share"] <= 1:
        raise ValueError("capacity shares must satisfy 0 < K_share <= K_max_share <= 1")
    if cfg["hours_per_account"]["value"] <= 0 or cap["branch_cap_hours"] <= 0:
        raise ValueError("hours per account and the branch cap must be positive")
    w = cfg["qubo_weights"]
    if min(w["beta"], w["gamma"], w["lambda"]) < 0:
        raise ValueError("QUBO weights must be non-negative")
    return cfg


def load_scenarios(path: Path = SCENARIO_SET, cfg: dict | None = None) -> pd.DataFrame:
    """C4 scenario set: weather x insurance scenarios with weights summing to 1."""
    s = pd.read_csv(path)[["scenario_id", "weather_scenario_id", "insurance_scenario_id", "weight"]]
    if s["scenario_id"].duplicated().any():
        raise ValueError("scenario_id is not unique in the scenario set")
    if abs(s["weight"].sum() - 1.0) > 1e-9:
        raise ValueError("scenario weights must sum to 1")
    if cfg is not None:
        missing = set(s["insurance_scenario_id"]) - set(cfg["insurance_outcome_factor"])
        if missing:
            raise ValueError(f"no insurance outcome factor for {sorted(missing)}")
    return s.reset_index(drop=True)


def load_accounts(root: Path = ROOT, snapshot_year: int = 2019, r2: pd.DataFrame | None = None,
                  c5: pd.DataFrame | None = None) -> pd.DataFrame:
    """Accounts of one snapshot with insurance status (R2) and C5 scenario probabilities.

    R2 is run on the v7 test portfolio as in C3 (needs QWRF_PSEUDONYM_KEY). Its keyed
    account_ref is matched to the portfolio through the same keyed pseudonym; account
    numbers and every other identifier are dropped before anything is returned.
    """
    from risk_layer.exposure_aggregation import _pseudonymise_account

    port = pd.read_csv(root / PORTFOLIO)
    if r2 is None:
        from scenario_engine.insurance_scenarios import load_r2_classification
        r2 = load_r2_classification(root, None, PORTFOLIO)
    port["account_ref"] = port["account number"].astype(str).map(_pseudonymise_account)
    if port["account_ref"].duplicated().any() or r2["account_ref"].duplicated().any():
        raise ValueError("account_ref is not unique; cannot attach insurance status")
    port = port.merge(r2[["account_ref", "insurance_status"]], on="account_ref", how="left", validate="one_to_one")
    if port["insurance_status"].isna().any():
        raise ValueError("an account has no R2 insurance status (nothing is filled)")

    c5 = pd.read_csv(C5_ACCOUNTS) if c5 is None else c5
    pcols = [c for c in c5.columns if c.startswith("p_s__") and c != "p_s__weighted"]
    if port.duplicated(LINK).any() or c5.duplicated(LINK).any():
        raise ValueError("the #72 link key is not unique")
    acc = port.merge(c5[LINK + ["p_m6"] + pcols], on=LINK, how="left", validate="one_to_one")
    if acc[pcols].isna().any().any():
        raise ValueError("an account has no C5 scenario probability (nothing is filled)")
    acc = acc[acc["snapshot_year"] == snapshot_year]
    if acc.empty:
        raise ValueError(f"no accounts in snapshot {snapshot_year}")
    keep = ["snapshot_year", "district_code", "district_name", "zone", "circle", "branch ID", "agri sector",
            "crop", "balance outstanding", "insurance_status", "p_m6"] + pcols
    acc = acc[keep].rename(columns={"agri sector": "agri_sector", "branch ID": "branch", "balance outstanding": "balance"})
    if (acc["balance"] < 0).any() or acc["balance"].isna().any():
        raise ValueError("balances must be present and non-negative")
    return acc.reset_index(drop=True)


def build_groups(acc: pd.DataFrame, scenarios: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Group table, U_gs table (group x scenario) and branch hours (group x branch)."""
    gap = acc[acc["insurance_status"].isin(cfg["gap_statuses"])].copy()
    if gap.empty:
        raise ValueError("no account has a coverage gap in this scope")
    h = cfg["hours_per_account"]["value"]
    rho, alpha = cfg["rho"]["value"], cfg["alpha"]["value"]
    active = set(cfg["active_policy_statuses"])

    rows, u_rows = [], []
    for gid, (key, g) in enumerate(gap.groupby(GROUP_KEYS, sort=True)):
        circles = g["circle"].unique()
        if len(circles) != 1:
            raise ValueError(f"group {key} spans circles {list(circles)}")
        E = float(g["balance"].sum())
        weights = g["balance"] / E if E > 0 else pd.Series(1 / len(g), index=g.index)
        row = dict(zip(GROUP_KEYS, key))
        row.update({"group_id": f"G{gid:02d}", "circle": circles[0], "zone": g["zone"].iloc[0], "n_accounts": len(g),
                    "exposure": E, "effort_hours": len(g) * h, "n_branches": g["branch"].nunique(),
                    "branches": ";".join(sorted(g["branch"].unique())), "policy_active": key[3] in active})
        benefit = 0.0
        for _, s in scenarios.iterrows():
            P = float(np.minimum(1.0, (weights * g[f"p_s__{s['weather_scenario_id']}"]).sum()))
            kappa = rho * cfg["insurance_outcome_factor"][s["insurance_scenario_id"]] if row["policy_active"] else 0.0
            U = E * P * (1.0 - kappa)
            benefit += s["weight"] * U
            u_rows.append({"group_id": row["group_id"], "scenario_id": s["scenario_id"], "weight": s["weight"],
                           "P_gs": P, "kappa_gs": kappa, "U_gs": U})
        row["p_g_baseline"] = float((weights * g["p_m6"]).sum())
        row["weighted_shortfall"] = benefit
        row["benefit_a_g"] = alpha * benefit
        rows.append(row)
    groups = pd.DataFrame(rows)
    order = ["group_id", *GROUP_KEYS, "circle", "zone", "n_accounts", "n_branches", "exposure", "effort_hours",
             "policy_active", "p_g_baseline", "weighted_shortfall", "benefit_a_g", "branches"]
    groups = groups[order]
    branch_hours = (gap.assign(hours=h).merge(groups[["group_id", *GROUP_KEYS]], on=GROUP_KEYS)
                    .groupby(["group_id", "branch"], as_index=False)["hours"].sum())
    return groups, pd.DataFrame(u_rows), branch_hours


def load_results(results_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Committed group, branch-hours and shortfall tables (aggregates only; no key needed)."""
    return (pd.read_csv(results_dir / "problem_a_groups_v1.csv"), pd.read_csv(results_dir / "problem_a_branch_hours_v1.csv"),
            pd.read_csv(results_dir / "problem_a_shortfall_by_scenario_v1.csv"))


def select_instance(groups: pd.DataFrame, n: int) -> pd.DataFrame:
    """The n highest-exposure groups (ties broken by group_id), the instance-ladder rule of #78."""
    if not 1 <= n <= len(groups):
        raise ValueError(f"instance size must be between 1 and {len(groups)}")
    return groups.sort_values(["exposure", "group_id"], ascending=[False, True]).head(n).reset_index(drop=True)
