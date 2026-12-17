"""Weather-scenario yield impacts for the crop plan, by historical analogues.

ILLUSTRATIVE. For each C2 weather scenario (scenario_engine/weather_scenarios_c2_v1.csv),
find the k past district-years whose kharif weather anomalies were closest to the
scenario, and average the relative yields each crop actually had in them:

    r[s, c] = mean over analogue district-years of yield / (district-crop mean yield)

No weather-to-yield model is fitted: a ridge regression on these data had negative
leave-one-year-out skill for most crops, so observed outcomes are used directly.

Rules (no imputation):
- weather: one row per district-year (the LOYO validation-year anomaly); a district-year
  with any missing scenario dimension is not an analogue candidate;
- yields: only district-crop pairs with a usable yield in every year (as crop_plan);
- a crop observed in fewer than `min_n` analogues stops the run; nothing is filled.

The analogues are pooled across all districts, because one district has only 5 years.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from crop_plan import inputs
from scenario_engine.weather_scenarios import WEATHER_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
WEATHER_FEATURES = ROOT / "weather_feature_engineering" / "weather_stress_features_v1.csv"
C2_SCENARIOS = ROOT / "scenario_engine" / "weather_scenarios_c2_v1.csv"

# C2 scenario column for each weather-feature key, e.g. rainfall_z -> rainfall_anomaly_z.
DIMENSIONS = {key.replace("_z", "_anomaly_z"): col for key, col in WEATHER_COLUMNS.items()}


def load_scenarios(path: Path = C2_SCENARIOS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(used, excluded) C2 scenarios. Scenarios without anomaly targets (cyclone, in knots)
    cannot be matched to weather analogues and are excluded; the remaining design weights
    are renormalised to sum to 1."""
    sc = pd.read_csv(path)
    missing = set(DIMENSIONS) - set(sc.columns)
    if missing:
        raise ValueError(f"C2 scenarios lack dimensions {sorted(missing)}")
    # The cyclone row carries zeros in the anomaly dimensions but its severity is wind in knots,
    # so matching it on anomalies would silently turn it into a second baseline.
    no_dims = sc[list(DIMENSIONS)].isna().any(axis=1) | (
        sc["severity_unit"].astype(str) != "maximum_absolute_standardized_anomaly_z")
    used = sc[~no_dims].copy()
    used["weight_used"] = used["weight"] / used["weight"].sum()
    excluded = sc[no_dims].assign(exclusion_reason="no anomaly-z target (cyclone severity is wind in knots)")
    return used.reset_index(drop=True), excluded.reset_index(drop=True)


def load_weather(path: Path = WEATHER_FEATURES) -> pd.DataFrame:
    """One row per district-year with the five C2 dimensions (validation-year rows)."""
    w = pd.read_csv(path)
    w = w[w["is_validation_year"].astype(bool)]
    if w.duplicated(["district_code", "year"]).any():
        raise ValueError("Weather features are not unique per district-year.")
    out = w[["district_code", "year", *DIMENSIONS.values()]].rename(columns={v: k for k, v in DIMENSIONS.items()})
    return out.dropna().set_index(["district_code", "year"]).sort_index()


def relative_yield_panel(crops: list[str], inc: pd.DataFrame | None = None) -> pd.DataFrame:
    """District-year x crop relative yields, only for district-crops usable in every year."""
    inc = inputs.load_crop_long() if inc is None else inc
    g = inc[inc["crop"].isin(crops)].copy()
    complete = g.groupby(["district_code", "crop"])["yield_usable"].transform("all")
    g = g[complete]
    g["r"] = g.groupby(["district_code", "crop"])["yield_kg_per_ha"].transform(lambda s: s / s.mean())
    return g.pivot_table(index=["district_code", "year"], columns="crop", values="r").reindex(columns=crops)


def analogue_impacts(crops: list[str], k: int = 10, min_n: int = 5, scenarios: pd.DataFrame | None = None,
                     weather: pd.DataFrame | None = None, panel: pd.DataFrame | None = None) -> dict:
    """Relative yield r[s, c], downside d[s, c] = max(0, 1 - r) and the analogue list."""
    scenarios = load_scenarios()[0] if scenarios is None else scenarios
    weather = load_weather() if weather is None else weather
    panel = relative_yield_panel(crops) if panel is None else panel
    Z = weather[list(DIMENSIONS)].to_numpy(float)
    rows, analogues = [], []
    for _, s in scenarios.iterrows():
        t = s[list(DIMENSIONS)].to_numpy(float)
        dist = np.sqrt(((Z - t) ** 2).sum(axis=1))
        order = np.argsort(dist, kind="stable")[:k]
        idx = weather.index[order]
        for rank, (i, dd) in enumerate(zip(idx, dist[order]), 1):
            analogues.append({"scenario_id": s["scenario_id"], "rank": rank, "district_code": int(i[0]),
                              "year": int(i[1]), "distance_z": float(dd)})
        sub = panel.reindex(idx)
        for c in crops:
            v = sub[c].dropna()
            if len(v) < min_n:
                raise ValueError(f"{s['scenario_id']}: {c} observed in only {len(v)} of {k} analogues "
                                 f"(minimum {min_n}); nothing is filled.")
            r = float(v.mean())
            rows.append({"scenario_id": s["scenario_id"], "crop": c, "relative_yield": r,
                         "downside": max(0.0, 1.0 - r), "n_analogues_with_crop": len(v),
                         "std_error": float(v.std(ddof=1) / np.sqrt(len(v))),
                         "weight_used": float(s["weight_used"]),
                         "mean_analogue_distance_z": float(dist[order].mean())})
    table = pd.DataFrame(rows)
    ids = scenarios["scenario_id"].tolist()
    D = table.pivot(index="scenario_id", columns="crop", values="downside").loc[ids, crops].to_numpy()
    w = scenarios["weight_used"].to_numpy(float)
    return {"table": table, "analogues": pd.DataFrame(analogues), "downside": D, "weights": w,
            "scenario_ids": ids, "k": k, "min_n": min_n}


def downside_matrix(D: np.ndarray, w: np.ndarray) -> np.ndarray:
    """M = sum_s w_s d_s d_s', so x'Mx = sum_s w_s (plan downside in scenario s)^2."""
    return (D.T * w) @ D


def plan_scenario_downside(x: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Plan downside per scenario: share-weighted crop shortfall below normal (gains ignored)."""
    return D @ np.asarray(x, dtype=float)


def season_performance(plans: dict[str, np.ndarray], crops: list[str], imp: dict) -> pd.DataFrame:
    """How each plan does in each weather scenario: one row per plan x scenario.

    This evaluates plans; it does not choose them. The plan is chosen over all scenarios
    together (weighted), because the weather is not known when crops are sown.

    plan_relative_yield = sum_c x_c * r[s, c]   (gains and losses, 1.0 = normal)
    plan_shortfall      = sum_c x_c * d[s, c]   (losses only, as in the objective)
    The current mix must be among `plans` under the key "current_mix".
    """
    t = imp["table"]
    ids = imp["scenario_ids"]
    R = t.pivot(index="scenario_id", columns="crop", values="relative_yield").loc[ids, crops].to_numpy()
    D = imp["downside"]
    a = imp["analogues"]
    years = a.groupby("scenario_id")["year"].nunique()
    se = t.groupby("scenario_id")["std_error"].max()
    dist = t.groupby("scenario_id")["mean_analogue_distance_z"].first()
    w = dict(zip(ids, imp["weights"]))
    cur = plan_scenario_downside(plans["current_mix"], D)
    rows = []
    for name, x in plans.items():
        x = np.asarray(x, dtype=float)
        ry, sf = R @ x, plan_scenario_downside(x, D)
        for i, s in enumerate(ids):
            rows.append({"plan": name, "scenario_id": s, "weight_used": float(w[s]),
                         "plan_relative_yield": float(ry[i]), "plan_shortfall": float(sf[i]),
                         "current_mix_shortfall": float(cur[i]),
                         "shortfall_change_vs_current": float(sf[i] - cur[i]),
                         "mean_analogue_distance_z": float(dist[s]),
                         "distinct_analogue_years": int(years[s]),
                         "max_crop_std_error": float(se[s])})
    return pd.DataFrame(rows)
