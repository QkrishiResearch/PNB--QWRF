"""Land for a single crop: how many of the 4 blocks one crop should get on its own.

ILLUSTRATIVE, same scope as the rest of crop_plan_weather: yield risk only, not advice.

With two or more crops the plan comes from the QUBO (crops balance each other). With one crop
there is nothing to balance it against, so the blocks come from a fixed rule on two observed
numbers, never from filled data:

    worst_year  = lowest relative yield of the crop in the district (1.0 = its normal)
    bad_loss    = mean over the bad-weather scenarios (all used scenarios except the baseline)
                  of max(0, 1 - r[s, crop]), r from the historical analogues (scenarios.py)

    4 blocks  if worst_year >= 0.80 and bad_loss <= 0.10
    2 blocks  if worst_year >= 0.60 and bad_loss <= 0.15
    1 block   if worst_year >= 0.40
    0 blocks  otherwise, or when the crop has fewer than min_n analogues in any scenario

Blocks not given are left unallotted (for other crops); they are not assigned to anything.
The thresholds are a stated design choice, not fitted, and still to be agreed with PNB.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from crop_plan import inputs
from crop_plan_weather import scenarios

BASELINE = "C2_BASELINE"
# (blocks, minimum worst-year relative yield, maximum mean bad-season loss)
RULE = ((4, 0.80, 0.10), (2, 0.60, 0.15), (1, 0.40, np.inf))


def blocks_for(worst_year: float, bad_loss: float | None, n_blocks: int = 4) -> int:
    """Blocks of n_blocks for one crop alone; 0 when bad_loss is unknown (too few analogues)."""
    if bad_loss is None or not np.isfinite(worst_year):
        return 0
    for b, w_min, l_max in RULE:
        if worst_year >= w_min and bad_loss <= l_max:
            return round(b * n_blocks / 4)
    return 0


def _reason(blocks: int, worst: float, bad_loss: float | None, enough: bool, n_blocks: int) -> str:
    if not enough:
        return "too few similar past seasons to judge; no land given"
    if blocks == n_blocks:
        return f"steady: worst year {worst:.0%} of normal and holds up in bad weather"
    if blocks == 0:
        return f"too risky: worst year only {worst:.0%} of normal"
    if worst >= RULE[0][1]:
        return f"loses {bad_loss:.0%} of the harvest in bad weather; part of the land only"
    return f"yields drop a lot in bad years (worst year {worst:.0%} of normal); part of the land only"


def single_crop_table(inc: pd.DataFrame, used: pd.DataFrame, weather: pd.DataFrame,
                      k: int = 10, min_n: int = 5, n_blocks: int = 4, label: str = "") -> pd.DataFrame:
    """One row per district x eligible crop: the blocks it gets if it is the only crop picked."""
    elig = inputs.eligibility_table(inc)
    elig = elig[elig["eligible"]]
    ids = used["scenario_id"].tolist()
    bad = [s for s in ids if s != BASELINE]
    loss = {}
    for crop in sorted(elig["crop"].unique()):
        panel = scenarios.relative_yield_panel([crop], inc)
        try:
            imp = scenarios.analogue_impacts([crop], k, min_n, used, weather, panel)
        except ValueError:      # too few analogues observe the crop: nothing is filled
            loss[crop] = None
            continue
        t = imp["table"].set_index("scenario_id")
        loss[crop] = {s: float(t.loc[s, "downside"]) for s in bad}
    rows = []
    for _, e in elig.sort_values(["district_code", "area_share"], ascending=[True, False]).iterrows():
        per = loss[e["crop"]]
        enough = per is not None
        bad_loss = float(np.mean(list(per.values()))) if enough else None
        worst = float(e["relative_yield_min"])
        b = blocks_for(worst, bad_loss, n_blocks)
        rows.append({
            "district_code": int(e["district_code"]), "district_name": e["district_name"], "crop": e["crop"],
            "area_share_today": float(e["area_share"]), "worst_year_relative_yield": worst,
            **{f"loss__{s}": (per[s] if enough else np.nan) for s in bad},
            "mean_bad_season_loss": bad_loss if enough else np.nan,
            "enough_analogues": enough, "blocks_given": b, "n_blocks": n_blocks,
            "share_given": b / n_blocks, "share_unallotted": 1 - b / n_blocks,
            "reason": _reason(b, worst, bad_loss, enough, n_blocks), "label": label,
        })
    return pd.DataFrame(rows)
