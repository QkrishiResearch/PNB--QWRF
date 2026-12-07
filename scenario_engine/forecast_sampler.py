
"""C1: Reproducible exploratory sampling of Issue #51 production forecasts.

Uniform draws are exploratory assumptions over supplied endpoint ranges.
For area_and_yield, area and yield are sampled independently. This is
not a calibrated joint predictive distribution.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


YIELD_COLUMNS = ("yield_lower_80", "yield_upper_80")
AREA_COLUMNS = ("area_pi_low_80", "area_pi_high_80")
FIXED_AREA_SCOPE = {"area_point_yield_only", "yield_only"}
AREA_YIELD_SCOPE = "area_and_yield"
SUPPORTED_SCOPES = FIXED_AREA_SCOPE | {AREA_YIELD_SCOPE}


def _finite_values(frame: pd.DataFrame, column: str) -> np.ndarray:
    """Return a numeric finite column or raise a descriptive error."""
    try:
        values = pd.to_numeric(
            frame[column], errors="raise"
        ).to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{column} must contain numeric values"
        ) from exc

    if not np.isfinite(values).all():
        raise ValueError(
            f"{column} contains missing or non-finite values"
        )

    return values


def sample_forecasts(
    forecasts: pd.DataFrame,
    n_draws: int = 100,
    seed: int = 76,
) -> pd.DataFrame:
    """Generate seeded forecast draws and production for every input row.

    Production units:
        1000 ha * kg/ha / 1000 = 1000 tons

    The input DataFrame is never modified.
    """
    if (
        isinstance(n_draws, bool)
        or not isinstance(n_draws, int)
        or n_draws <= 0
    ):
        raise ValueError("n_draws must be a positive integer")

    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or seed < 0
    ):
        raise ValueError("seed must be a non-negative integer")

    required = {
        "district_code",
        "crop",
        "year",
        "model",
        "uncertainty_scope",
        "predicted_area_1000_ha",
        "yield_lower_80",
        "yield_upper_80",
    }

    missing = sorted(required - set(forecasts.columns))
    if missing:
        raise ValueError(
            f"Missing required forecast columns: {missing}"
        )

    if forecasts.empty:
        raise ValueError(
            "forecasts must contain at least one row"
        )

    scopes = forecasts["uncertainty_scope"].astype(str)

    unsupported = sorted(set(scopes) - SUPPORTED_SCOPES)
    if unsupported:
        raise ValueError(
            f"Unsupported uncertainty_scope values: {unsupported}"
        )

    # Validate yield intervals for every forecast row.
    yield_low = _finite_values(
        forecasts, "yield_lower_80"
    )
    yield_high = _finite_values(
        forecasts, "yield_upper_80"
    )

    if np.any(yield_low > yield_high):
        raise ValueError(
            "yield_lower_80 must not exceed yield_upper_80"
        )

    # Predicted area is used for all rows.
    fixed_area = _finite_values(
        forecasts, "predicted_area_1000_ha"
    )

    area_mask = (
        scopes.to_numpy() == AREA_YIELD_SCOPE
    )

    # Full-length arrays preserve original row positions.
    # Missing area intervals are allowed for fixed-area scopes.
    area_low = np.full(len(forecasts), np.nan)
    area_high = np.full(len(forecasts), np.nan)

    if area_mask.any():
        for column in AREA_COLUMNS:
            if column not in forecasts.columns:
                raise ValueError(
                    f"{column} is required for area_and_yield records"
                )

        try:
            valid_area_low = pd.to_numeric(
                forecasts.loc[area_mask, AREA_COLUMNS[0]],
                errors="raise",
            ).to_numpy(dtype=float)

            valid_area_high = pd.to_numeric(
                forecasts.loc[area_mask, AREA_COLUMNS[1]],
                errors="raise",
            ).to_numpy(dtype=float)

        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Area interval bounds must be numeric "
                "for area_and_yield records"
            ) from exc

        if (
            not np.isfinite(valid_area_low).all()
            or not np.isfinite(valid_area_high).all()
        ):
            raise ValueError(
                "Area interval bounds contain missing or "
                "non-finite values for area_and_yield records"
            )

        if np.any(valid_area_low > valid_area_high):
            raise ValueError(
                "area_pi_low_80 must not exceed area_pi_high_80 "
                "for area_and_yield records"
            )

        area_low[area_mask] = valid_area_low
        area_high[area_mask] = valid_area_high

    # Generate reproducible draws.
    rng = np.random.default_rng(seed)

    source_positions = np.repeat(
        np.arange(len(forecasts)), n_draws
    )

    source = forecasts.iloc[
        source_positions
    ].reset_index(drop=True)

    repeated_scopes = scopes.to_numpy()[
        source_positions
    ]

    repeated_yield_low = yield_low[
        source_positions
    ]
    repeated_yield_high = yield_high[
        source_positions
    ]

    sampled_yield = rng.uniform(
        repeated_yield_low,
        repeated_yield_high,
    )

    # Fixed-area scopes retain their point area estimate.
    repeated_fixed_area = fixed_area[
        source_positions
    ]
    sampled_area = repeated_fixed_area.copy()

    repeated_area_mask = (
        repeated_scopes == AREA_YIELD_SCOPE
    )

    # Only area_and_yield records sample area intervals.
    if repeated_area_mask.any():
        sampled_area[repeated_area_mask] = rng.uniform(
            area_low[
                source_positions[repeated_area_mask]
            ],
            area_high[
                source_positions[repeated_area_mask]
            ],
        )

    sampled_production = (
        sampled_area * sampled_yield / 1000.0
    )

    # Preserve the source conditional-area indicator when available.
    if "conditional_area_forecast" in source.columns:
        conditional_area = (
            source["conditional_area_forecast"].to_numpy()
        )
    else:
        conditional_area = np.full(
            len(source), False, dtype=bool
        )

    output = pd.DataFrame(
        {
            "forecast_row_id": source_positions,
            "draw_id": np.tile(
                np.arange(n_draws), len(forecasts)
            ),
            "district_code": source["district_code"],
            "crop": source["crop"],
            "year": source["year"],
            "model": source["model"],
            "uncertainty_scope": repeated_scopes,
            "conditional_area_forecast": conditional_area,
            "area_sampling_method": np.where(
                repeated_area_mask,
                "uniform_interval",
                "fixed_point_estimate",
            ),
            "yield_sampling_method": "uniform_interval",
            "sampled_area_1000_ha": sampled_area,
            "sampled_yield_kg_per_ha": sampled_yield,
            "sampled_production_1000_tons": sampled_production,
            "negative_area_flag": sampled_area < 0,
            "negative_yield_flag": sampled_yield < 0,
            "negative_production_flag": sampled_production < 0,
            "sampling_seed": seed,
            "sampling_assumption": np.where(
                repeated_area_mask,
                "independent_uniform_area_and_yield",
                "uniform_yield_fixed_area",
            ),
        }
    )

    return output
