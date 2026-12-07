# Scenario Engine ? Issue #76 (C1?C4)

## C2 weather scenarios

`weather_scenarios.py` creates six equally weighted experimental scenarios:
baseline, dry Kharif, heavy rain/flood, heat stress, cyclone, and compound dry-plus-heat.

Weather severity targets use pooled 2015?2019 district-year anomaly z-score quantiles:
P10 for low rainfall and P90 for high dry spell, extreme rainfall, temperature and hot days.
Missing values are excluded from quantile calculation; no imputation is performed.

The compound dry-plus-heat case is a constructed stress test. It is not represented as
a historically observed joint event. Severity values are standardized weather anomaly
targets, not crop-yield-loss multipliers and not causal estimates.

Cyclone district severity uses Issue #46 mapped event winds where available. Where no
usable district wind is available, the explicit 90-knot fallback parameter is used.
The district map represents track intersection/proximity; it does not verify landfall.
No district is labelled as having experienced landfall based only on proximity.

## C4 scenario set and reduction

`scenario_set_builder.py` forms the Cartesian product of six weather scenarios and four
insurance scenarios. Combined weights are products of the component weights, yielding
24 scenarios with total weight 1.

Reduction method: exact duplicate-signature coalescing. Only rows with identical
weather and insurance scenario identifiers may be merged; their weights are summed.
The current 24 distinct combinations are retained.

For weighted-sum QUBO objectives, scenarios change coefficients and do not add scenario
qubits. Therefore no arbitrary scenario-count cap is imposed. A cap would need a separate
justification if nonlinear worst-case or tail-risk terms are introduced.

Insurance payout rates and amounts remain unspecified because R2 does not provide
observed claim payouts. Insurance delay values remain experimental design assumptions.
All current R2 records inspected for this build are synthetic.

## Outputs

- `weather_scenarios_c2_v1.csv`
- `cyclone_severity_c2_v1.csv`
- `scenario_set_v1.csv`

## Run

`uv run --with pandas --with pytest python -m pytest scenario_engine/tests -v`

`uv run --with pandas python -m scenario_engine.scenario_set_builder`
