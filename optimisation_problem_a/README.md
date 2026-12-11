# Problem A: intervention prioritisation, QUBO and Ising (Issue #77, Q1 to Q3)

**SYNTHETIC.** The portfolio, the insurance records and every parameter are synthetic. Plans are descriptive decision support for a human reviewer. Nothing here is an RBI or PNB classification, and no banking action is automatic.

## The problem in plain words

After a weather threat, branch staff cannot follow up every borrower with a coverage gap. Problem A picks which **account groups** to follow up, so that the uninsured shortfall that follow-up can close is as large as possible:

- within branch capacity,
- without piling work on one branch,
- spread fairly across the circles.

This is the project's only optimisation problem in the roadmap.

## Q1: groups, benefit and limits (`groups.py`)

| Element | Definition |
|---|---|
| Accounts | v7 test portfolio, one snapshot (`snapshot_year`, default 2019; 498 accounts). The 2018 and 2019 snapshots are different accounts and are never pooled |
| Group `g` | district × agri sector × coverage-gap status. Gap statuses (R2): uninsured, expired, pending, expiring within 30 days. Insured-active accounts have no gap and are not candidates |
| Group data | accounts `n_g`, exposure `E_g` (sum of balance outstanding), branch set, circle, effort `c_g = n_g × hours_per_account` |
| Scenarios `s` | the 18 C4 scenarios (6 weather × 3 insurance outcomes), weights sum to 1 |
| Stress probability `P_gs` | balance-weighted mean, over the group's accounts, of the C5 scenario-adjusted `p_s` for the weather part of `s`. `E_g × P_gs` is then exactly the sum of balance × `p_s` over the accounts |
| Insurance `kappa_gs` | `rho × outcome factor` of the insurance part of `s` (paid 1.0, paid late 0.9, excluded 0) for groups whose policies are still active at the reporting date (expiring within 30 days). 0 for uninsured, expired and pending. Always below 1: insurance never removes credit risk |
| Shortfall | `U_gs = E_g × P_gs × (1 − kappa_gs)` |
| Benefit | `a_g = alpha × Σ_s w_s × U_gs` |
| Hard limits | total effort ≤ `K_max`; each branch's follow-up hours ≤ `branch_cap_hours` (a group's hours are split over its branches by account count) |

**Joins.**
- R2 is run on the v7 test portfolio, as C3 does. Its keyed `account_ref` is matched to portfolio rows through the same keyed pseudonym.
- C5 probabilities are joined on #72's unique link key (snapshot year, branch, sanction amount, rate of interest, loan age), checked one-to-one.
- Account numbers and all identifiers are dropped before anything is returned. Only group aggregates are written, so the outputs do not depend on `QWRF_PSEUDONYM_KEY`.

**Missing values** are not filled. An account with no R2 status or no C5 probability stops the run.

## Q2: QUBO, evaluation objective and penalty sweep (`qubo.py`)

Minimise, over `x_g ∈ {0, 1}` (dimensionless: `b_g = a_g / max a`, `k_g = c_g / K`, `t_m = T_m / K`):

```
E(x) = − Σ_g b_g x_g
       + beta   Σ_{g<h} o_gh x_g x_h               branch workload overlap (o_gh = 1 if g and h share a branch)
       + gamma  Σ_m ( Σ_{g in m} k_g x_g − t_m )²   balance across circles
       + lambda ( Σ_g k_g x_g − 1 )²                total capacity target K
```

The plan is judged by a separate **evaluation objective**, in rupees, with the hard limits enforced:

```
f(x) = Σ_g a_g x_g − beta × max(a) × Σ_{g<h} o_gh x_g x_h      if effort ≤ K_max and every branch ≤ its cap
```

Infeasible plans are discarded, never repaired.

**Capacity targets:**
- `K` = 35% and `K_max` = 40% of the instance's total follow-up effort.
- `T_m` = `K` × each circle's share of that effort.

## Q3: Ising (`ising.py`)

The QUBO is converted to an Ising Hamiltonian with `x_i = (1 − z_i)/2`, so bit 1 maps to `z = −1`, the Qiskit convention:

- `J_ij = q_ij / 4`
- `h_i = −l_i/2 − Σ_j q_ij/4`
- `offset = const + Σ l_i/2 + Σ q_ij/4`

## Decisions recorded (the four "settle before building" items)

1. **Stress probability.** From the models: M6's `p` adjusted per weather scenario by C5 (#93). It is not taken from PNB-supplied asset classes, which carry no probability.
   - The roadmap's `P_gs = min(1, p_g × m_s)` is replaced by C5's per-account `p_s`, because C2 defines no multiplier (`is_stress_probability_multiplier = False`). Using its severity as `m_s` would zero out the baseline.
   - The baseline and cyclone scenarios equal M6's `p`.
2. **Hardware.** The acceptance scope is the simulator (#78). Hardware is optional and not used here.
3. **Inequality constraints.** The QUBO has soft quadratic penalties and no slack variables. Total effort ≤ `K_max` and the per-branch cap are enforced exactly only by the hard check after sampling. A coverage rule such as "at least m per district" (#79) would also be approximate in the QUBO and exact in the check.
4. **Two objectives.** The QUBO energy `E` (penalised) is kept separate from the evaluation objective `f` (exact, hard limits). The QUBO minimum is not necessarily the best feasible plan, and the results below show exactly that.

**Further design choices:**
- **Workload balance is per circle, not per zonal manager.** The synthetic portfolio has one zone (Hyderabad), so a per-zone term would repeat the capacity term.
- **`rho = 0.72` = (1 − deductible 0.10) × (1 − basis risk 0.20)** from `risk_ear/ear_config_v1.json`. Exclusion and delay come from the C3 outcome scenarios instead of the R3 frictions, so they are not counted twice.

## Results (2019 snapshot)

- **498 accounts**, of which **265 have a coverage gap**, forming **47 groups**. Exposure is ₹16.01 cr, effort 530 h, and total benefit `Σ a_g` is ₹1.42 cr.
- **Uninsured groups dominate:** 13 groups, 139 accounts, ₹9.60 cr exposure, ₹1.04 cr of the benefit.

**Instance: the 16 highest-exposure groups** (the #78 ladder rule)

| Item | Value |
|---|---|
| `K` / `K_max` / branch cap | 111.3 h / 127.2 h / 16 h |
| `T_m` per circle | Vijayawada 48.3 h, Tirupati 34.3 h, Visakhapatnam 28.7 h |
| Feasible plans | 15,398 of 65,536 |
| Exact best feasible plan | G13 East Godavari uninsured, G32 Prakasam uninsured, G46 West Godavari uninsured, G26 SPR Nellore expired, G07 Chittoor uninsured: `f` = ₹79.2 L, 126 h |
| QUBO minimum (lambda 4) | feasible, 114 h, `f` = ₹76.6 L: **3.3% below the best feasible plan** |

**Penalty sweep** (`problem_a_penalty_sweep_v1.csv`)

| lambda | QUBO minimum feasible | gap to best feasible | feasible share of the 100 lowest-energy plans |
|---|---|---|---|
| 0 | no (220 h) | – | 0% |
| 0.25 | no (176 h) | – | 0% |
| 0.5 | no (150 h) | – | 1% |
| 1 | no (132 h) | – | 21% |
| 2 | no (132 h) | – | 53% |
| **4** | **yes (114 h)** | **3.3%** | **86%** |
| 8 | yes | 3.3% | 100% |
| 16 | yes | 3.3% | 100% |

**How to read the sweep:**
- Below lambda 4 the soft penalty is too weak, and the QUBO minimum overshoots `K_max`.
- From lambda 4 the minimum is feasible but not the best feasible plan: the circle-balance term (`gamma`) trades a little benefit for an even spread.
- lambda = 4 is the smallest swept value at which the QUBO minimum is feasible on this instance, which is why it is the configured value.
- For #78 this means sampling must keep several low-energy candidates and re-score them with `f`, not trust the single lowest-energy bitstring.

**Validation:** all 12 checks in `problem_a_validation_checks_v1.csv` pass, including:
- group exposure and accounts reconcile to the gap accounts;
- `kappa` < 1 everywhere, and 0 without an active policy;
- QUBO terms equal the term-by-term definition;
- Ising and QUBO energies agree on 2,000 random bitstrings (max difference about 1e-15).

## Outputs (`results/`)

| File | Content |
|---|---|
| `problem_a_groups_v1.csv` | 47 groups: keys, circle, accounts, branches, exposure, effort, `p_g`, weighted shortfall, `a_g` |
| `problem_a_branch_hours_v1.csv` | follow-up hours per group × branch (for the per-branch cap; lets an instance be rebuilt without the pseudonym key) |
| `problem_a_shortfall_by_scenario_v1.csv` | `P_gs`, `kappa_gs`, `U_gs` per group × 18 scenarios |
| `problem_a_qubo_instance_v1.json` | the 16-group instance: data, limits, QUBO linear/quadratic terms, Ising `h`/`J`/offset, exact best plan, config SHA-256 and instance hash |
| `problem_a_penalty_sweep_v1.csv` | the lambda sweep above |
| `problem_a_validation_checks_v1.csv` | 12 checks |

## Run and test (from the repository root)

```bash
export QWRF_PSEUDONYM_KEY='<secret of at least 16 bytes; never commit it>'
python -m optimisation_problem_a.run_problem_a
python -m pytest optimisation_problem_a -q
```

The 10 tests cover:
- a hand-solved three-group instance, with brute force matching the hand optimum and hand-computed energies;
- QUBO terms against the definition on random instances;
- Ising equality and spin convention;
- the benefit formula on a hand-built account frame;
- config validation;
- the instance-ladder rule;
- refusal of a missing C5 probability;
- a full re-run compared with the committed results, with no account references in any output.

## Limits

- Synthetic portfolio, synthetic labels, synthetic parameters (`alpha`, `rho`, outcome factors, hours per account, capacity shares, branch cap, `beta`, `gamma`, `lambda`). None is estimated from PNB data.
- C2/C3 scenario weights are equal design weights, not probabilities. The weighted benefit is stress-weighted, not an expected value.
- C5's weather effects are small (about 1 point on average), so the benefit ranking is driven mostly by exposure and baseline `p`.
- The insured amount is not in the data, so coverage is a status, not a ratio.
- The linear part plus the capacity target is a knapsack-type problem that classical solvers solve trivially. The QAOA work (#78) is a benchmarked demonstration, not a speed-up, and claims no quantum advantage.
