# Problem B: crop-plan decision support, quantum (QAOA) demonstration (Issue #98)

> **ILLUSTRATIVE.** Yield risk only. **No prices, costs or income are modelled**, so a lower-risk plan can mean lower income. For review by the **branch manager and the agri loan officer**: not advice to farmers, never a banking action, and **no claim of quantum advantage**.
>
> **Scope:** the roadmap (`QWRF_ROADMAP_AND_HYBRID_ARCHITECTURE.md`, Sections 4 and 11) lists crop allocation as out of scope. The project owner has approved Problem B as a **quantum demonstration**; PNB confirmation is pending. The design is in `final docs/PROBLEM_B_CROP_PLAN_DESIGN_NOTE.md`. The full classical optimiser comes later (Issue #98, "Later").

## What it does

For one district, it asks: how could cropped area be shared across the main crops so that the plan's weather-driven **yield risk** is low, while staying close to what is grown today?

| Setting | Value (chosen before any results) |
|---|---|
| District | **Anantapuramu**: drought-prone Rayalaseema, the district most concentrated in one rainfed crop (groundnut about 65% of cropped area) |
| Crops | Top 5 eligible by area: groundnut, chickpea, pigeonpea, cotton, rice (92% of the district's area) |
| Area blocks | 4 blocks of 25%, each block choosing one crop. 5 × 4 = **20 qubits** |
| Years | 2015–2019 (`crop_long_v1.csv`). The plan is for the season after the data, so there is no look-ahead |

### Inputs (`inputs.py`)
- **Relative yield** `r_ct = yield_ct / mean yield of crop c`, which makes crops comparable. Aggregate and group rows are excluded. **A crop with any missing or unusable year is ineligible**; nothing is filled (`crop_plan_inputs_v1.csv` gives the reason).
- **Risk:** the covariance of relative yields, estimated with **Ledoit-Wolf shrinkage**.
  - With 5 years the raw sample covariance has rank 4, so it cannot be inverted (condition number about 10¹⁶).
  - After shrinkage (intensity 0.18) the condition number is 21.
- **Current mix `h`:** each crop's total 2015–2019 area divided by the 5 crops' total (area-weighted, so larger years count more).
- **Season** comes from `crop_calendar/` and is shown for information only. Areas in the data are annual.

### QUBO (`qubo.py`)

```
y[j, c] = 1 if area block j grows crop c          x_c = (1/4) * sum_j y[j, c]
E(y) = x' Σ x                    plan risk (variance of relative yield)
     + μ * Σ_c (x_c − h_c)²      closeness to the current mix (μ = 1; quadratic stand-in for the note's limit D)
     + P * Σ_j (Σ_c y[j, c] − 1)² one-hot: every block grows exactly one crop
```

`P` (6.77) is set from the objective's full range. That makes **every invalid assignment cost more than every valid plan**, which brute force over all 2²⁰ assignments confirms.

### QAOA (`qaoa.py`, Qiskit)
- **The QUBO is mapped to an Ising Hamiltonian** (`SparsePauliOp`). The mapping is checked against the QUBO energies.
- **Circuits** are built with Qiskit's `qaoa_ansatz` and compiled to `rx, ry, rz, h, cx, rzz, rxx, ryy`, which are all native to Quantum Art.
- **Two variants:**
  - **`x` (standard QAOA, baseline):** starts in `|+⟩^20` with the X mixer. The one-hot rule is enforced only by the penalty.
  - **`xy` (constraint-preserving, the "quantum alternating operator ansatz"):** starts in a W state per block, an equal superposition of the 625 valid plans, and uses an XY mixer that swaps crops *within* a block. **Every sample is a valid plan.**
- **Angle tuning is local and exact:** Qiskit Aer, statevector. Depth 1 starts from an 8 × 8 grid, and deeper circuits are warm-started and refined with COBYLA.
- **Sampling** of the final, fully bound circuit happens on Aer (1,000 shots), and on **Quantum Art** only when requested (below).
- **Exact reference:** brute force over all 2²⁰ assignments, plus a direct enumeration of the 70 distinct valid plans (the 625 valid assignments give 70 different share vectors). Both agree.

## Results (Qiskit Aer, 20 qubits)

| Variant | p | Valid plans sampled | P(optimal plan) | Random valid plan | Most likely plan = optimum | Approx. ratio (valid plans) | Two-qubit gates |
|---|---|---|---|---|---|---|---|
| x | 1 | 2.1% | 0.01% | — | no | 0.675 | 190 |
| x | 3 | 14.9% | 0.10% | — | no | 0.677 | 570 |
| **xy** | **1** | **100%** | **20.9%** | 0.64% | **yes** | **0.925** | 374 |
| xy | 2 | 100% | 20.7% | 0.64% | no (100% groundnut, 42%) | 0.941 | 644 |
| xy | 3 | 100% | 17.9% | 0.64% | no (100% groundnut, 40%) | 0.940 | 914 |

- **Standard QAOA struggles here.** The large one-hot penalty pushes most probability onto invalid assignments, a known weakness of penalty-based QAOA.
- **The constraint-preserving XY variant at p = 1 finds the optimum** as its most likely plan. That is 33× better than picking a valid plan at random, and in 1,000 Aer shots the optimum appears 21.6% of the time.
- **Deeper XY circuits** raise the average quality, but they shift the single most likely plan to "100% groundnut". The p = 1 circuit is also the shallowest, which suits hardware.
- **This proves no advantage.** The instance is small enough to solve exactly in milliseconds. It demonstrates the method and the hardware path.

**The plans** (`crop_plan_candidates_v1.csv`; shares of the 5-crop area):

| Plan | Groundnut | Chickpea | Pigeonpea | Cotton | Rice | Risk (variance) | Within caps |
|---|---|---|---|---|---|---|---|
| Current mix | 0.71 | 0.10 | 0.08 | 0.07 | 0.04 | 0.160 | yes |
| **Exact optimum = XY p=1** | **0.75** | 0 | 0 | 0 | **0.25** | **0.125** | **no** (rice cap 0.10) |

**Read the plan with care:**
- It lowers yield risk by moving area from the pulses and cotton to rice. Rice is the most stable crop here, likely because it is irrigated.
- **It breaks the post-hoc per-crop cap,** rice at most its historical maximum share plus 5 points (0.10). The demonstration QUBO does not include caps; the later classical optimiser will apply them as hard constraints.
- **Water is not modelled,** and expanding rice in a drought district needs irrigation the data cannot show.
- **Income is not modelled.**

That is why the output is for reviewers only.

**Sensitivity to μ** (`crop_plan_sensitivity_v1.csv`, exact solution):
- With low closeness weight (μ ≤ 0.3), the plan moves far, towards rice and cotton.
- With high weight (μ ≥ 3), it stays near today's mix (groundnut and chickpea).

The plan depends on this reviewer setting, and the table shows how.

## Results on Quantum Art Montage-E (XY, p = 1, 776 shots)

Montage-E caps noisy runs of this circuit (374 two-qubit gates) at 776 shots.

| | Aer (exact) | Montage-E **ideal** (job dc42c328278f) | Montage-E **hardware, noisy** (job 0e7a9e8b7e84) |
|---|---|---|---|
| Valid plans (one crop per block) | 100% | 100% | **62.6%** |
| Shots giving the optimum (75% groundnut, 25% rice) | 20.9% | 19.6% | **9.0%** |
| Optimum among the valid shots | 20.9% | 19.6% | **14.4%** (random valid plan: 0.64%, so 22×) |
| 100% groundnut among the valid shots | 20.3% | 21.3% | 19.5% |
| Best shot is the optimum | yes | yes | **yes** |

- **The signal survives the hardware noise.** Among the valid shots, the same plans lead in nearly the same order as the noiseless runs. The optimum stays 22× more frequent than chance. Over all 2²⁰ bitstrings, chance would give the optimum 4 times in a million.
- **Noise breaks the one-crop-per-block rule in 37% of shots.** In 245 of those 290 invalid shots, only **one** block is broken, consistent with single-qubit errors. A block's validity is easy to check, so invalid shots can simply be discarded (post-selection).
- **The optimum and "100% groundnut" are near-tied in every run.** Which one comes out most often in 776 shots is decided by chance, about 38% of the time in favour of the runner-up even without noise.
- **This shows the method and the hardware path work. It is not a speed-up:** the instance is solved exactly on a laptop in milliseconds.

## Run

```bash
pip install -r crop_plan/requirements.txt        # Python 3.12; Qiskit 2.6.3, Aer 0.18.4, qart-qiskit-provider 2.0.3
python -m crop_plan.run_demo                      # Aer only, about 8 minutes (angle optimisation for 2 variants x 3 depths)
python -m pytest crop_plan/tests -q               # about 2 seconds (6-qubit instance and a fake hardware backend)
```

### On Quantum Art hardware (`qart-qiskit-provider`)

```bash
export QART_API_KEY='<token from https://qaas.quantum-art.tech>'   # never commit it; read only from the environment
python -m crop_plan.run_demo --quantum-art Montage-E --qa-only     # tune only the circuit sent (about 1 minute), then submit XY p = 1
#   --qa-layers 1|2|3   --qa-mixer xy|x   --qa-shots N (default 776)   --qa-ideal (Quantum Art's noiseless simulation)
#   without --qa-only the full simulation (about 8 minutes) runs first and rewrites crop_plan/results/
python -m crop_plan.run_demo --quantum-art Montage-E --qa-fetch <JOB_ID>   # collect a submitted job; no resubmission
```

- **What is sent.** The angles are tuned locally on Aer. Only the final circuit, with every angle bound to a number, is sent to Quantum Art, as OpenQASM 2 through `backend.run`, together with a run label.
- **What is not sent.** No PNB or borrower data leaves the machine: the circuit encodes public district crop-yield statistics.
- **What is saved.**
  - When the job is accepted: `quantum_art/jobs/<job_id>.json` with its backend, mixer, depth, shots and ideal flag. `--qa-fetch` reads the settings from this record, and refuses flags that contradict it.
  - When the counts arrive: the raw counts as `crop_plan_quantum_art_<backend>_<mixer>_p<p>[_ideal]_<job_id>_counts_v1.json`, saved before scoring, then the scores as `..._<job_id>_v1.csv` (shots requested and used, share of valid and optimal samples, best-shot gap, most frequent plan, where the settings came from).
  - The job id in the names means a new run never overwrites an earlier job. The two runs reported above (`dc42c328278f`, `0e7a9e8b7e84`) were saved before this naming, as `crop_plan_quantum_art_Montage-E_xy_p1[_ideal][_counts]_v1.*`.
- **Shot cap.** For noisy runs Montage-E caps the shot count by circuit size: the XY, p = 1 circuit (374 two-qubit gates) allows at most 776. When the server states a cap, the run resubmits once at that cap and records both numbers.
- **Guards:**
  - the shot count is checked against the backend's stated maximum (`configuration["max_shots"]` in qart-qiskit-provider; the provider and server check again);
  - count keys must be 20-bit strings (or hex) inside the circuit's state space;
  - the qubit count is checked against the device;
  - no circuit with unbound parameters is sent.
- **Hardware noise is expected to lower these numbers.** XY p = 1 uses 374 two-qubit gates. Comparing `--qa-ideal` with the normal run separates noise from the method.

## Outputs (`crop_plan/results/`, all labelled ILLUSTRATIVE)

| File | Content |
|---|---|
| `crop_plan_inputs_v1.csv` | All districts and crops: usable years, area share, relative-yield SD and minimum, staple flag, eligibility and reason |
| `crop_plan_demo_instance_v1.json` | District, crops, seasons, current mix, caps, covariance (shrinkage, condition numbers), μ, P, energy range, configuration |
| `crop_plan_qaoa_results_v1.csv` | Per variant and depth: approximation ratios, P(optimal), P(valid), most likely plan, Aer shot results, circuit size, angles |
| `crop_plan_candidates_v1.csv` | Current mix, exact optimum and each QAOA plan: shares, risk, distance, post-hoc cap and staple checks |
| `crop_plan_sensitivity_v1.csv` | Exact plan for μ from 0 to 10; crops entering and leaving |
| `crop_plan_validation_checks_v1.csv` | 14 checks, all passing (the run stops if any fails) |

## Limits

- **District averages are not farms.** Five years are a short history, and weather and yield trends change.
- **The data give annual area only,** so there is no kharif and rabi split. Season is information only.
- **The demonstration QUBO includes only risk, closeness and one-hot.** Caps, staple share, water and rotation are checked afterwards, not enforced. Area moves in 25% blocks.
- **Results depend on the Qiskit and Aer versions,** pinned in `crop_plan/requirements.txt`. They are separate from the root `requirements.txt`.
