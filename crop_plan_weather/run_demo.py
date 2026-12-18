"""Crop-plan QAOA with weather scenarios: a separate variant of crop_plan (Issue #100).

ILLUSTRATIVE. Yield risk only: no prices, costs or income. For review by the branch manager
and the agri loan officer; not advice to farmers, never a banking action, and no claim of
quantum advantage. The original demonstration in crop_plan/ is used unchanged.

Objective (same 20 qubits and one-hot penalty as crop_plan):

    E(x) = x' Sigma x            historical yield variability (as crop_plan)
         + lam * x' M x          weather-scenario downside, M = sum_s w_s d_s d_s'
         + mu * |x - h|^2        closeness to the current mix

d_s[c] = max(0, 1 - r[s, c]) is crop c's shortfall below its normal yield in weather
scenario s (from historical analogues, see scenarios.py); x'Mx is the weighted mean of the
plan's squared scenario shortfall, so severe scenarios count more and gains are ignored.
lam = weather_weight * trace(Sigma) / trace(M): weather_weight 1 gives both risk terms the
same average size (fixed before any results); 0 reproduces crop_plan exactly.

Run (from the repository root):
    python -m crop_plan_weather.run_demo
    QART_API_KEY=... python -m crop_plan_weather.run_demo --quantum-art Montage-E --qa-only --qa-shots 776
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from crop_plan import inputs, qaoa, qubo
from crop_plan import run_demo as base
from crop_plan_weather import scenarios, single_crop

RESULTS = Path(__file__).resolve().parent / "results"
LABEL = ("ILLUSTRATIVE: yield risk under design weather scenarios, income not modelled, "
         "not advice; reviewer-only")

DEFAULTS = {
    "district_code": 502,
    "n_crops": 5,
    "n_blocks": 4,
    "mu": 1.0,
    "weather_weight": 1.0,   # x trace(Sigma)/trace(M): equal average size of the two risk terms
    "k": 10,                 # analogue district-years per scenario
    "min_n": 5,              # minimum analogues with the crop observed (else stop; no filling)
    "layers": [1, 2, 3],
    "mixers": ["xy"],        # constraint-preserving; the X-mixer baseline is in crop_plan
    "grid": 8,
    "maxiter": 150,
    "seed": 98,
    "shots": 1000,
    "cap_margin": 0.05,
    "staple_floor": 0.90,
    "weather_weight_sweep": [0.0, 0.5, 1.0, 2.0, 4.0, 8.0],
    "k_sweep": [8, 10, 13, 16],
}


def _plan_row(name, counts, crops, sigma, M, lam, D, ids, h, mu, J, caps, staple_mask, staple_now, staple_floor):
    x = np.asarray(counts, dtype=float) / J
    row = {"plan": name, "label": LABEL}
    row.update({f"share__{c}": round(float(v), 4) for c, v in zip(crops, x)})
    row["risk_variance"] = float(x @ sigma @ x)
    row["weather_downside_mean_square"] = float(x @ M @ x)
    down = scenarios.plan_scenario_downside(x, D)
    row.update({f"downside__{s}": float(v) for s, v in zip(ids, down)})
    row["worst_scenario_downside"] = float(down.max())
    row["distance_l1_from_current"] = float(np.abs(x - h).sum())
    row["objective"] = qubo.plan_objective(counts, sigma + lam * M, h, mu, J)
    row["within_caps"] = bool((x <= caps + 1e-12).all())
    row["staple_share"] = float(x[staple_mask].sum())
    row["staple_ok"] = bool(x[staple_mask].sum() >= staple_floor * staple_now - 1e-12)
    return row


def _best(plans, S, h, mu, J):
    po = [qubo.plan_objective(c, S, h, mu, J) for c in plans]
    return np.array(plans[int(np.argmin(po))]), float(min(po))


def run(cfg: dict = DEFAULTS, out_dir: Path = RESULTS) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    inc = inputs.load_crop_long()
    elig = inputs.eligibility_table(inc)
    d = elig[(elig["district_code"] == cfg["district_code"]) & elig["eligible"]]
    crops = d.sort_values("area_share", ascending=False)["crop"].head(cfg["n_crops"]).tolist()
    district_name = d["district_name"].iloc[0]
    K, J, mu = len(crops), cfg["n_blocks"], cfg["mu"]
    rel = inputs.relative_yields(inc, cfg["district_code"], crops)
    cov = inputs.shrunk_covariance(rel)
    sigma = cov["cov"]
    h = inputs.current_shares(inc, cfg["district_code"], crops).to_numpy()
    caps = np.minimum(1.0, inputs.max_shares(inc, cfg["district_code"], crops).to_numpy() + cfg["cap_margin"])
    staple_mask = np.array([c in inputs.STAPLE_CROPS for c in crops])
    staple_now = float(h[staple_mask].sum())

    used, excluded = scenarios.load_scenarios()
    weather = scenarios.load_weather()
    panel = scenarios.relative_yield_panel(crops, inc)
    imp = scenarios.analogue_impacts(crops, cfg["k"], cfg["min_n"], used, weather, panel)
    D, w, ids = imp["downside"], imp["weights"], imp["scenario_ids"]
    M = scenarios.downside_matrix(D, w)
    balance = float(np.trace(sigma) / np.trace(M)) if np.trace(M) > 0 else 0.0
    lam = cfg["weather_weight"] * balance
    S = sigma + lam * M

    full, obj, P = qubo.build_qubo(S, h, mu, J, crops)
    n = full.n
    E = qubo.energies(full)
    e_min, e_max = float(E.min()), float(E.max())
    opt_states = np.flatnonzero(np.isclose(E, e_min, rtol=0, atol=1e-12))
    feas = np.array([qubo.is_feasible(int(s), J, K) for s in range(2 ** n)])
    plans = qubo.feasible_plans(J, K)
    best_plan, best_obj = _best(plans, S, h, mu, J)
    exact_counts = np.bincount(np.argmax(qubo.decode(int(opt_states[0]), J, K), axis=1), minlength=K)
    opt_plans = {tuple(np.bincount(np.argmax(qubo.decode(int(s), J, K), axis=1), minlength=K)) for s in opt_states}
    hist_counts, _ = _best(plans, sigma, h, mu, J)

    checks = [
        ("one weather row per district-year", True),  # load_weather raises otherwise
        ("cyclone excluded (no anomaly target), used weights sum to 1",
         bool(np.isclose(w.sum(), 1.0)) and all("CYCLONE" not in s for s in ids)),
        (f"every scenario has {cfg['k']} analogues", bool((imp["analogues"].groupby("scenario_id").size() == cfg["k"]).all())),
        (f"every crop seen in >= {cfg['min_n']} analogues per scenario",
         bool((imp["table"]["n_analogues_with_crop"] >= cfg["min_n"]).all())),
        ("downsides non-negative and M positive semidefinite",
         bool((D >= 0).all() and np.linalg.eigvalsh(M).min() > -1e-12)),
        ("brute force optimum is feasible (one-hot)", bool(feas[opt_states].all())),
        ("feasible-plan enumeration agrees with 2^n brute force",
         tuple(best_plan) in opt_plans and bool(np.isclose(best_obj, e_min, atol=1e-9))),
        ("penalty safe: every infeasible energy > every feasible energy", bool(E[~feas].min() > E[feas].max())),
    ]
    cost_op, offset = qaoa.qubo_to_ising(full)
    scale = e_max - e_min
    scaled_op = (cost_op * (1.0 / scale)).simplify()
    rng = np.random.default_rng(cfg["seed"])
    probe = rng.integers(0, 2 ** n, size=64)
    diag = np.real(np.array([qaoa.Statevector.from_int(int(s), 2 ** n).expectation_value(cost_op) for s in probe]))
    checks.append(("Ising Hamiltonian reproduces QUBO energies (64 random states)",
                   bool(np.allclose(diag + offset, E[probe], atol=1e-8))))

    row_args = (crops, sigma, M, lam, D, ids, h, mu, J, caps, staple_mask, staple_now, cfg["staple_floor"])
    candidates = [_plan_row("current_mix", h * J, *row_args),
                  _plan_row("historical_only_optimum (crop_plan)", hist_counts, *row_args),
                  _plan_row("weather_aware_optimum", exact_counts, *row_args)]
    # How each plan does in each season (evaluation only; the plan is chosen over all scenarios).
    named = {"current_mix": h, "historical_only_optimum (crop_plan)": hist_counts / J,
             "weather_aware_optimum": exact_counts / J}
    season = scenarios.season_performance(named, crops, imp)
    cand_down = {r["plan"]: [r[f"downside__{s}"] for s in ids] for r in candidates}
    checks += [
        ("plan optimised over every used scenario (all weights > 0, none forced)", bool((w > 0).all())),
        ("season table has one row per plan x scenario",
         len(season) == len(named) * len(ids) and not season.duplicated(["plan", "scenario_id"]).any()),
        ("season shortfall matches the candidate plans' scenario downside",
         all(np.allclose(season[season["plan"] == p]["plan_shortfall"], cand_down[p]) for p in named)),
    ]
    # One crop picked on its own: blocks from a fixed rule (see single_crop.py), every eligible district-crop.
    single = single_crop.single_crop_table(inc, used, weather, cfg["k"], cfg["min_n"], J, LABEL)
    checks += [
        ("single crop: blocks are 0, 1, 2 or all, and given + unallotted = 1",
         bool(single["blocks_given"].isin([0, round(J / 4), round(J / 2), J]).all()
              and np.allclose(single["share_given"] + single["share_unallotted"], 1.0))),
        ("single crop: no land given where analogues are too few (nothing filled)",
         bool((single.loc[~single["enough_analogues"], "blocks_given"] == 0).all())),
    ]
    # Diagnostic only: the plan the optimiser would pick if all weight sat on one scenario
    # (same lambda). Shows why the plan is not built for a single guessed season.
    forced = []
    for i, s in enumerate(ids):
        Ms = np.outer(D[i], D[i])
        c, _ = _best(plans, sigma + lam * Ms, h, mu, J)
        x = c / J
        down = scenarios.plan_scenario_downside(x, D)
        forced.append({"forced_scenario": s, "label": "DIAGNOSTIC ONLY: not a plan; " + LABEL,
                       **{f"share__{cr}": float(v) for cr, v in zip(crops, x)},
                       "same_as_weather_aware_optimum": bool(np.array_equal(c, exact_counts)),
                       "shortfall_in_forced_scenario": float(down[i]),
                       "worst_scenario_shortfall": float(down.max()),
                       "worst_scenario": ids[int(np.argmax(down))],
                       "within_caps": bool((x <= caps + 1e-12).all())})

    qaoa_rows, bound = [], {}
    feas_idx = np.flatnonzero(feas)
    plan_key = np.array([tuple(qubo.shares(int(st), J, K) * J) for st in feas_idx], dtype=float)
    e_max_feasible = float(E[feas].max())
    for mixer in cfg["mixers"]:
        angles = qaoa.optimise_angles(scaled_op, cfg["layers"], grid=cfg["grid"],
                                      maxiter=cfg["maxiter"], mixer=mixer, n_blocks=J, n_crops=K)
        for p in cfg["layers"]:
            a_p = angles[p]
            circ = qaoa.bound_circuit(a_p["circuit"], a_p["betas"], a_p["gammas"])
            bound[(mixer, p)] = circ
            prob = qaoa.ideal_probabilities(circ)
            checks.append((f"QAOA {mixer} p={p} probabilities sum to 1", bool(np.isclose(prob.sum(), 1.0, atol=1e-9))))
            if mixer == "xy":
                checks.append((f"QAOA xy p={p} keeps every state a valid plan", bool(prob[~feas].sum() < 1e-9)))
            plans_u, inv = np.unique(plan_key, axis=0, return_inverse=True)
            plan_prob = np.bincount(inv.ravel(), weights=prob[feas_idx], minlength=len(plans_u))
            top_plan = plans_u[int(np.argmax(plan_prob))]
            exp_feasible = float(prob[feas] @ E[feas] / prob[feas].sum())
            states, freq = qaoa.counts_to_states(qaoa.sample_aer(circ, cfg["shots"], cfg["seed"] + p))
            best_shot = int(states[np.argmin(E[states])])
            ops = circ.count_ops()
            qaoa_rows.append({
                "mixer": mixer, "layers_p": p, "label": LABEL, "simulator": "qiskit_aer",
                "approximation_ratio_valid_plans": 1.0 - (exp_feasible - e_min) / (e_max_feasible - e_min),
                "prob_optimal": float(prob[opt_states].sum()),
                "prob_feasible": float(prob[feas].sum()),
                "random_guess_prob_optimal": len(opt_states) / (len(feas_idx) if mixer == "xy" else 2 ** n),
                "most_likely_plan_prob": float(plan_prob.max()),
                "most_likely_plan_is_optimal": bool(np.array_equal(top_plan, exact_counts)),
                "aer_shots": cfg["shots"],
                "aer_share_optimal": float(freq[np.isin(states, opt_states)].sum() / freq.sum()),
                "aer_best_shot_is_optimal": bool(np.isclose(E[best_shot], e_min, atol=1e-12)),
                "circuit_depth": circ.depth(),
                "two_qubit_gates": int(sum(v for k, v in ops.items() if k in ("rzz", "cx", "rxx", "ryy", "cz"))),
                "betas": json.dumps([round(float(x), 6) for x in a_p["betas"]]),
                "gammas": json.dumps([round(float(x), 6) for x in a_p["gammas"]]),
            })
            candidates.append(_plan_row(f"qaoa_{mixer}_p{p}_most_likely_plan", top_plan, *row_args))

    sens = []
    for ww in cfg["weather_weight_sweep"]:
        c, _ = _best(plans, sigma + ww * balance * M, h, mu, J)
        sens.append({"sweep": "weather_weight", "value": ww, "k": cfg["k"], "label": LABEL,
                     **{f"share__{cr}": v / J for cr, v in zip(crops, c)},
                     "weather_downside_mean_square": float((c / J) @ M @ (c / J)),
                     "risk_variance": float((c / J) @ sigma @ (c / J))})
    for k in cfg["k_sweep"]:
        imp_k = scenarios.analogue_impacts(crops, k, min(cfg["min_n"], k), used, weather, panel)
        Mk = scenarios.downside_matrix(imp_k["downside"], imp_k["weights"])
        lam_k = cfg["weather_weight"] * float(np.trace(sigma) / np.trace(Mk))
        c, _ = _best(plans, sigma + lam_k * Mk, h, mu, J)
        sens.append({"sweep": "analogues_k", "value": k, "k": k, "label": LABEL,
                     **{f"share__{cr}": v / J for cr, v in zip(crops, c)},
                     "weather_downside_mean_square": float((c / J) @ Mk @ (c / J)),
                     "risk_variance": float((c / J) @ sigma @ (c / J))})

    instance = {
        "label": LABEL, "district_code": cfg["district_code"], "district_name": district_name,
        "crops": crops, "n_blocks": J, "n_qubits": n, "current_shares": dict(zip(crops, np.round(h, 6).tolist())),
        "caps": dict(zip(crops, np.round(caps, 6).tolist())), "mu": mu,
        "weather_weight": cfg["weather_weight"], "lambda_balance": round(balance, 6), "lambda": round(lam, 6),
        "scenarios_used": ids, "scenario_weights_used": np.round(w, 6).tolist(),
        "scenarios_excluded": excluded[["scenario_id", "exclusion_reason"]].to_dict("records"),
        "weight_basis": "C2 equal design weights renormalised over the used scenarios; not probabilities "
                        "(4 of the 5 used scenarios are stress cases, so the mix is stress-weighted)",
        "analogue_pool": f"{len(weather)} district-years ({weather.index.get_level_values(0).nunique()} districts)",
        "k": cfg["k"], "min_n": cfg["min_n"],
        "covariance": np.round(sigma, 8).tolist(), "weather_downside_matrix": np.round(M, 8).tolist(),
        "onehot_penalty_P": round(P, 6), "energy_min": e_min, "energy_max": e_max,
        "n_optimal_states": int(len(opt_states)), "config": dict(cfg),
    }
    (out / "crop_plan_weather_instance_v1.json").write_text(json.dumps(instance, indent=2) + "\n", encoding="utf-8")
    imp["table"].assign(label=LABEL).round(6).to_csv(out / "crop_plan_weather_scenario_yields_v1.csv", index=False)
    imp["analogues"].round(6).to_csv(out / "crop_plan_weather_analogues_v1.csv", index=False)
    pd.DataFrame(qaoa_rows).round(6).to_csv(out / "crop_plan_weather_qaoa_results_v1.csv", index=False)
    pd.DataFrame(candidates).round(6).to_csv(out / "crop_plan_weather_candidates_v1.csv", index=False)
    pd.DataFrame(sens).round(6).to_csv(out / "crop_plan_weather_sensitivity_v1.csv", index=False)
    season.assign(label=LABEL).round(6).to_csv(out / "crop_plan_weather_season_performance_v1.csv", index=False)
    pd.DataFrame(forced).round(6).to_csv(out / "crop_plan_weather_forced_scenario_diagnostic_v1.csv", index=False)
    single.round(6).to_csv(out / "crop_plan_weather_single_crop_v1.csv", index=False)
    checks_df = pd.DataFrame(checks, columns=["check", "passed"])
    checks_df.to_csv(out / "crop_plan_weather_validation_checks_v1.csv", index=False)
    if not checks_df["passed"].all():
        raise RuntimeError(f"Validation failed:\n{checks_df[~checks_df['passed']]}")
    return {"instance": instance, "qaoa": pd.DataFrame(qaoa_rows), "candidates": pd.DataFrame(candidates),
            "sensitivity": pd.DataFrame(sens), "season": season, "single_crop": single, "forced": pd.DataFrame(forced),
            "checks": checks_df, "circuits": bound, "energies": E,
            "opt_states": opt_states, "feasible": feas, "n_blocks": J, "crops": crops,
            "exact_counts": exact_counts, "historical_counts": hist_counts, "impacts": imp}


def _save_quantum_art(res: dict, run_info: dict, mixer: str, layers: int, out_dir: Path, ideal: bool,
                      settings_source: str) -> pd.DataFrame:
    """Save the raw counts, score them with crop_plan's scorer (unchanged) and store the scores
    under this variant's names and label. Names carry the job id: no run overwrites another."""
    out = Path(out_dir) / "quantum_art"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{run_info['backend']}_{mixer}_p{layers}{'_ideal' if ideal else ''}_{run_info['job_id']}"
    (out / f"crop_plan_weather_quantum_art_{tag}_counts_v1.json").write_text(
        json.dumps(run_info["counts"], indent=1) + "\n", encoding="utf-8")   # before scoring
    with tempfile.TemporaryDirectory(prefix="crop_plan_weather_qa_") as tmp:
        df = base.score_quantum_art(res, run_info, mixer, layers, Path(tmp), ideal,
                                    settings_source=settings_source).assign(label=LABEL)
    df.to_csv(out / f"crop_plan_weather_quantum_art_{tag}_v1.csv", index=False)
    return df


def run_on_quantum_art(res, backend_name, layers, shots, out_dir, ideal=False, mixer="xy") -> pd.DataFrame:
    backend = qaoa.quantum_art_backend(backend_name)
    label = f"qwrf-crop-plan-weather-{res['instance']['district_name'].lower()}-{mixer}-p{layers}"
    info = qaoa.sample_quantum_art(
        res["circuits"][(mixer, layers)], backend, shots, label, ideal_simulation=ideal,
        on_submit=lambda job_id, n: base.record_submission(out_dir, job_id, backend.name, mixer, layers, n, ideal, label))
    return _save_quantum_art(res, info, mixer, layers, out_dir, ideal, "submission")


def fetch_from_quantum_art(res, backend_name, job_id, out_dir, layers=None, ideal=None, mixer=None) -> pd.DataFrame:
    """Score a submitted job without resubmitting; settings from its submission record when there is one
    (contradicting arguments are refused), otherwise from the arguments (default xy, p = 1, noise model)."""
    rec = base.read_submission(out_dir, job_id)
    given = {"mixer": mixer, "layers_p": layers, "ideal_simulation": ideal}
    if rec is not None:
        clash = {k: (v, rec[k]) for k, v in given.items() if v is not None and v != rec[k]}
        if clash:
            raise ValueError(f"Job {job_id} was submitted with different settings (given, recorded): {clash}")
        mixer, layers, ideal, source = rec["mixer"], rec["layers_p"], rec["ideal_simulation"], "submission_record"
    else:
        mixer, layers, ideal, source = mixer or "xy", layers or 1, bool(ideal), "command_line (no submission record)"
    info = qaoa.fetch_quantum_art(qaoa.quantum_art_backend(backend_name), job_id)
    return _save_quantum_art(res, info, mixer, layers, out_dir, ideal, source)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Crop-plan QAOA with weather scenarios (ILLUSTRATIVE).")
    ap.add_argument("--outdir", type=Path, default=RESULTS)
    ap.add_argument("--weather-weight", type=float, default=DEFAULTS["weather_weight"])
    ap.add_argument("--quantum-art", metavar="BACKEND", default=None,
                    help="Also sample on this Quantum Art backend (e.g. Montage-E). Needs QART_API_KEY. External service.")
    ap.add_argument("--qa-layers", type=int, default=None, help="Depth sent (default 1).")
    ap.add_argument("--qa-mixer", choices=["xy", "x"], default=None, help="Variant sent (default xy).")
    ap.add_argument("--qa-shots", type=int, default=776, help="Montage-E allows at most 776 for this circuit size.")
    ap.add_argument("--qa-ideal", action="store_true", default=None,
                    help="Ask Quantum Art for a noiseless (ideal) simulation run.")
    ap.add_argument("--qa-fetch", metavar="JOB_ID", default=None,
                    help="Score an already submitted job (needs --quantum-art; no resubmission). Settings come "
                         "from the job's submission record when there is one.")
    ap.add_argument("--qa-only", action="store_true",
                    help="Only tune the circuit sent to Quantum Art; simulator files go to a temporary folder.")
    a = ap.parse_args(argv)
    cfg = {**DEFAULTS, "weather_weight": a.weather_weight}
    if (a.qa_fetch or a.qa_only) and not a.quantum_art:
        ap.error("--qa-fetch and --qa-only need --quantum-art BACKEND")
    if a.qa_fetch:
        with tempfile.TemporaryDirectory(prefix="crop_plan_weather_fetch_") as tmp:
            res = run({**cfg, "mixers": []}, Path(tmp))
            print(fetch_from_quantum_art(res, a.quantum_art, a.qa_fetch, a.outdir, a.qa_layers, a.qa_ideal,
                                         a.qa_mixer).to_string(index=False))
        return 0
    layers, mixer, ideal = a.qa_layers or 1, a.qa_mixer or "xy", bool(a.qa_ideal)
    if a.qa_only:
        with tempfile.TemporaryDirectory(prefix="crop_plan_weather_qa_") as tmp:
            res = run({**cfg, "mixers": [mixer], "layers": list(range(1, layers + 1))}, Path(tmp))
            print(run_on_quantum_art(res, a.quantum_art, layers, a.qa_shots, a.outdir, ideal, mixer).to_string(index=False))
        return 0
    if a.quantum_art and (layers not in DEFAULTS["layers"] or mixer not in DEFAULTS["mixers"]):
        ap.error(f"The full run builds layers {DEFAULTS['layers']} and mixers {DEFAULTS['mixers']}; "
                 f"use --qa-only for --qa-layers {layers} / --qa-mixer {mixer}.")
    res = run(cfg, a.outdir)
    pd.set_option("display.width", 240)
    print(LABEL)
    inst = res["instance"]
    print(f"District {inst['district_name']}: crops {inst['crops']}, {inst['n_qubits']} qubits, "
          f"scenarios {inst['scenarios_used']}, lambda {inst['lambda']}")
    print(res["impacts"]["table"].pivot(index="scenario_id", columns="crop", values="relative_yield").round(3).to_string())
    print(res["candidates"].drop(columns=["label"]).to_string(index=False))
    print(res["qaoa"].drop(columns=["label", "gammas", "betas"]).to_string(index=False))
    print(res["sensitivity"].drop(columns=["label"]).to_string(index=False))
    print(res["season"].pivot(index="scenario_id", columns="plan", values="plan_shortfall").round(3).to_string())
    print(res["forced"].drop(columns=["label"]).to_string(index=False))
    sc = res["single_crop"]
    print(sc[sc["district_code"] == inst["district_code"]][["crop", "worst_year_relative_yield", "mean_bad_season_loss",
                                                           "blocks_given", "reason"]].round(3).to_string(index=False))
    print(res["checks"].to_string(index=False))
    if a.quantum_art:
        print(run_on_quantum_art(res, a.quantum_art, layers, a.qa_shots, a.outdir, ideal, mixer).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
