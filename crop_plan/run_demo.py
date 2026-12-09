"""Problem B quantum demonstration: crop-plan QUBO solved with QAOA vs exact (Issue #98).

ILLUSTRATIVE. Yield risk only: no prices, costs or income are modelled, so a lower-risk
plan can mean lower income. For review by the branch manager and the agri loan officer;
not advice to farmers, never a banking action, and no claim of quantum advantage.

Run (from the repository root):
    python -m crop_plan.run_demo                                # Qiskit Aer only (default)
    QART_API_KEY=... python -m crop_plan.run_demo --quantum-art Montage-E [--qa-layers 1] [--qa-shots 1000]

QAOA angles are optimised on the local Aer simulator; only the final bound circuit is
sent to Quantum Art. Hardware runs happen only with --quantum-art (external service).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from crop_plan import inputs, qaoa, qubo

RESULTS = Path(__file__).resolve().parent / "results"
LABEL = "ILLUSTRATIVE: yield risk only, income not modelled, not advice; reviewer-only"

DEFAULTS = {
    # Chosen before any results: the drought-prone Rayalaseema district most concentrated
    # in one rainfed crop (groundnut ~65% of cropped area).
    "district_code": 502,
    "n_crops": 5,          # top eligible crops by area
    "n_blocks": 4,         # area blocks of 25% -> 20 qubits
    "mu": 1.0,             # closeness weight (stand-in for the note's distance limit D)
    "layers": [1, 2, 3],
    "mixers": ["x", "xy"],  # x: standard QAOA (baseline); xy: constraint-preserving, every sample a valid plan
    "grid": 8,             # p = 1 starting grid per angle
    "maxiter": 150,        # COBYLA iterations per depth
    "seed": 98,
    "shots": 1000,         # Aer sampling shots
    "cap_margin": 0.05,    # per-crop cap = historical max share + 5 pts (post-hoc check)
    "staple_floor": 0.90,  # staple share >= 90% of current (post-hoc check)
    "mu_sweep": [0.0, 0.1, 0.3, 1.0, 3.0, 10.0],
}


def plan_row(name: str, counts, crops, sigma, h, mu, J, caps, staple_mask, staple_now) -> dict:
    x = np.asarray(counts, dtype=float) / J
    row = {"plan": name, "label": LABEL}
    row.update({f"share__{c}": round(float(v), 4) for c, v in zip(crops, x)})
    row["risk_variance"] = float(x @ sigma @ x)
    row["distance_l1_from_current"] = float(np.abs(x - h).sum())
    row["objective"] = qubo.plan_objective(counts, sigma, h, mu, J)
    row["within_caps"] = bool((x <= caps + 1e-12).all())
    row["staple_share"] = float(x[staple_mask].sum())
    row["staple_ok"] = bool(x[staple_mask].sum() >= DEFAULTS["staple_floor"] * staple_now - 1e-12)
    return row


def run(cfg: dict = DEFAULTS, out_dir: Path = RESULTS) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    inc = inputs.load_crop_long()
    elig = inputs.eligibility_table(inc)
    elig.assign(label=LABEL).round(6).to_csv(out / "crop_plan_inputs_v1.csv", index=False)

    d = elig[(elig["district_code"] == cfg["district_code"]) & elig["eligible"]]
    crops = d.sort_values("area_share", ascending=False)["crop"].head(cfg["n_crops"]).tolist()
    district_name = d["district_name"].iloc[0]
    K, J = len(crops), cfg["n_blocks"]
    rel = inputs.relative_yields(inc, cfg["district_code"], crops)
    cov = inputs.shrunk_covariance(rel)
    sigma = cov["cov"]
    h = inputs.current_shares(inc, cfg["district_code"], crops).to_numpy()
    caps = np.minimum(1.0, inputs.max_shares(inc, cfg["district_code"], crops).to_numpy() + cfg["cap_margin"])
    staple_mask = np.array([c in inputs.STAPLE_CROPS for c in crops])
    staple_now = float(h[staple_mask].sum())

    full, obj, P = qubo.build_qubo(sigma, h, cfg["mu"], J, crops)
    n = full.n
    E = qubo.energies(full)
    e_min, e_max = float(E.min()), float(E.max())
    opt_states = np.flatnonzero(np.isclose(E, e_min, rtol=0, atol=1e-12))
    feas = np.array([qubo.is_feasible(int(s), J, K) for s in range(2 ** n)])

    # Exact reference 2: enumerate the distinct feasible plans directly.
    plans = qubo.feasible_plans(J, K)
    plan_obj = [qubo.plan_objective(c, sigma, h, cfg["mu"], J) for c in plans]
    best_plan = np.array(plans[int(np.argmin(plan_obj))])
    exact_counts = np.bincount(np.argmax(qubo.decode(int(opt_states[0]), J, K), axis=1), minlength=K)

    checks = [
        ("brute force optimum is feasible (one-hot)", bool(feas[opt_states].all())),
        ("feasible-plan enumeration agrees with 2^n brute force",
         bool(np.array_equal(best_plan, exact_counts)) and np.isclose(min(plan_obj), e_min, atol=1e-9)),
        ("penalty safe: every infeasible energy > every feasible energy", bool(E[~feas].min() > E[feas].max())),
        ("covariance positive definite after shrinkage", bool(np.all(np.linalg.eigvalsh(sigma) > 0))),
    ]

    cost_op, offset = qaoa.qubo_to_ising(full)
    scale = e_max - e_min
    scaled_op = (cost_op * (1.0 / scale)).simplify()
    rng = np.random.default_rng(cfg["seed"])
    probe = rng.integers(0, 2 ** n, size=64)
    diag = np.real(np.array([qaoa.Statevector.from_int(int(s), 2 ** n).expectation_value(cost_op) for s in probe]))
    checks.append(("Ising Hamiltonian reproduces QUBO energies (64 random states)",
                   bool(np.allclose(diag + offset, E[probe], atol=1e-8))))

    qaoa_rows, candidates, bound = [], [], {}
    candidates.append(plan_row("current_mix", h * J, crops, sigma, h, cfg["mu"], J, caps, staple_mask, staple_now))
    candidates.append(plan_row("exact_optimum", exact_counts, crops, sigma, h, cfg["mu"], J, caps, staple_mask, staple_now))
    n_feasible = int(feas.sum())
    feas_idx = np.flatnonzero(feas)
    plan_key = np.array([tuple(qubo.shares(int(st), J, K) * J) for st in feas_idx], dtype=float)  # counts per crop
    e_max_feasible = float(E[feas].max())
    for mixer in cfg["mixers"]:
        angles = qaoa.optimise_angles(scaled_op, cfg["layers"], seed=cfg["seed"], grid=cfg["grid"],
                                      maxiter=cfg["maxiter"], mixer=mixer, n_blocks=J, n_crops=K)
        for p in cfg["layers"]:
            a_p = angles[p]
            circ = qaoa.bound_circuit(a_p["circuit"], a_p["betas"], a_p["gammas"])
            bound[(mixer, p)] = circ
            prob = qaoa.ideal_probabilities(circ)
            checks.append((f"QAOA {mixer} p={p} probabilities sum to 1", bool(np.isclose(prob.sum(), 1.0, atol=1e-9))))
            if mixer == "xy":
                checks.append((f"QAOA xy p={p} keeps every state a valid plan", bool(prob[~feas].sum() < 1e-9)))
            exp_e = float(prob @ E)
            # Most likely PLAN: add up the probability of all bitstrings giving the same crop shares
            # (the same plan can be laid out over the blocks in several ways).
            plans_u, inv = np.unique(plan_key, axis=0, return_inverse=True)
            plan_prob = np.bincount(inv.ravel(), weights=prob[feas_idx], minlength=len(plans_u))
            top_plan = plans_u[int(np.argmax(plan_prob))]
            exp_feasible = float(prob[feas] @ E[feas] / prob[feas].sum()) if prob[feas].sum() > 0 else np.nan
            states, freq = qaoa.counts_to_states(qaoa.sample_aer(circ, cfg["shots"], cfg["seed"] + p))
            best_shot = int(states[np.argmin(E[states])])
            ops = circ.count_ops()
            qaoa_rows.append({
                "mixer": mixer, "layers_p": p, "label": LABEL, "simulator": "qiskit_aer",
                "approximation_ratio_full_range": 1.0 - (exp_e - e_min) / scale,
                # Among the valid plans sampled: 1 = always the optimum, 0 = always the worst valid plan.
                "approximation_ratio_valid_plans": 1.0 - (exp_feasible - e_min) / (e_max_feasible - e_min),
                "most_likely_plan_prob": float(plan_prob.max()),
                "prob_optimal": float(prob[opt_states].sum()),
                "prob_feasible": float(prob[feas].sum()),
                "random_guess_prob_optimal": len(opt_states) / (n_feasible if mixer == "xy" else 2 ** n),
                "most_likely_plan_is_optimal": bool(np.array_equal(top_plan, exact_counts)),
                "aer_shots": cfg["shots"],
                "aer_share_optimal": float(freq[np.isin(states, opt_states)].sum() / freq.sum()),
                "aer_share_feasible": float(freq[feas[states]].sum() / freq.sum()),
                "aer_best_shot_is_optimal": bool(np.isclose(E[best_shot], e_min, atol=1e-12)),
                "aer_best_shot_gap": float(E[best_shot] - e_min),
                "circuit_depth": circ.depth(),
                "two_qubit_gates": int(sum(v for k, v in ops.items() if k in ("rzz", "cx", "rxx", "ryy", "cz"))),
                "optimizer_evaluations": a_p["evaluations"],
                "betas": json.dumps([round(float(x), 6) for x in a_p["betas"]]),
                "gammas": json.dumps([round(float(x), 6) for x in a_p["gammas"]]),
            })
            candidates.append(plan_row(f"qaoa_{mixer}_p{p}_most_likely_plan", top_plan, crops,
                                       sigma, h, cfg["mu"], J, caps, staple_mask, staple_now))

    sens = []
    base_set = set(np.array(crops)[exact_counts > 0])
    for mu in cfg["mu_sweep"]:
        po = [qubo.plan_objective(c, sigma, h, mu, J) for c in plans]
        counts = np.array(plans[int(np.argmin(po))])
        chosen = set(np.array(crops)[counts > 0])
        sens.append({"mu": mu, "label": LABEL, **{f"share__{c}": v / J for c, v in zip(crops, counts)},
                     "risk_variance": float((counts / J) @ sigma @ (counts / J)),
                     "distance_l1_from_current": float(np.abs(counts / J - h).sum()),
                     "crops_entering_vs_default": ";".join(sorted(chosen - base_set)),
                     "crops_leaving_vs_default": ";".join(sorted(base_set - chosen))})

    instance = {
        "label": LABEL, "district_code": cfg["district_code"], "district_name": district_name,
        "crops": crops, "seasons": inputs.crop_seasons(crops), "n_blocks": J, "n_qubits": n,
        "current_shares": dict(zip(crops, np.round(h, 6).tolist())),
        "caps": dict(zip(crops, np.round(caps, 6).tolist())), "staple_crops": [c for c, s in zip(crops, staple_mask) if s],
        "staple_share_now": round(staple_now, 6), "mu": cfg["mu"], "onehot_penalty_P": round(P, 6),
        "relative_yield_years": [int(y) for y in rel.index],
        "covariance": np.round(sigma, 8).tolist(), "ledoit_wolf_shrinkage": round(cov["shrinkage"], 6),
        "condition_number_shrunk": round(cov["condition_number_shrunk"], 4),
        "condition_number_sample": float(f"{cov['condition_number_sample']:.6g}"), "sample_rank": cov["sample_rank"],
        "energy_min": e_min, "energy_max": e_max, "n_optimal_states": int(len(opt_states)),
        "config": {k: v for k, v in cfg.items()},
    }
    (out / "crop_plan_demo_instance_v1.json").write_text(json.dumps(instance, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(qaoa_rows).round(6).to_csv(out / "crop_plan_qaoa_results_v1.csv", index=False)
    pd.DataFrame(candidates).round(6).to_csv(out / "crop_plan_candidates_v1.csv", index=False)
    pd.DataFrame(sens).round(6).to_csv(out / "crop_plan_sensitivity_v1.csv", index=False)
    checks_df = pd.DataFrame(checks, columns=["check", "passed"])
    checks_df.to_csv(out / "crop_plan_validation_checks_v1.csv", index=False)
    if not checks_df["passed"].all():
        raise RuntimeError(f"Validation failed:\n{checks_df[~checks_df['passed']]}")
    return {"instance": instance, "qaoa": pd.DataFrame(qaoa_rows), "candidates": pd.DataFrame(candidates),
            "sensitivity": pd.DataFrame(sens), "checks": checks_df, "circuits": bound, "energies": E,
            "opt_states": opt_states, "feasible": feas, "n_blocks": J, "crops": crops, "exact_counts": exact_counts}


def run_on_quantum_art(res: dict, backend_name: str, layers: int, shots: int, out_dir: Path,
                       ideal_simulation: bool = False, mixer: str = "xy") -> pd.DataFrame:
    """Sample the bound depth-`layers` circuit on a Quantum Art backend and score the counts."""
    backend = qaoa.quantum_art_backend(backend_name)
    label = f"qwrf-crop-plan-{res['instance']['district_name'].lower()}-{mixer}-p{layers}"
    run = qaoa.sample_quantum_art(res["circuits"][(mixer, layers)], backend, shots, label, ideal_simulation=ideal_simulation)
    return score_quantum_art(res, run, mixer, layers, out_dir, ideal_simulation)


def fetch_from_quantum_art(res: dict, backend_name: str, job_id: str, layers: int, out_dir: Path,
                           ideal_simulation: bool = False, mixer: str = "xy") -> pd.DataFrame:
    """Score a job that was already submitted (e.g. the wait was interrupted); no resubmission."""
    backend = qaoa.quantum_art_backend(backend_name)
    run = qaoa.fetch_quantum_art(backend, job_id)
    return score_quantum_art(res, run, mixer, layers, out_dir, ideal_simulation)


def score_quantum_art(res: dict, run: dict, mixer: str, layers: int, out_dir: Path,
                      ideal_simulation: bool = False) -> pd.DataFrame:
    """Score Quantum Art counts against the exact optimum and save them."""
    from datetime import datetime, timezone

    shots = run["shots"]
    E, opt, feas = res["energies"], res["opt_states"], res["feasible"]
    states, freq = qaoa.counts_to_states(run["counts"])
    best = int(states[np.argmin(E[states])])
    J, K = res["n_blocks"], len(res["crops"])
    fs, ff = states[feas[states]], freq[feas[states]]
    plan_counts = {}
    for st, f in zip(fs, ff):
        key = tuple((qubo.shares(int(st), J, K) * J).astype(int))
        plan_counts[key] = plan_counts.get(key, 0) + int(f)
    top_plan = max(plan_counts, key=plan_counts.get) if plan_counts else None
    row = {
        "label": LABEL, "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "backend": run["backend"], "job_id": run["job_id"], "ideal_simulation": ideal_simulation,
        "mixer": mixer, "layers_p": layers, "shots": run["shots"], "shots_requested": run.get("shots_requested", shots),
        "share_optimal": float(freq[np.isin(states, opt)].sum() / freq.sum()),
        "share_feasible": float(freq[feas[states]].sum() / freq.sum()),
        "best_shot_is_optimal": bool(np.isclose(E[best], E.min(), atol=1e-12)),
        "best_shot_gap": float(E[best] - E.min()),
        "most_frequent_plan": json.dumps(dict(zip(res["crops"], [c / J for c in top_plan]))) if top_plan else "",
        "most_frequent_plan_is_optimal": bool(top_plan is not None and np.array_equal(np.array(top_plan), res["exact_counts"])),
    }
    out = Path(out_dir) / "quantum_art"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{run['backend']}_{mixer}_p{layers}{'_ideal' if ideal_simulation else ''}"
    df = pd.DataFrame([row])
    df.to_csv(out / f"crop_plan_quantum_art_{tag}_v1.csv", index=False)
    (out / f"crop_plan_quantum_art_{tag}_counts_v1.json").write_text(json.dumps(run["counts"], indent=1) + "\n", encoding="utf-8")
    return df


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Problem B crop-plan QAOA demonstration (ILLUSTRATIVE).")
    ap.add_argument("--outdir", type=Path, default=RESULTS)
    ap.add_argument("--quantum-art", metavar="BACKEND", default=None,
                    help="Also sample on this Quantum Art backend (e.g. Montage-E). Needs QART_API_KEY. External service.")
    ap.add_argument("--qa-layers", type=int, default=1, help="QAOA depth sent to Quantum Art (default 1: shallowest circuit).")
    ap.add_argument("--qa-mixer", choices=["xy", "x"], default="xy", help="Which QAOA variant to send (default xy).")
    ap.add_argument("--qa-shots", type=int, default=1000)
    ap.add_argument("--qa-ideal", action="store_true", help="Ask Quantum Art for a noiseless (ideal) simulation run.")
    ap.add_argument("--qa-fetch", metavar="JOB_ID", default=None,
                    help="Score an already submitted Quantum Art job by its id (needs --quantum-art; no resubmission). "
                         "Give the same --qa-mixer/--qa-layers/--qa-ideal as the original run.")
    ap.add_argument("--qa-only", action="store_true",
                    help="Only tune the circuit sent to Quantum Art (about 1 minute); its simulator files go to a "
                         "temporary folder so the committed results are not overwritten.")
    a = ap.parse_args(argv)
    if a.qa_fetch:
        if not a.quantum_art:
            ap.error("--qa-fetch needs --quantum-art BACKEND")
        import tempfile

        # Scoring needs only the QUBO energies and the exact optimum, not the QAOA tuning.
        res = run({**DEFAULTS, "mixers": []}, Path(tempfile.mkdtemp(prefix="crop_plan_fetch_")))
        print(fetch_from_quantum_art(res, a.quantum_art, a.qa_fetch, a.qa_layers, a.outdir, a.qa_ideal,
                                     a.qa_mixer).to_string(index=False))
        print(f"Quantum Art results written to {Path(a.outdir) / 'quantum_art'}")
        return 0
    if a.qa_only:
        if not a.quantum_art:
            ap.error("--qa-only needs --quantum-art")
        import tempfile

        cfg = {**DEFAULTS, "mixers": [a.qa_mixer], "layers": list(range(1, a.qa_layers + 1))}
        res = run(cfg, Path(tempfile.mkdtemp(prefix="crop_plan_qa_")))
        print(run_on_quantum_art(res, a.quantum_art, a.qa_layers, a.qa_shots, a.outdir, a.qa_ideal,
                                 a.qa_mixer).to_string(index=False))
        print(f"Quantum Art results written to {Path(a.outdir) / 'quantum_art'}")
        return 0
    res = run(DEFAULTS, a.outdir)
    pd.set_option("display.width", 220)
    print(LABEL)
    print(f"District {res['instance']['district_name']}: crops {res['instance']['crops']}, {res['instance']['n_qubits']} qubits")
    print(res["candidates"].drop(columns=["label"]).to_string(index=False))
    print(res["qaoa"].drop(columns=["label", "gammas", "betas"]).to_string(index=False))
    print(res["sensitivity"].drop(columns=["label"]).to_string(index=False))
    print(res["checks"].to_string(index=False))
    if a.quantum_art:
        print(run_on_quantum_art(res, a.quantum_art, a.qa_layers, a.qa_shots, a.outdir, a.qa_ideal,
                                 a.qa_mixer).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
