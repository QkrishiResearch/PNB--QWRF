"""Problem A QAOA: Aer simulation and Quantum Art runs, scored against the exact optimum.

SYNTHETIC. Instances are rebuilt from the committed Problem A results (no pseudonym key).
Run from the repository root:

    python -m optimisation_problem_a.run_qaoa                                   # Aer, n = 16, p = 1, 2, 3
    python -m optimisation_problem_a.run_qaoa --n 8 --layers 1 2                # other size or depth
    export QART_API_KEY='<your token>'                                          # never commit it
    python -m optimisation_problem_a.run_qaoa --quantum-art Montage-E            # hardware, p = 1
    python -m optimisation_problem_a.run_qaoa --quantum-art Montage-E --qa-ideal # noise-free on their simulator
    python -m optimisation_problem_a.run_qaoa --quantum-art Montage-E --qa-fetch <JOB_ID>

Every submission is recorded in results/quantum_art/jobs/<job_id>.json (settings, angles,
instance hash) before waiting, so --qa-fetch rescoring uses exactly the submitted instance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from optimisation_problem_a import groups as G
from optimisation_problem_a import qaoa, qubo
from optimisation_problem_a.run_problem_a import LABEL, RESULTS

QA_DIR = RESULTS / "quantum_art"
SIM_DIR = RESULTS / "qaoa_simulator"
DEFAULTS = {"n": 16, "layers_sim": [1, 2, 3], "layers_qa": 1, "shots": 4096, "qa_shots": 1000, "seed": 78,
            "grid": 8, "restarts": 10, "maxiter": 150}


def build(n: int, results: Path = RESULTS, cfg_path: Path = G.CONFIG):
    cfg = G.load_config(cfg_path)
    groups, bh, u = G.load_results(results)
    inst = qubo.make_instance(G.select_instance(groups, n), bh, cfg)
    return cfg, inst, u, qubo.brute_force(inst), hashlib.sha256(Path(cfg_path).read_bytes()).hexdigest()


def run_simulator(n: int, layers, shots: int, seed: int, out_dir: Path = SIM_DIR, **opt) -> pd.DataFrame:
    cfg, inst, u, exact, cfg_sha = build(n)
    op, offset, scale = qaoa.cost_operator(inst)
    t0 = time.time()
    angles = qaoa.optimise_angles(op, layers, opt.get("grid", 8), opt.get("restarts", 10), opt.get("maxiter", 150), seed)
    rows = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for p, a in angles.items():
        circ = qaoa.bound(a["circuit"], a["betas"], a["gammas"])
        counts = qaoa.sample_aer(circ, shots, seed + p)
        st, fr = qaoa.counts_to_states(counts, inst.n)
        m, cand = qaoa.score(inst, st, fr, exact, u, cfg["alpha"]["value"])
        rows.append({"label": LABEL, "n_variables": inst.n, "layers_p": p, "seed": seed, "starts": a["starts"],
                     "two_qubit_gates": qaoa.two_qubit_gates(a["circuit"]), "expected_scaled_cost": a["expected_scaled_cost"],
                     "betas": json.dumps(np.round(a["betas"], 6).tolist()), "gammas": json.dumps(np.round(a["gammas"], 6).tolist()),
                     **m, "instance_hash": qubo.instance_hash(inst), "config_sha256": cfg_sha[:16]})
        cand.to_csv(out_dir / f"problem_a_qaoa_sim_candidates_n{inst.n}_p{p}_v1.csv", index=False)
    df = pd.DataFrame(rows).assign(runtime_s_total=round(time.time() - t0, 1))
    df.to_csv(out_dir / f"problem_a_qaoa_sim_n{inst.n}_v1.csv", index=False)
    return df


def _record(job_id: str, info: dict):
    (QA_DIR / "jobs").mkdir(parents=True, exist_ok=True)
    (QA_DIR / "jobs" / f"{job_id}.json").write_text(json.dumps(info, indent=1))


def _save_qa(run: dict, info: dict, inst, u, exact, alpha) -> tuple[Path, dict]:
    tag = f"{run['backend']}_n{info['n']}_p{info['layers']}{'_ideal' if info['ideal'] else ''}_{run['job_id']}"
    QA_DIR.mkdir(parents=True, exist_ok=True)
    (QA_DIR / f"problem_a_qaoa_quantum_art_{tag}_counts_v1.json").write_text(json.dumps(run["counts"]))  # raw first
    st, fr = qaoa.counts_to_states(run["counts"], inst.n)
    m, cand = qaoa.score(inst, st, fr, exact, u, alpha)
    row = {"label": LABEL, "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "backend": run["backend"],
           "job_id": run["job_id"], "ideal_simulation": info["ideal"], "n_variables": info["n"], "layers_p": info["layers"],
           "two_qubit_gates": info.get("two_qubit_gates"), "shots_requested": info.get("shots_requested", m["shots"]), **m,
           "instance_hash": info["instance_hash"], "settings_source": info.get("settings_source", "submission")}
    path = QA_DIR / f"problem_a_qaoa_quantum_art_{tag}_v1.csv"
    pd.DataFrame([row]).to_csv(path, index=False)
    cand.to_csv(QA_DIR / f"problem_a_qaoa_quantum_art_candidates_{tag}_v1.csv", index=False)
    return path, row


def run_quantum_art(backend_name: str, n: int, layers: int, shots: int, ideal: bool, seed: int, **opt):
    cfg, inst, u, exact, cfg_sha = build(n)
    op, offset, scale = qaoa.cost_operator(inst)
    a = qaoa.optimise_angles(op, [layers], opt.get("grid", 8), opt.get("restarts", 10), opt.get("maxiter", 150), seed)[layers]
    circ = qaoa.bound(a["circuit"], a["betas"], a["gammas"])
    backend = qaoa.quantum_art_backend(backend_name)
    info = {"n": inst.n, "layers": layers, "ideal": ideal, "seed": seed, "betas": a["betas"].tolist(), "gammas": a["gammas"].tolist(),
            "instance_hash": qubo.instance_hash(inst), "config_sha256": cfg_sha, "two_qubit_gates": qaoa.two_qubit_gates(a["circuit"]),
            "backend": backend_name}
    label = f"qwrf-problem-a-n{inst.n}-p{layers}{'-ideal' if ideal else ''}"

    def on_submit(job_id, s):
        _record(job_id, {**info, "shots_requested": s, "submitted_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})

    run = qaoa.sample_quantum_art(circ, backend, shots, label, ideal_simulation=ideal, on_submit=on_submit)
    return _save_qa(run, {**info, "shots_requested": shots}, inst, u, exact, cfg["alpha"]["value"])


def fetch(backend_name: str, job_id: str):
    rec = QA_DIR / "jobs" / f"{job_id}.json"
    if not rec.exists():
        raise SystemExit(f"No submission record {rec}; this job was not submitted from this checkout.")
    info = json.loads(rec.read_text())
    cfg, inst, u, exact, _ = build(info["n"])
    if qubo.instance_hash(inst) != info["instance_hash"]:
        raise SystemExit("The instance has changed since this job was submitted (hash mismatch); refusing to rescore.")
    run = qaoa.fetch_quantum_art(qaoa.quantum_art_backend(backend_name), job_id)
    return _save_qa(run, info, inst, u, exact, cfg["alpha"]["value"])


def _print(row: dict):
    print(f"  shots {row['shots']}: feasible {row['share_feasible']:.1%} (random {row['random_share_feasible']:.1%}), "
          f"optimum {row['share_optimal']:.2%} (random {row['random_share_optimal']:.3%}), "
          f"optimum among feasible {row['share_optimal_among_feasible']:.1%}")
    print(f"  best sample: Rs {row['best_sample_f']:,.0f} vs exact Rs {row['exact_best_f']:,.0f} "
          f"(gap {row['best_sample_gap']:.1%}, optimal = {row['best_sample_is_optimal']}); "
          f"mean feasible approximation ratio {row['approx_ratio_feasible_mean']:.3f} (random {row['random_approx_ratio_feasible_mean']:.3f})")
    if row["shots_cover_state_space"]:
        print("  note: shots >= 2^n, so finding the optimum among the samples says little; compare the shares with random")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Problem A QAOA on Aer or Quantum Art (synthetic).")
    ap.add_argument("--n", type=int, default=DEFAULTS["n"], help="instance size: the n highest-exposure groups")
    ap.add_argument("--layers", type=int, nargs="+", default=None, help="QAOA depths (simulator) or one depth (Quantum Art)")
    ap.add_argument("--shots", type=int, default=DEFAULTS["shots"], help="Aer shots")
    ap.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    ap.add_argument("--quantum-art", metavar="BACKEND", help="submit to this Quantum Art backend, e.g. Montage-E")
    ap.add_argument("--qa-ideal", action="store_true", help="noise-free run on the Quantum Art backend")
    ap.add_argument("--qa-shots", type=int, default=DEFAULTS["qa_shots"])
    ap.add_argument("--qa-fetch", metavar="JOB_ID", help="collect and score an already submitted job (no new cost)")
    a = ap.parse_args(argv)
    if a.qa_fetch:
        if not a.quantum_art:
            ap.error("--qa-fetch needs --quantum-art BACKEND")
        path, row = fetch(a.quantum_art, a.qa_fetch)
    elif a.quantum_art:
        layers = a.layers or [DEFAULTS["layers_qa"]]
        if len(layers) != 1:
            ap.error("give one depth for a Quantum Art run, e.g. --layers 1")
        path, row = run_quantum_art(a.quantum_art, a.n, layers[0], a.qa_shots, a.qa_ideal, a.seed)
    else:
        df = run_simulator(a.n, a.layers or DEFAULTS["layers_sim"], a.shots, a.seed)
        for _, r in df.iterrows():
            print(f"Aer n = {r['n_variables']}, p = {r['layers_p']} ({r['two_qubit_gates']} two-qubit gates):")
            _print(r.to_dict())
        print(f"Saved to {SIM_DIR}")
        return
    print(f"{row['backend']} job {row['job_id']} (n = {row['n_variables']}, p = {row['layers_p']}, "
          f"{'noise-free' if row['ideal_simulation'] else 'hardware'}):")
    _print(row)
    print(f"Saved {path.name} and its candidates in {QA_DIR}")


if __name__ == "__main__":
    main()
