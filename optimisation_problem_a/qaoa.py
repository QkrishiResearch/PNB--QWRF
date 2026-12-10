"""QAOA for Problem A: angle optimisation on Aer, sampling on Aer or Quantum Art, exact re-scoring.

Workflow:
  1. The Ising Hamiltonian of the QUBO (ising.py) becomes the cost operator. Qubit i is
     group i of the instance (x_i = 1 <-> qubit i measured 1). In Qiskit count strings qubit 0
     is the rightmost character, so int(key, 2) is the same state index used by
     qubo.bitstrings: bit i of the index is x_i.
  2. Angles are optimised locally with exact expectation values (Aer statevector): a grid
     plus seeded random restarts for p = 1, warm starts (interpolation) for deeper circuits,
     refined with COBYLA.
  3. The bound circuit is sampled on Aer or, when asked, on a Quantum Art backend.
  4. Every sample is decoded to a plan and checked against the hard limits. Infeasible plans
     are discarded, never repaired. Feasible plans are re-scored exactly with f(x) and by
     scenario, and compared with the brute-force optimum.

Standard QAOA (|+>^n start, X mixer): capacity is only a soft penalty, so samples can be
infeasible. No claim of quantum advantage: instances this size are solved exactly.
Quantum Art access: QART_API_KEY from the environment only, never stored.
"""
from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import qaoa_ansatz
from qiskit.quantum_info import SparsePauliOp
from scipy.optimize import minimize

from optimisation_problem_a import ising, qubo

BASIS_GATES = ["rx", "ry", "rz", "h", "cx", "rzz"]


def cost_operator(inst: qubo.Instance) -> tuple[SparsePauliOp, float, float]:
    """(H / scale, offset, scale): QUBO energy E(x) = offset + scale * <z|H/scale|z>."""
    h, J, offset = ising.qubo_to_ising(*qubo.qubo_terms(inst))
    terms = [("Z", [i], float(h[i])) for i in range(inst.n) if h[i] != 0]
    terms += [("ZZ", [i, j], float(J[i, j])) for i in range(inst.n) for j in range(i + 1, inst.n) if J[i, j] != 0]
    scale = max(abs(c) for _, _, c in terms) if terms else 1.0
    op = SparsePauliOp.from_sparse_list([(p, q, c / scale) for p, q, c in terms], num_qubits=inst.n).simplify()
    return op, float(offset), float(scale)


def ansatz(cost_op: SparsePauliOp, p: int) -> QuantumCircuit:
    circ = qaoa_ansatz(cost_op, reps=p)
    return transpile(circ, basis_gates=BASIS_GATES, optimization_level=1, seed_transpiler=78)


def _estimator():
    from qiskit_aer.primitives import EstimatorV2 as AerEstimator

    return AerEstimator(options={"backend_options": {"method": "statevector"}, "run_options": {"shots": None}})


def _interp(a, p):
    a = np.asarray(a, float)
    if len(a) == p:
        return a
    xs = np.linspace(0, 1, len(a)) if len(a) > 1 else np.array([0.5])
    return np.interp(np.linspace(0, 1, p), xs, a)


def optimise_angles(cost_op: SparsePauliOp, layers, grid: int = 8, restarts: int = 10, maxiter: int = 150,
                    seed: int = 78) -> dict[int, dict]:
    """Exact-expectation angles per depth. Deterministic for a given seed."""
    est, rng, out, prev = _estimator(), np.random.default_rng(seed), {}, None
    for p in sorted(layers):
        circ = ansatz(cost_op, p)
        names = [prm.name for prm in circ.parameters]
        if not (all(n.startswith("β") for n in names[:p]) and all(n.startswith("γ") for n in names[p:])):
            raise RuntimeError(f"unexpected QAOA parameter order: {names}")

        def f(x, circ=circ):
            return float(est.run([(circ, cost_op, x)]).result()[0].data.evs)

        starts = []
        if prev is None:
            pts = [(f(np.array([b] * p + [g] * p)), np.array([b] * p + [g] * p))
                   for b in np.linspace(0.05, np.pi / 2 - 0.05, grid) for g in np.linspace(0.05, np.pi - 0.05, grid)]
            starts.append(min(pts, key=lambda t: t[0])[1])
            starts += [np.concatenate([rng.uniform(0, np.pi / 2, p), rng.uniform(0, np.pi, p)]) for _ in range(restarts)]
        else:
            starts.append(np.concatenate([_interp(prev[0], p), _interp(prev[1], p)]))
        best = None
        for x0 in starts:
            r = minimize(f, x0, method="COBYLA", options={"maxiter": maxiter, "rhobeg": 0.2})
            if best is None or r.fun < best.fun:
                best = r
        out[p] = {"betas": best.x[:p], "gammas": best.x[p:], "expected_scaled_cost": float(best.fun), "circuit": circ,
                  "starts": len(starts)}
        prev = (best.x[:p], best.x[p:])
    return out


def bound(circ: QuantumCircuit, betas, gammas) -> QuantumCircuit:
    return circ.assign_parameters(np.concatenate([betas, gammas]))


def two_qubit_gates(circ: QuantumCircuit) -> int:
    return sum(1 for ins in circ.data if ins.operation.num_qubits == 2)


def sample_aer(circ: QuantumCircuit, shots: int, seed: int) -> dict[str, int]:
    from qiskit_aer import AerSimulator

    sim = AerSimulator(seed_simulator=seed)
    m = circ.copy()
    m.measure_all()
    return sim.run(transpile(m, sim, seed_transpiler=seed), shots=shots).result().get_counts()


def counts_to_states(counts: dict[str, int], n_bits: int) -> tuple[np.ndarray, np.ndarray]:
    """State indices and frequencies from binary ('0101', spaced) or hex ('0x5') keys; wrong widths raise."""
    states = []
    for k in counts:
        key = str(k).replace(" ", "")
        if key.lower().startswith("0x"):
            v = int(key, 16)
        else:
            if len(key) != n_bits:
                raise ValueError(f"count key {k!r} has {len(key)} bits; the circuit has {n_bits} qubits")
            v = int(key, 2)
        if v >= 2 ** n_bits:
            raise ValueError(f"count key {k!r} is outside the {n_bits}-qubit state space")
        states.append(v)
    return np.array(states, np.int64), np.array(list(counts.values()), np.int64)


def score(inst: qubo.Instance, states: np.ndarray, freq: np.ndarray, exact: dict, u: pd.DataFrame,
          alpha: float, top_k: int = 5) -> tuple[dict, pd.DataFrame]:
    """Metrics for a set of samples and the top feasible candidates re-scored by scenario."""
    X = qubo.bitstrings(inst.n, states)
    ev = qubo.evaluate(inst, X)
    shots = int(freq.sum())
    feas = ev["feasible"]
    best_f, best_idx = exact["best_f"], exact["best_index"]
    f_feas = ev["f"][feas]
    uniform_feasible = exact["n_feasible"] / 2 ** inst.n
    f_all = exact["eval"]["f"][exact["eval"]["feasible"]]
    uniform_ratio = float(f_all.mean() / best_f) if len(f_all) else np.nan
    m = {"shots": shots, "distinct_states": int(len(states)),
         "share_feasible": float(freq[feas].sum() / shots),
         "share_optimal": float(freq[states == best_idx].sum() / shots),
         "share_optimal_among_feasible": float(freq[states == best_idx].sum() / freq[feas].sum()) if feas.any() else 0.0,
         "random_share_feasible": uniform_feasible, "random_share_optimal": 1 / 2 ** inst.n,
         "best_sample_f": float(f_feas.max()) if feas.any() else np.nan, "exact_best_f": best_f,
         "best_sample_gap": float((best_f - f_feas.max()) / best_f) if feas.any() else np.nan,
         "best_sample_is_optimal": bool(feas.any() and np.isclose(f_feas.max(), best_f)),
         "approx_ratio_feasible_mean": float((freq[feas] * f_feas).sum() / freq[feas].sum() / best_f) if feas.any() else np.nan,
         "random_approx_ratio_feasible_mean": uniform_ratio,
         "shots_cover_state_space": bool(shots >= 2 ** inst.n)}
    order = np.argsort(-np.where(feas, ev["f"], -np.inf), kind="stable")
    rows = []
    gid = inst.group_ids
    piv = u.pivot(index="group_id", columns="scenario_id", values="U_gs").loc[gid]
    for rank, k in enumerate([k for k in order if feas[k]][:top_k], 1):
        x = X[k].astype(bool)
        row = {"rank": rank, "bitstring_x0_first": "".join(map(str, X[k])), "groups": ";".join(np.array(gid)[x]),
               "count": int(freq[k]), "f_inr": float(ev["f"][k]), "gap_to_optimum": float((best_f - ev["f"][k]) / best_f),
               "effort_hours": float(ev["effort"][k]), "is_optimum": bool(states[k] == best_idx)}
        row.update({f"benefit_inr__{s}": float(alpha * piv[s].to_numpy()[x].sum()) for s in piv.columns})
        rows.append(row)
    return m, pd.DataFrame(rows)


# ---------------- Quantum Art (qart-qiskit-provider 2.0.3) ----------------
# Same submission rules as crop_plan/qaoa.py (Issue #98): token from the environment only,
# shot limit read from the backend, one automatic resubmission at a server-stated cap.

def quantum_art_backend(name: str):
    if not os.environ.get("QART_API_KEY"):
        raise RuntimeError("Set QART_API_KEY (Quantum Art QaaS API token) in the environment; it is never read from files.")
    from qart.qiskit_provider import QartProvider

    return QartProvider().get_backend(name)


def backend_max_shots(backend) -> int | None:
    cfg = getattr(backend, "configuration", None)
    if callable(cfg):
        cfg = cfg()
    value = cfg.get("max_shots") if isinstance(cfg, dict) else getattr(cfg, "max_shots", None)
    if value is None:
        value = getattr(backend, "max_shots", None)
    return int(value) if value is not None else None


def server_shot_limit(message: str) -> int | None:
    m = re.search(r"maximum supported shot count is (\d+)", message)
    return int(m.group(1)) if m else None


def sample_quantum_art(circ: QuantumCircuit, backend, shots: int, label: str, ideal_simulation: bool = False,
                       on_submit=None) -> dict:
    if circ.parameters:
        raise ValueError("all QAOA angles must be bound before submission")
    mx = backend_max_shots(backend)
    if mx is not None and shots > mx:
        raise ValueError(f"{shots} shots requested; backend {backend.name} allows at most {mx}")
    if circ.num_qubits > backend.num_qubits:
        raise ValueError(f"circuit needs {circ.num_qubits} qubits; backend {backend.name} has {backend.num_qubits}")
    m = circ.copy()
    m.measure_all()
    requested = shots
    try:
        job = backend.run(m, shots=shots, label=label, ideal_simulation=ideal_simulation)
    except Exception as exc:
        allowed = server_shot_limit(str(exc))
        if allowed is None or allowed >= shots:
            raise
        print(f"Note: {backend.name} allows at most {allowed} shots for this circuit; resubmitting with {allowed}.")
        shots = allowed
        job = backend.run(m, shots=shots, label=label, ideal_simulation=ideal_simulation)
    print(f"Submitted Quantum Art job {job.job_id()} on {backend.name} ({shots} shots); waiting. "
          f"If you stop waiting, collect it later with --qa-fetch {job.job_id()}.", flush=True)
    if on_submit is not None:
        on_submit(job.job_id(), shots)
    res = job.result()
    return {"job_id": job.job_id(), "backend": backend.name, "counts": res.get_counts(), "shots": shots,
            "shots_requested": requested, "ideal_simulation": ideal_simulation}


def fetch_quantum_art(backend, job_id: str) -> dict:
    print(f"Job {job_id}: status {backend.status(job_id)}", flush=True)
    counts = backend.result(job_id).get_counts()
    return {"job_id": job_id, "backend": backend.name, "counts": counts, "shots": int(sum(counts.values()))}
