"""QAOA for the Problem B QUBO with Qiskit: Aer simulation and Quantum Art hardware (Issue #98).

Workflow (standard practice for QAOA on paid hardware):
  1. Angles are optimised locally with exact expectation values (Qiskit Aer, statevector).
     p = 1 starts from a coarse grid; deeper circuits are warm-started from the previous
     depth's angles (interpolation) and refined with COBYLA.
  2. The final circuit, with all angles bound to numbers, is sampled: on Aer by default, or
     on a Quantum Art backend through `qart-qiskit-provider` when explicitly requested.

Quantum Art access: `QartProvider()` reads the API token from the QART_API_KEY environment
variable. The token is never stored in the repository or in any output.
No claim of quantum advantage: the instance is small enough to solve exactly.
"""
from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import qaoa_ansatz
from qiskit.quantum_info import SparsePauliOp, Statevector  # noqa: F401  (Statevector re-used by run_demo)
from scipy.optimize import minimize

from crop_plan.qubo import Qubo


def qubo_to_ising(q: Qubo) -> tuple[SparsePauliOp, float]:
    """E(y) = offset + H, with y_i = (1 - Z_i) / 2 (bit 0 <-> Z = +1).

    Qubit i of the circuit is variable y_i; in Qiskit count strings qubit 0 is the
    rightmost character, so int(bitstring, 2) is the same state index used by
    `qubo.energies`.
    """
    n = q.n
    z = -q.lin / 2.0
    offset = q.const + q.lin.sum() / 2.0
    terms = []
    ii, jj = np.nonzero(q.quad)
    for i, j in zip(ii, jj):
        w = q.quad[i, j]
        offset += w / 4.0
        z[i] -= w / 4.0
        z[j] -= w / 4.0
        terms.append(("ZZ", [int(i), int(j)], w / 4.0))
    terms += [("Z", [i], z[i]) for i in range(n) if z[i] != 0.0]
    return SparsePauliOp.from_sparse_list(terms, num_qubits=n).simplify(), float(offset)



MIXERS = ("x", "xy")
BASIS_GATES = ["rx", "ry", "rz", "h", "cx", "rzz", "rxx", "ryy"]


def xy_mixer(n_blocks: int, n_crops: int) -> SparsePauliOp:
    """Sum over blocks of (XX + YY)/2 between every pair of crop qubits in the block.

    It swaps excitations between crops of one block, so the number of crops per block is
    conserved: starting from valid plans, every state stays a valid plan.
    """
    terms = []
    for j in range(n_blocks):
        q = [j * n_crops + c for c in range(n_crops)]
        for a in range(n_crops):
            for b in range(a + 1, n_crops):
                terms += [("XX", [q[a], q[b]], 0.5), ("YY", [q[a], q[b]], 0.5)]
    return SparsePauliOp.from_sparse_list(terms, num_qubits=n_blocks * n_crops)


def feasible_initial_state(n_blocks: int, n_crops: int) -> QuantumCircuit:
    """Equal superposition of all valid plans: a W state (one crop per block) in every block."""
    from qiskit.circuit.library import StatePreparation

    w = np.zeros(2 ** n_crops)
    w[[1 << c for c in range(n_crops)]] = 1 / np.sqrt(n_crops)
    qc = QuantumCircuit(n_blocks * n_crops)
    for j in range(n_blocks):
        qc.append(StatePreparation(w), list(range(j * n_crops, (j + 1) * n_crops)))
    return qc


def ansatz(cost_op: SparsePauliOp, p: int, mixer: str = "x", n_blocks: int | None = None,
           n_crops: int | None = None) -> QuantumCircuit:
    """QAOA circuit, decomposed to basic gates.

    mixer="x":  standard QAOA, |+>^n start and X mixer; one-hot kept only by the penalty.
    mixer="xy": constraint-preserving (quantum alternating operator ansatz), W-state start and
                XY mixer within each block; every sample is a valid plan.
    """
    if mixer not in MIXERS:
        raise ValueError(f"mixer must be one of {MIXERS}")
    if mixer == "x":
        circ = qaoa_ansatz(cost_op, reps=p)
    else:
        circ = qaoa_ansatz(cost_op, reps=p, initial_state=feasible_initial_state(n_blocks, n_crops),
                           mixer_operator=xy_mixer(n_blocks, n_crops))
    # Fixed basic gate set, all in Quantum Art's target: portable to Aer, QASM 2 and their compiler.
    return transpile(circ, basis_gates=BASIS_GATES, optimization_level=1, seed_transpiler=98)


def _estimator():
    from qiskit_aer.primitives import EstimatorV2 as AerEstimator

    return AerEstimator(options={"backend_options": {"method": "statevector"}, "run_options": {"shots": None}})


def optimise_angles(cost_op: SparsePauliOp, layers: list[int], grid: int = 8,
                    maxiter: int = 150, mixer: str = "x", n_blocks: int | None = None,
                    n_crops: int | None = None) -> dict[int, dict]:
    """Exact-expectation angle optimisation for each depth p (cost_op should be scaled to O(1)).

    Deterministic: a fixed grid for p = 1, then COBYLA from interpolated warm starts.
    """
    est = _estimator()
    results: dict[int, dict] = {}
    prev = None
    for p in sorted(layers):
        circ = ansatz(cost_op, p, mixer, n_blocks, n_crops)
        names = [prm.name for prm in circ.parameters]
        if not (names[:p] and all(n.startswith("β") for n in names[:p]) and all(n.startswith("γ") for n in names[p:])):
            raise RuntimeError(f"Unexpected QAOA parameter order: {names}")
        # QAOAAnsatz parameter order: betas (mixer) then gammas (cost), each length p.
        def f(x, circ=circ):
            return float(est.run([(circ, cost_op, x)]).result()[0].data.evs)

        evals = 0
        if prev is None:
            best_x, best_f = None, np.inf
            for b in np.linspace(0.05, np.pi / 2 - 0.05, grid):
                for g in np.linspace(0.05, np.pi - 0.05, grid):
                    x = np.array([b] * p + [g] * p)
                    v = f(x)
                    evals += 1
                    if v < best_f:
                        best_x, best_f = x, v
            x0 = best_x
        else:
            x0 = np.concatenate([_interp(prev[0], p), _interp(prev[1], p)])
        res = minimize(f, x0, method="COBYLA", options={"maxiter": maxiter, "rhobeg": 0.2})
        evals += int(res.nfev)
        betas, gammas = res.x[:p], res.x[p:]
        results[p] = {"betas": betas, "gammas": gammas, "expected_scaled_cost": float(res.fun),
                      "evaluations": evals, "circuit": circ}
        prev = (betas, gammas)
    return results


def _interp(a: np.ndarray, p: int) -> np.ndarray:
    """INTERP warm start: stretch depth-(p-1) angles to depth p."""
    a = np.asarray(a, dtype=float)
    if len(a) == p:
        return a
    xs = np.linspace(0, 1, len(a)) if len(a) > 1 else np.array([0.5])
    return np.interp(np.linspace(0, 1, p), xs, a)


def bound_circuit(circ: QuantumCircuit, betas, gammas) -> QuantumCircuit:
    return circ.assign_parameters(np.concatenate([betas, gammas]))


def ideal_probabilities(circ: QuantumCircuit) -> np.ndarray:
    """Exact output distribution (index = Qiskit little-endian state index)."""
    return Statevector(circ).probabilities()


def counts_to_states(counts: dict[str, int], n_bits: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """State indices and frequencies from counts keyed by bitstrings ('0101', spaced) or hex ('0x5').

    With n_bits, a binary key of another width, or any state >= 2**n_bits, raises ValueError
    (for example counts over all device qubits instead of the circuit's).
    """
    states = []
    for k in counts:
        key = str(k).replace(" ", "")
        if key.lower().startswith("0x"):
            v = int(key, 16)
        else:
            if n_bits is not None and len(key) != n_bits:
                raise ValueError(f"Count key {k!r} has {len(key)} bits; the circuit has {n_bits} qubits.")
            v = int(key, 2)
        if n_bits is not None and v >= 2 ** n_bits:
            raise ValueError(f"Count key {k!r} is outside the {n_bits}-qubit state space.")
        states.append(v)
    return np.array(states, dtype=np.int64), np.array(list(counts.values()), dtype=np.int64)


def sample_aer(circ: QuantumCircuit, shots: int, seed: int) -> dict[str, int]:
    from qiskit_aer import AerSimulator

    sim = AerSimulator(seed_simulator=seed)
    measured = circ.copy()
    measured.measure_all()
    return sim.run(transpile(measured, sim, seed_transpiler=seed), shots=shots).result().get_counts()


def quantum_art_backend(name: str):
    """A Quantum Art backend via qart-qiskit-provider; needs QART_API_KEY in the environment."""
    import os

    if not os.environ.get("QART_API_KEY"):
        raise RuntimeError("Set QART_API_KEY (Quantum Art QaaS API token) in the environment; it is never read from files.")
    from qart.qiskit_provider import QartProvider

    return QartProvider().get_backend(name)


def backend_max_shots(backend) -> int | None:
    """The backend's stated shot limit, or None if it states none.

    qart-qiskit-provider 2.0.3 exposes `configuration` as a property returning a dict;
    Qiskit BackendV1 has a `configuration()` method returning an object; some expose `max_shots`.
    """
    cfg = getattr(backend, "configuration", None)
    if callable(cfg):
        cfg = cfg()
    value = cfg.get("max_shots") if isinstance(cfg, dict) else getattr(cfg, "max_shots", None)
    if value is None:
        value = getattr(backend, "max_shots", None)
    return int(value) if value is not None else None


def sample_quantum_art(circ: QuantumCircuit, backend, shots: int, label: str,
                       ideal_simulation: bool = False, query_timeout: float | None = None,
                       on_submit=None) -> dict:
    """Submit the bound circuit to a Quantum Art backend and wait for counts.

    on_submit(job_id, shots) is called as soon as the job is accepted, before waiting,
    so the submission can be recorded even if the wait is interrupted.
    """
    if circ.parameters:
        raise ValueError("All QAOA angles must be bound before submission (QASM 2 has no parameters).")
    max_shots = backend_max_shots(backend)
    if max_shots is None:
        print(f"Note: {backend.name} states no shot limit; the server will enforce its own.")
    elif shots > max_shots:
        raise ValueError(f"{shots} shots requested; backend {backend.name} allows at most {max_shots}.")
    if circ.num_qubits > backend.num_qubits:
        raise ValueError(f"Circuit needs {circ.num_qubits} qubits; backend {backend.name} has {backend.num_qubits}.")
    measured = circ.copy()
    measured.measure_all()
    shots_requested = shots
    try:
        job = backend.run(measured, shots=shots, label=label, ideal_simulation=ideal_simulation,
                          query_timeout=query_timeout)
    except Exception as exc:  # the server can cap shots by circuit size (noisy runs)
        allowed = server_shot_limit(str(exc))
        if allowed is None or allowed >= shots:
            raise
        print(f"Note: {backend.name} allows at most {allowed} shots for this circuit; resubmitting with {allowed}.")
        shots = allowed
        job = backend.run(measured, shots=shots, label=label, ideal_simulation=ideal_simulation,
                          query_timeout=query_timeout)
    print(f"Submitted Quantum Art job {job.job_id()} on {backend.name} ({shots} shots); waiting for the result. "
          f"If you stop waiting, fetch it later with --qa-fetch {job.job_id()}.", flush=True)
    if on_submit is not None:
        on_submit(job.job_id(), shots)
    result = job.result()
    return {"job_id": job.job_id(), "backend": backend.name, "counts": result.get_counts(),
            "shots": shots, "shots_requested": shots_requested, "ideal_simulation": ideal_simulation}


def fetch_quantum_art(backend, job_id: str, query_timeout: float | None = None) -> dict:
    """Counts of an already submitted Quantum Art job (no resubmission, no new cost)."""
    print(f"Job {job_id}: status {backend.status(job_id)}", flush=True)
    result = backend.result(job_id, query_timeout=query_timeout)
    counts = result.get_counts()
    return {"job_id": job_id, "backend": backend.name, "counts": counts, "shots": int(sum(counts.values()))}


def server_shot_limit(message: str) -> int | None:
    """Shot cap stated in a Quantum Art 400 response, e.g. '... maximum supported shot count is 776 ...'."""
    import re

    m = re.search(r"maximum supported shot count is (\d+)", message)
    return int(m.group(1)) if m else None
