"""Problem A QAOA tests: qubit <-> group mapping, Ising operator, count parsing, scoring, job records."""
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("qiskit")
pytest.importorskip("qiskit_aer")
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from optimisation_problem_a import qaoa, qubo
from optimisation_problem_a import run_qaoa as R
from optimisation_problem_a.tests.test_problem_a import tiny


def test_cost_operator_reproduces_qubo_energy_on_every_basis_state():
    inst = tiny(beta=0.1, gamma=0.5, lam=1.0)
    op, offset, scale = qaoa.cost_operator(inst)
    E = qubo.energy(qubo.qubo_terms(inst), qubo.bitstrings(inst.n))
    for k in range(2 ** inst.n):
        sv = Statevector.from_int(k, 2 ** inst.n)
        assert offset + scale * sv.expectation_value(op).real == pytest.approx(E[k])


def test_measured_bitstring_maps_to_the_right_groups():
    # Prepare x = (1, 0, 1, 1, 0): qubit i is group i; the count key must decode to the same plan.
    x = [1, 0, 1, 1, 0]
    qc = QuantumCircuit(5)
    for i, b in enumerate(x):
        if b:
            qc.x(i)
    counts = qaoa.sample_aer(qc, 10, seed=1)
    st, fr = qaoa.counts_to_states(counts, 5)
    assert fr.tolist() == [10]
    assert qubo.bitstrings(5, st)[0].tolist() == x


def test_counts_parsing_rejects_wrong_widths_and_accepts_hex():
    st, fr = qaoa.counts_to_states({"0x5": 3, "011": 1}, 3)
    assert st.tolist() == [5, 3] and fr.tolist() == [3, 1]
    with pytest.raises(ValueError):
        qaoa.counts_to_states({"0101": 1}, 3)
    with pytest.raises(ValueError):
        qaoa.counts_to_states({"0x9": 1}, 3)


def test_score_discards_infeasible_plans_and_rescores_by_scenario():
    inst = tiny()
    exact = qubo.brute_force(inst)
    u = pd.DataFrame([{"group_id": g, "scenario_id": s, "U_gs": v * (1 if s == "S1" else 2)}
                      for g, v in zip(inst.group_ids, [10.0, 20.0, 30.0]) for s in ["S1", "S2"]])
    # 0b011 = {0,1} is infeasible; 0b101 = {0,2} is the optimum; 0b001 = {0}.
    m, cand = qaoa.score(inst, np.array([0b011, 0b101, 0b001]), np.array([6, 3, 1]), exact, u, alpha=0.5)
    assert m["share_feasible"] == pytest.approx(0.4) and m["share_optimal"] == pytest.approx(0.3)
    assert m["share_optimal_among_feasible"] == pytest.approx(0.75) and m["best_sample_is_optimal"]
    assert cand["groups"].tolist() == ["g0;g2", "g0"]
    assert cand.loc[0, "benefit_inr__S1"] == pytest.approx(0.5 * (10 + 30))
    assert cand.loc[0, "benefit_inr__S2"] == pytest.approx(0.5 * (20 + 60))


def test_angle_optimisation_beats_the_uniform_superposition():
    inst = tiny(beta=0.1, gamma=0.5, lam=1.0)
    op, _, _ = qaoa.cost_operator(inst)
    a = qaoa.optimise_angles(op, [1], grid=4, restarts=2, maxiter=60, seed=3)[1]
    plus = Statevector.from_label("+" * inst.n).expectation_value(op).real
    assert a["expected_scaled_cost"] < plus


def test_fetch_refuses_a_changed_instance(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "QA_DIR", tmp_path)
    (tmp_path / "jobs").mkdir()
    (tmp_path / "jobs" / "job1.json").write_text(json.dumps({"n": 8, "layers": 1, "ideal": False, "instance_hash": "different"}))
    with pytest.raises(SystemExit, match="hash mismatch"):
        R.fetch("Montage-E", "job1")
    with pytest.raises(SystemExit, match="No submission record"):
        R.fetch("Montage-E", "nojob")


def test_quantum_art_needs_the_token_from_the_environment(monkeypatch):
    monkeypatch.delenv("QART_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="QART_API_KEY"):
        qaoa.quantum_art_backend("Montage-E")


class _FakeJob:
    def __init__(self, counts): self._c = counts
    def job_id(self): return "fake-1"
    def result(self):
        c = self._c
        return type("R", (), {"get_counts": lambda self: c})()


class _FakeBackend:
    name, num_qubits = "Fake-QA", 32
    configuration = {"max_shots": 10000}
    def __init__(self): self.calls = []
    def run(self, circ, shots, **kw):
        self.calls.append(shots)
        if shots > 500:
            raise RuntimeError("400: maximum supported shot count is 500 for this circuit")
        return _FakeJob({"101": shots})


def test_submission_resubmits_once_at_the_server_cap_and_records_before_waiting():
    qc = QuantumCircuit(3)
    seen = []
    be = _FakeBackend()
    run = qaoa.sample_quantum_art(qc, be, 1000, "t", on_submit=lambda j, s: seen.append((j, s)))
    assert be.calls == [1000, 500] and run["shots"] == 500 and seen == [("fake-1", 500)]
