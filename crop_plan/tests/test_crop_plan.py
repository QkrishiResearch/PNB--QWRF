"""Tests for the Problem B crop-plan QAOA demonstration (Issue #98)."""
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("qiskit")
pytest.importorskip("qiskit_aer")

from crop_plan import inputs, qaoa, qubo, run_demo  # noqa: E402

SMALL = {**run_demo.DEFAULTS, "n_crops": 3, "n_blocks": 2, "layers": [1], "grid": 3, "maxiter": 30,
         "shots": 200, "mu_sweep": [0.0, 1.0]}


def _toy():
    sigma = np.array([[0.04, 0.01, 0.0], [0.01, 0.09, 0.02], [0.0, 0.02, 0.01]])
    h = np.array([0.6, 0.3, 0.1])
    return sigma, h


def test_no_imputation_crops_with_missing_years_are_ineligible():
    elig = inputs.eligibility_table(inputs.load_crop_long())
    bad = elig[elig["years_with_usable_yield"] < elig["years_total"]]
    assert len(bad) > 0 and not bad["eligible"].any()
    assert bad["eligibility_reason"].str.contains("not filled").all()


def test_relative_yields_refuse_missing_values():
    inc = inputs.load_crop_long()
    elig = inputs.eligibility_table(inc)
    row = elig[~elig["eligible"]].iloc[0]
    with pytest.raises(ValueError, match="nothing is filled"):
        inputs.relative_yields(inc, int(row["district_code"]), [row["crop"]])


def test_penalty_makes_every_infeasible_assignment_worse():
    sigma, h = _toy()
    full, obj, P = qubo.build_qubo(sigma, h, 1.0, 2, ["a", "b", "c"])
    E = qubo.energies(full)
    feas = np.array([qubo.is_feasible(s, 2, 3) for s in range(2 ** full.n)])
    assert E[~feas].min() > E[feas].max()
    # Feasible energies equal the plan objective (penalty is zero on valid plans).
    for s in np.flatnonzero(feas):
        counts = qubo.shares(int(s), 2, 3) * 2
        assert np.isclose(E[s], qubo.plan_objective(counts, sigma, h, 1.0, 2))


def test_ising_mapping_reproduces_qubo_energies():
    from qiskit.quantum_info import Statevector

    sigma, h = _toy()
    full, _, _ = qubo.build_qubo(sigma, h, 0.5, 2, ["a", "b", "c"])
    op, offset = qaoa.qubo_to_ising(full)
    E = qubo.energies(full)
    for s in range(2 ** full.n):
        assert np.isclose(float(np.real(Statevector.from_int(s, 2 ** full.n).expectation_value(op))) + offset, E[s])


def test_xy_ansatz_only_produces_valid_plans():
    sigma, h = _toy()
    full, _, _ = qubo.build_qubo(sigma, h, 1.0, 2, ["a", "b", "c"])
    op, _ = qaoa.qubo_to_ising(full)
    circ = qaoa.ansatz(op, 1, "xy", 2, 3)
    probs = qaoa.ideal_probabilities(qaoa.bound_circuit(circ, [0.7], [1.3]))
    feas = np.array([qubo.is_feasible(s, 2, 3) for s in range(2 ** 6)])
    assert probs[~feas].sum() < 1e-9 and np.isclose(probs.sum(), 1.0)


def test_small_pipeline_end_to_end(tmp_path):
    res = run_demo.run(SMALL, tmp_path)
    assert res["checks"]["passed"].all()
    q = res["qaoa"].set_index("mixer")
    assert q.loc["xy", "prob_feasible"] > 0.999
    assert q.loc["xy", "prob_optimal"] > q.loc["xy", "random_guess_prob_optimal"]
    cand = pd.read_csv(tmp_path / "crop_plan_candidates_v1.csv")
    shares = cand.filter(like="share__")
    assert np.allclose(shares.sum(axis=1), 1.0, atol=1e-6)
    for f in ("crop_plan_candidates_v1.csv", "crop_plan_qaoa_results_v1.csv", "crop_plan_sensitivity_v1.csv"):
        assert (pd.read_csv(tmp_path / f)["label"] == run_demo.LABEL).all()
    inst = json.loads((tmp_path / "crop_plan_demo_instance_v1.json").read_text())
    assert inst["n_qubits"] == 6 and "QART" not in json.dumps(inst)


class _FakeJob:
    def __init__(self, counts):
        self._counts = counts

    def job_id(self):
        return "fake-123"

    def result(self):
        counts = self._counts

        class R:
            def get_counts(self_inner):
                return counts
        return R()


class _FakeBackend:
    name = "Fake-QA"
    num_qubits = 6

    def __init__(self):
        self.submitted = None

    @property
    def configuration(self):  # a property returning a dict, as in qart-qiskit-provider 2.0.3
        return {"backend_name": "Fake-QA", "max_shots": 500, "num_qubits": 6}

    def run(self, circuit, **kw):
        self.submitted = (circuit, kw)
        return _FakeJob({"001001": 300, "010001": 100, "111111": 100})


def test_quantum_art_submission_guards_and_scoring(tmp_path, monkeypatch):
    res = run_demo.run(SMALL, tmp_path)
    fake = _FakeBackend()
    monkeypatch.setattr(qaoa, "quantum_art_backend", lambda name: fake)
    df = run_demo.run_on_quantum_art(res, "Fake-QA", 1, 400, tmp_path, mixer="xy")
    circ, kw = fake.submitted
    assert not circ.parameters and kw["shots"] == 400 and kw["label"].startswith("qwrf-crop-plan")
    assert df.loc[0, "job_id"] == "fake-123"
    assert np.isclose(df.loc[0, "share_feasible"], 0.8)          # "111111" is not a valid plan
    with pytest.raises(ValueError, match="at most 500"):
        qaoa.sample_quantum_art(res["circuits"][("xy", 1)], fake, 600, "x")
    unbound = qaoa.ansatz(qaoa.qubo_to_ising(qubo.build_qubo(*_toy(), 1.0, 2, ["a", "b", "c"])[0])[0], 1, "x")
    with pytest.raises(ValueError, match="bound"):
        qaoa.sample_quantum_art(unbound, fake, 10, "x")


def test_quantum_art_needs_token_from_environment(monkeypatch):
    monkeypatch.delenv("QART_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="QART_API_KEY"):
        qaoa.quantum_art_backend("Montage-E")


class _CappingBackend(_FakeBackend):
    """Rejects the first submission like Quantum Art does for large circuits, then accepts."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def run(self, circuit, **kw):
        self.calls.append(kw["shots"])
        if len(self.calls) == 1:
            raise RuntimeError('POST https://qaas.quantum-art.tech/provider/jobs returned 400: {"detail":"This circuit '
                               'has too many two-qubit gates for 400 noisy shots. For this circuit, the maximum supported '
                               'shot count is 276. Reduce shots to 276 or fewer and submit again."}')
        return _FakeJob({"001001": 276})


def test_server_shot_cap_is_respected_and_recorded(tmp_path, monkeypatch):
    res = run_demo.run(SMALL, tmp_path)
    fake = _CappingBackend()
    monkeypatch.setattr(qaoa, "quantum_art_backend", lambda name: fake)
    df = run_demo.run_on_quantum_art(res, "Fake-QA", 1, 400, tmp_path, mixer="xy")
    assert fake.calls == [400, 276]
    assert df.loc[0, "shots"] == 276 and df.loc[0, "shots_requested"] == 400
    assert (tmp_path / "quantum_art" / "crop_plan_quantum_art_Fake-QA_xy_p1_fake-123_v1.csv").exists()
    assert qaoa.server_shot_limit("unrelated error") is None


class _FetchBackend(_FakeBackend):
    def status(self, job_id):
        return "DONE"

    def result(self, job_id, query_timeout=None):
        return _FakeJob({"001001": 150, "010001": 50}).result()

    def run(self, circuit, **kw):  # must not be called when fetching
        raise AssertionError("fetch must not resubmit")


def test_fetch_scores_an_existing_job_without_resubmitting(tmp_path, monkeypatch):
    res = run_demo.run({**SMALL, "mixers": []}, tmp_path)   # no QAOA tuning needed for scoring
    monkeypatch.setattr(qaoa, "quantum_art_backend", lambda name: _FetchBackend())
    df = run_demo.fetch_from_quantum_art(res, "Fake-QA", "job-xyz", tmp_path)
    assert df.loc[0, "job_id"] == "job-xyz" and df.loc[0, "shots"] == 200
    assert np.isclose(df.loc[0, "share_feasible"], 1.0)
    assert df.loc[0, "settings_source"].startswith("command_line")


class _ObjectConfig:
    max_shots = 300


class _V1Backend(_FakeBackend):
    def configuration(self):  # BackendV1 style: a method returning an object
        return _ObjectConfig()


class _NoLimitBackend(_FakeBackend):
    configuration = None


def test_shot_limit_is_read_from_every_backend_style():
    assert qaoa.backend_max_shots(_FakeBackend()) == 500
    assert qaoa.backend_max_shots(_V1Backend()) == 300
    assert qaoa.backend_max_shots(_NoLimitBackend()) is None


def test_runs_never_overwrite_each_other_and_fetch_uses_the_submission_record(tmp_path, monkeypatch):
    res = run_demo.run(SMALL, tmp_path)

    class _Job2(_FakeJob):
        def job_id(self):
            return "fake-456"

    class _Second(_FakeBackend):
        def run(self, circuit, **kw):
            return _Job2({"010001": 10})

    monkeypatch.setattr(qaoa, "quantum_art_backend", lambda name: _FakeBackend())
    run_demo.run_on_quantum_art(res, "Fake-QA", 1, 400, tmp_path, ideal_simulation=True)
    monkeypatch.setattr(qaoa, "quantum_art_backend", lambda name: _Second())
    run_demo.run_on_quantum_art(res, "Fake-QA", 1, 400, tmp_path, ideal_simulation=True)
    qa = tmp_path / "quantum_art"
    assert (qa / "crop_plan_quantum_art_Fake-QA_xy_p1_ideal_fake-123_v1.csv").exists()
    assert (qa / "crop_plan_quantum_art_Fake-QA_xy_p1_ideal_fake-456_v1.csv").exists()
    rec = json.loads((qa / "jobs" / "fake-123.json").read_text())
    assert rec["ideal_simulation"] is True and rec["mixer"] == "xy" and rec["layers_p"] == 1

    monkeypatch.setattr(qaoa, "quantum_art_backend", lambda name: _FetchBackend())
    df = run_demo.fetch_from_quantum_art(res, "Fake-QA", "fake-123", tmp_path)   # no flags: from the record
    assert bool(df.loc[0, "ideal_simulation"]) and df.loc[0, "settings_source"] == "submission_record"
    with pytest.raises(ValueError, match="different settings"):
        run_demo.fetch_from_quantum_art(res, "Fake-QA", "fake-123", tmp_path, ideal_simulation=False)


def test_bad_count_keys_are_refused_after_the_raw_counts_are_saved(tmp_path):
    res = run_demo.run({**SMALL, "mixers": []}, tmp_path)
    wide = {"job_id": "wide-1", "backend": "Fake-QA", "counts": {"0001001": 5}, "shots": 5}
    with pytest.raises(ValueError, match="bits"):
        run_demo.score_quantum_art(res, wide, "xy", 1, tmp_path)
    assert (tmp_path / "quantum_art" / "crop_plan_quantum_art_Fake-QA_xy_p1_wide-1_counts_v1.json").exists()
    states, _ = qaoa.counts_to_states({"0x9": 3, "00 1001": 1}, n_bits=6)
    assert states.tolist() == [9, 9]


def test_full_run_refuses_a_depth_it_does_not_build():
    with pytest.raises(SystemExit):
        run_demo.main(["--quantum-art", "Fake-QA", "--qa-layers", "4"])
