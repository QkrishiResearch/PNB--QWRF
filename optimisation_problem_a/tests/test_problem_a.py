"""Problem A (Issue #77) tests: hand-checked fixture, brute force, Ising equality, groups, config."""
import json

import numpy as np
import pandas as pd
import pytest

from optimisation_problem_a import groups as G
from optimisation_problem_a import ising, qubo
from optimisation_problem_a.run_problem_a import RESULTS, run

TEST_KEY = "problem-a-test-key-0123456789"


def tiny(beta=0.1, gamma=0.0, lam=0.0):
    """Three groups, hand-checkable.

    a = 100, 60, 50 (Rs); c = 4, 3, 2 h; groups 0 and 1 share branch b1; K = 5, K_max = 6 h;
    branch cap 4.5 h; circles: 0, 1 in X (T = 3 h), 2 in Y (T = 2 h).
    Branch hours: b1 = 4 (g0) + 1 (g1); b2 = 2 (g1); b3 = 2 (g2).
    """
    B = np.array([[4.0, 1.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]])
    O = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], float)
    return qubo.Instance(["g0", "g1", "g2"], np.array([100.0, 60.0, 50.0]), np.array([4.0, 3.0, 2.0]), O,
                         ["X", "X", "Y"], {"X": 3.0, "Y": 2.0}, 5.0, 6.0, B, ["b1", "b2", "b3"], 4.5, beta, gamma, lam)


def test_tiny_instance_brute_force_matches_hand_solution():
    inst = tiny()
    bf = qubo.brute_force(inst)
    # By hand: {0,1} needs 7 h > K_max and 5 h on b1 > cap; {0,1,2} needs 9 h. Feasible values:
    # {0}=100, {1}=60, {2}=50, {0,2}=150, {1,2}=110, {}=0. Best is {0,2}.
    assert bf["best_index"] == 0b101 and bf["best_f"] == pytest.approx(150.0)
    assert bf["n_feasible"] == 6
    ev = qubo.evaluate(inst, [1, 1, 0])
    assert not ev["feasible"][0] and not ev["ok_branch"][0] and not ev["ok_total"][0]
    # The overlap is charged at beta x max(a) = 10 per overlapping pair.
    assert qubo.evaluate(inst, [1, 1, 0])["f"][0] == pytest.approx(150.0)


def test_tiny_instance_qubo_energy_matches_hand_values():
    inst = tiny(beta=0.1, gamma=0.5, lam=1.0)
    terms = qubo.qubo_terms(inst)
    # b = (1, .6, .5), k = (.8, .6, .4), t_X = .6, t_Y = .4
    # x = (1,0,1): -1.5 + 0.5 * (.2^2 + 0) + (1.2 - 1)^2 = -1.44
    # x = (1,1,0): -1.6 + 0.1 + 0.5 * (.8^2 + .4^2) + (1.4 - 1)^2 = -0.94
    assert qubo.energy(terms, [1, 0, 1])[0] == pytest.approx(-1.44)
    assert qubo.energy(terms, [1, 1, 0])[0] == pytest.approx(-0.94)
    assert qubo.energy(terms, [0, 0, 0])[0] == pytest.approx(0.5 * (0.36 + 0.16) + 1.0)


def test_qubo_terms_equal_the_definition_on_random_instances():
    rng = np.random.default_rng(1)
    for _ in range(5):
        n = 7
        O = (rng.random((n, n)) < 0.3).astype(float)
        O = np.triu(O, 1); O = O + O.T
        circles = list(rng.choice(["A", "B", "C"], n))
        inst = qubo.Instance([f"g{i}" for i in range(n)], rng.random(n) * 1e5, rng.integers(1, 9, n).astype(float), O,
                             circles, {m: float(rng.random() * 10) for m in set(circles)}, 12.0, 15.0,
                             rng.random((4, n)), list("wxyz"), 6.0, 0.2, 0.7, 3.0)
        X = qubo.bitstrings(n)
        e = qubo.energy(qubo.qubo_terms(inst), X)
        d = np.array([qubo.energy_direct(inst, x) for x in X])
        assert np.allclose(e, d, atol=1e-10)


def test_ising_energy_equals_qubo_energy_on_random_bitstrings():
    rng = np.random.default_rng(2)
    n = 12
    lin = rng.normal(size=n)
    quad = np.triu(rng.normal(size=(n, n)), 1)
    const = 3.7
    h, J, off = ising.qubo_to_ising(lin, quad, const)
    X = rng.integers(0, 2, size=(5000, n))
    assert np.allclose(qubo.energy((lin, quad, const), X), ising.ising_energy(h, J, off, ising.spins(X)), atol=1e-10)
    with pytest.raises(ValueError):
        ising.qubo_to_ising(lin, quad + np.tril(np.ones((n, n)), -1), const)


def test_ising_spin_convention():
    # x_i = 1 maps to z_i = -1 (Qiskit: bit 1 is the -1 eigenstate of Z).
    assert ising.spins([[0, 1]]).tolist() == [[1, -1]]
    h, J, off = ising.qubo_to_ising(np.array([2.0]), np.zeros((1, 1)), 0.0)
    assert ising.ising_energy(h, J, off, [[-1]])[0] == pytest.approx(2.0)
    assert ising.ising_energy(h, J, off, [[1]])[0] == pytest.approx(0.0)


def test_groups_follow_the_benefit_formula():
    cfg = G.load_config()
    scen = pd.DataFrame({"scenario_id": ["W1__C3_PAYOUT_AS_COVERED", "W1__C3_CLAIM_EXCLUDED"], "weather_scenario_id": ["W1", "W1"],
                         "insurance_scenario_id": ["C3_PAYOUT_AS_COVERED", "C3_CLAIM_EXCLUDED"], "weight": [0.5, 0.5]})
    acc = pd.DataFrame({
        "snapshot_year": 2019, "district_code": [1, 1, 1, 2], "district_name": ["D1", "D1", "D1", "D2"], "zone": "Z",
        "circle": ["C", "C", "C", "C2"], "branch": ["b1", "b2", "b1", "b9"], "agri_sector": "Crop Production", "crop": "rice",
        "balance": [100.0, 300.0, 50.0, 80.0], "insurance_status": ["uninsured", "uninsured", "expiring_within_30_days", "insured_active"],
        "p_m6": [0.2, 0.4, 0.5, 0.9], "p_s__W1": [0.2, 0.4, 0.5, 0.9]})
    g, u, bh = G.build_groups(acc, scen, cfg)
    assert len(g) == 2  # the insured_active account has no coverage gap
    unins = g[g["insurance_status"] == "uninsured"].iloc[0]
    # P = balance-weighted p = (100 x .2 + 300 x .4) / 400 = .35; U = 400 x .35 = 140 in both scenarios
    assert unins["weighted_shortfall"] == pytest.approx(140.0)
    assert unins["benefit_a_g"] == pytest.approx(cfg["alpha"]["value"] * 140.0)
    exp = g[g["insurance_status"] == "expiring_within_30_days"].iloc[0]
    rho = cfg["rho"]["value"]
    assert exp["weighted_shortfall"] == pytest.approx(0.5 * 50 * 0.5 * (1 - rho) + 0.5 * 50 * 0.5)
    assert (u.loc[u["group_id"] == unins["group_id"], "kappa_gs"] == 0).all()
    assert bh.groupby("group_id")["hours"].sum().to_dict() == {unins["group_id"]: 4.0, exp["group_id"]: 2.0}


def test_config_is_labelled_synthetic_and_validated(tmp_path):
    cfg = json.loads(G.CONFIG.read_text())
    assert cfg["provenance"] == "synthetic_assumption"
    for bad in ({"rho": {"value": 1.0, "provenance": "synthetic_assumption"}},
                {"alpha": {"value": 0.3, "provenance": "estimated"}}):
        p = tmp_path / "c.json"
        p.write_text(json.dumps({**cfg, **bad}))
        with pytest.raises(ValueError):
            G.load_config(p)


def test_instance_ladder_takes_highest_exposure_groups():
    g = pd.DataFrame({"group_id": ["G0", "G1", "G2"], "exposure": [5.0, 9.0, 9.0]})
    assert G.select_instance(g, 2)["group_id"].tolist() == ["G1", "G2"]
    with pytest.raises(ValueError):
        G.select_instance(g, 4)


def test_missing_c5_probability_is_not_filled(monkeypatch):
    monkeypatch.setenv("QWRF_PSEUDONYM_KEY", TEST_KEY)
    c5 = pd.read_csv(G.C5_ACCOUNTS)
    c5.loc[0, "p_s__C2_DRY_KHARIF"] = np.nan
    with pytest.raises(ValueError, match="nothing is filled"):
        G.load_accounts(G.ROOT, 2019, c5=c5)


def test_pipeline_reproduces_the_committed_results(monkeypatch, tmp_path):
    monkeypatch.setenv("QWRF_PSEUDONYM_KEY", TEST_KEY)
    res = run(tmp_path)
    assert res["checks"]["passed"].all()
    for name in ["problem_a_groups_v1.csv", "problem_a_branch_hours_v1.csv", "problem_a_shortfall_by_scenario_v1.csv", "problem_a_penalty_sweep_v1.csv",
                 "problem_a_validation_checks_v1.csv"]:
        pd.testing.assert_frame_equal(pd.read_csv(tmp_path / name), pd.read_csv(RESULTS / name), check_exact=False, rtol=1e-9)
    assert json.loads((tmp_path / "problem_a_qubo_instance_v1.json").read_text()) == json.loads((RESULTS / "problem_a_qubo_instance_v1.json").read_text())
    # Aggregates only: no account reference or account number in any output.
    for f in tmp_path.iterdir():
        text = f.read_text()
        assert "account_ref" not in text and "account number" not in text


def test_instance_from_committed_results_equals_the_pipeline_instance(monkeypatch, tmp_path):
    from optimisation_problem_a.qubo import instance_hash, make_instance
    cfg = G.load_config()
    groups, bh, _ = G.load_results(RESULTS)
    inst = make_instance(G.select_instance(groups, cfg["penalty_sweep"]["instance_size"]), bh, cfg)
    assert instance_hash(inst) == json.loads((RESULTS / "problem_a_qubo_instance_v1.json").read_text())["instance_hash"]
