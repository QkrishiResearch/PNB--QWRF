"""Tests for the weather-scenario variant of the crop-plan QAOA demonstration."""
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("qiskit")
pytest.importorskip("qiskit_aer")

from crop_plan import qaoa  # noqa: E402
from crop_plan import run_demo as base  # noqa: E402
from crop_plan_weather import run_demo, scenarios, single_crop  # noqa: E402

SMALL = {**run_demo.DEFAULTS, "n_crops": 3, "n_blocks": 2, "layers": [1], "grid": 3, "maxiter": 30,
         "shots": 200, "weather_weight_sweep": [0.0, 1.0], "k_sweep": [10]}
CROPS = ["groundnut", "chickpea", "pigeonpea", "cotton", "rice"]


def test_cyclone_is_excluded_and_weights_renormalised():
    used, excluded = scenarios.load_scenarios()
    assert "C2_CYCLONE" in excluded["scenario_id"].tolist()
    assert "C2_CYCLONE" not in used["scenario_id"].tolist()
    assert np.isclose(used["weight_used"].sum(), 1.0)


def test_weather_is_one_row_per_district_year_and_rejects_duplicates(tmp_path):
    w = scenarios.load_weather()
    assert not w.index.duplicated().any() and not w.isna().any().any()
    raw = pd.read_csv(scenarios.WEATHER_FEATURES)
    raw = raw[raw["is_validation_year"].astype(bool)]
    path = tmp_path / "dup.csv"
    pd.concat([raw, raw.head(1)]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="unique"):
        scenarios.load_weather(path)


def test_too_few_analogues_stops_instead_of_filling():
    with pytest.raises(ValueError, match="nothing is filled"):
        scenarios.analogue_impacts(CROPS, k=6, min_n=5)


def test_downside_matrix_is_weighted_mean_square_of_plan_shortfall():
    rng = np.random.default_rng(0)
    D, w, x = rng.random((5, 4)), rng.dirichlet(np.ones(5)), rng.dirichlet(np.ones(4))
    M = scenarios.downside_matrix(D, w)
    assert np.isclose(x @ M @ x, np.sum(w * scenarios.plan_scenario_downside(x, D) ** 2))


def test_analogue_impacts_are_observed_means_and_downside_one_sided():
    imp = scenarios.analogue_impacts(CROPS, k=10)
    t = imp["table"]
    assert (t["downside"] >= 0).all()
    assert np.allclose(t["downside"], np.maximum(0, 1 - t["relative_yield"]))
    # Recompute one cell by hand from the listed analogues.
    panel = scenarios.relative_yield_panel(CROPS)
    a = imp["analogues"][imp["analogues"]["scenario_id"] == "C2_DRY_KHARIF"]
    manual = panel.reindex(pd.MultiIndex.from_frame(a[["district_code", "year"]]))["groundnut"].dropna().mean()
    cell = t[(t["scenario_id"] == "C2_DRY_KHARIF") & (t["crop"] == "groundnut")]["relative_yield"].iloc[0]
    assert np.isclose(manual, cell)


def test_season_performance_evaluates_each_plan_in_each_scenario():
    imp = scenarios.analogue_impacts(CROPS, k=10)
    cur = np.array([0.7, 0.1, 0.1, 0.05, 0.05])
    alt = np.array([0.75, 0, 0, 0, 0.25])
    s = scenarios.season_performance({"current_mix": cur, "alt": alt}, CROPS, imp)
    assert len(s) == 2 * len(imp["scenario_ids"])
    t = imp["table"]
    dry = t[t["scenario_id"] == "C2_DRY_KHARIF"].set_index("crop").loc[CROPS]
    row = s[(s["plan"] == "alt") & (s["scenario_id"] == "C2_DRY_KHARIF")].iloc[0]
    assert np.isclose(row["plan_relative_yield"], alt @ dry["relative_yield"].to_numpy())
    assert np.isclose(row["plan_shortfall"], alt @ dry["downside"].to_numpy())
    assert np.isclose(row["shortfall_change_vs_current"], row["plan_shortfall"] - cur @ dry["downside"].to_numpy())
    assert np.allclose(s[s["plan"] == "current_mix"]["shortfall_change_vs_current"], 0)
    assert (s["distinct_analogue_years"] >= 1).all()


def test_season_performance_needs_the_current_mix():
    imp = scenarios.analogue_impacts(CROPS, k=10)
    with pytest.raises(KeyError):
        scenarios.season_performance({"alt": np.ones(5) / 5}, CROPS, imp)


def test_single_crop_rule_gives_all_part_or_no_land():
    assert single_crop.blocks_for(0.80, 0.10) == 4
    assert single_crop.blocks_for(0.79, 0.05) == 2
    assert single_crop.blocks_for(0.90, 0.12) == 2
    assert single_crop.blocks_for(0.60, 0.16) == 1
    assert single_crop.blocks_for(0.40, 0.50) == 1
    assert single_crop.blocks_for(0.39, 0.00) == 0
    assert single_crop.blocks_for(0.95, None) == 0      # too few analogues: nothing filled


def test_weather_weight_zero_reproduces_crop_plan(tmp_path):
    w0 = run_demo.run({**run_demo.DEFAULTS, "weather_weight": 0.0, "mixers": [], "k_sweep": [10]}, tmp_path / "w")
    ref = base.run({**base.DEFAULTS, "mixers": []}, tmp_path / "b")
    assert np.array_equal(w0["exact_counts"], ref["exact_counts"])
    assert np.allclose(w0["energies"], ref["energies"])


def test_small_pipeline_end_to_end(tmp_path):
    res = run_demo.run(SMALL, tmp_path)
    assert res["checks"]["passed"].all()
    q = res["qaoa"].set_index("mixer")
    assert q.loc["xy", "prob_feasible"] > 0.999
    assert q.loc["xy", "prob_optimal"] > q.loc["xy", "random_guess_prob_optimal"]
    for f in ("crop_plan_weather_candidates_v1.csv", "crop_plan_weather_qaoa_results_v1.csv",
              "crop_plan_weather_sensitivity_v1.csv", "crop_plan_weather_scenario_yields_v1.csv",
              "crop_plan_weather_season_performance_v1.csv", "crop_plan_weather_single_crop_v1.csv"):
        assert (pd.read_csv(tmp_path / f)["label"] == run_demo.LABEL).all()
    forced = pd.read_csv(tmp_path / "crop_plan_weather_forced_scenario_diagnostic_v1.csv")
    assert forced["label"].str.startswith("DIAGNOSTIC ONLY").all()
    assert sorted(forced["forced_scenario"]) == sorted(res["impacts"]["scenario_ids"])
    inst = json.loads((tmp_path / "crop_plan_weather_instance_v1.json").read_text())
    assert inst["n_qubits"] == 6 and "QART" not in json.dumps(inst)


class _FakeJob:
    def job_id(self):
        return "fake-w1"

    def result(self):
        class R:
            def get_counts(self_inner):
                return {"001001": 300, "010001": 100, "111111": 100}
        return R()


class _FakeBackend:
    name = "Fake-QA"
    num_qubits = 6

    @property
    def configuration(self):
        return {"max_shots": 500, "num_qubits": 6}

    def run(self, circuit, **kw):
        self.kw = kw
        return _FakeJob()


def test_quantum_art_files_use_this_variants_names_and_label(tmp_path, monkeypatch):
    res = run_demo.run(SMALL, tmp_path)
    fake = _FakeBackend()
    monkeypatch.setattr(qaoa, "quantum_art_backend", lambda name: fake)
    df = run_demo.run_on_quantum_art(res, "Fake-QA", 1, 400, tmp_path)
    assert fake.kw["label"].startswith("qwrf-crop-plan-weather")
    assert df.loc[0, "label"] == run_demo.LABEL and np.isclose(df.loc[0, "share_feasible"], 0.8)
    qa = tmp_path / "quantum_art"
    assert (qa / "crop_plan_weather_quantum_art_Fake-QA_xy_p1_fake-w1_v1.csv").exists()
    assert (qa / "crop_plan_weather_quantum_art_Fake-QA_xy_p1_fake-w1_counts_v1.json").exists()
    assert not list(qa.glob("crop_plan_quantum_art_*"))
    assert json.loads((qa / "jobs" / "fake-w1.json").read_text())["mixer"] == "xy"


class _FetchBackend(_FakeBackend):
    def status(self, job_id):
        return "DONE"

    def result(self, job_id, query_timeout=None):
        return _FakeJob().result()

    def run(self, circuit, **kw):
        raise AssertionError("fetch must not resubmit")


def test_fetch_uses_the_submission_record_and_refuses_contradictions(tmp_path, monkeypatch):
    res = run_demo.run(SMALL, tmp_path)
    monkeypatch.setattr(qaoa, "quantum_art_backend", lambda name: _FakeBackend())
    run_demo.run_on_quantum_art(res, "Fake-QA", 1, 400, tmp_path, ideal=True)
    monkeypatch.setattr(qaoa, "quantum_art_backend", lambda name: _FetchBackend())
    df = run_demo.fetch_from_quantum_art(res, "Fake-QA", "fake-w1", tmp_path)
    assert bool(df.loc[0, "ideal_simulation"]) and df.loc[0, "settings_source"] == "submission_record"
    with pytest.raises(ValueError, match="different settings"):
        run_demo.fetch_from_quantum_art(res, "Fake-QA", "fake-w1", tmp_path, ideal=False)


def test_full_run_refuses_a_depth_it_does_not_build():
    with pytest.raises(SystemExit):
        run_demo.main(["--quantum-art", "Fake-QA", "--qa-layers", "4"])
