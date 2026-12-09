"""Tests for the forecast anchor (Issue #92)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from yield_forecast.train_forecast import (
    ANCHOR_MODES,
    ClimatologyBaseline,
    predict_model,
    target_anchor_mode,
)

ROOT = Path(__file__).resolve().parents[2]
with open(ROOT / "yield_forecast" / "models" / "model_config.json", encoding="utf-8") as _f:
    CONFIG = json.load(_f)
RESULTS = ROOT / "yield_forecast" / "results"


def _cfg(mode):
    cfg = json.loads(json.dumps(CONFIG))
    cfg["target_anchor"] = {"mode": mode}
    return cfg


def _frames(offset=400.0, n_districts=12):
    """Training year with every anomaly shifted by `offset` and no weather signal."""
    rng = np.random.default_rng(0)
    rows = []
    for d in range(n_districts):
        for crop in ("rice", "maize"):
            rows.append({"district_code": d, "crop": crop, "climate_zone": f"Z{d % 3}",
                         "w1": rng.normal(), "y": offset + rng.normal(0, 50)})
    tr = pd.DataFrame(rows)
    te = tr.copy()
    te["w1"] = rng.normal(size=len(te))
    return tr, te


def test_committed_config_uses_zero_anchor():
    assert target_anchor_mode(CONFIG) == "zero"


def test_missing_anchor_key_defaults_to_zero():
    assert target_anchor_mode({}) == "zero"
    assert ClimatologyBaseline().anchor == "zero"


def test_unknown_anchor_mode_is_rejected():
    with pytest.raises(ValueError, match="target_anchor.mode"):
        target_anchor_mode(_cfg("median"))
    assert set(ANCHOR_MODES) == {"training_mean", "zero"}


def test_climatology_predicts_zero_or_training_mean():
    tr, te = _frames()
    zero = ClimatologyBaseline("zero").fit(tr, "y").predict(te)
    old = ClimatologyBaseline("training_mean").fit(tr, "y").predict(te)
    assert np.allclose(zero, 0.0)
    assert np.allclose(old, te["crop"].map(tr.groupby("crop")["y"].mean()))


@pytest.mark.parametrize("model", ["Ridge", "RandomForest", "XGBoost", "CatBoost"])
def test_zero_anchor_does_not_carry_the_training_years_departure(model):
    """A good training year (+400 for every row) must not become the forecast for the next year."""
    tr, te = _frames(offset=400.0)
    ones_tr, ones_te = np.ones(len(tr)), np.ones(len(te))
    old, _ = predict_model(model, tr, te, ["w1"], _cfg("training_mean"), "y", ones_tr, ones_te)
    new, _ = predict_model(model, tr, te, ["w1"], _cfg("zero"), "y", ones_tr, ones_te)
    assert abs(np.mean(old) - 400.0) < 100.0   # old design forecasts the training year's departure
    assert abs(np.mean(new)) < 50.0            # zero anchor forecasts the normal


def test_committed_predictions_use_zero_climatology():
    preds = pd.read_csv(RESULTS / "predictions_forward_chaining_v1.csv")
    clim = preds[preds["model"] == "Climatology"]
    assert np.allclose(clim["predicted_yield_anomaly"], 0.0)
    # The previous design is kept for comparison.
    old = pd.read_csv(RESULTS / "experiments" / "training_mean_anchor_v1" / "predictions_forward_chaining_v1.csv")
    assert not np.allclose(old.loc[old["model"] == "Climatology", "predicted_yield_anomaly"], 0.0)


def test_anchored_target_is_the_residual_reference():
    from yield_forecast.train_forecast import anchored_target

    tr, te = _frames(offset=400.0)
    raw = anchored_target(tr, te, "y", "training_mean")
    np.testing.assert_allclose(raw, te["y"].values)          # old design: residuals vs the raw anomaly
    zero = anchored_target(tr, te, "y", "zero")
    expected = te["y"].values - te["crop"].map(tr.groupby("crop")["y"].mean()).values
    np.testing.assert_allclose(zero, expected)               # zero anchor: vs the anchored target


def test_anchored_target_is_used_for_feature_selection():
    from yield_forecast.train_forecast import select_features_in_fold

    # w_crop only tracks the crop means (removed under the zero anchor); w_dev tracks within-crop deviations.
    rng = np.random.default_rng(1)
    rows = []
    for d in range(20):
        for crop, mean in (("rice", -500.0), ("maize", 500.0)):
            dev = rng.normal(0, 50)
            rows.append({"crop": crop, "y": mean + dev, "w_crop": mean + rng.normal(0, 1), "w_dev": dev + rng.normal(0, 5)})
    df = pd.DataFrame(rows)
    old = select_features_in_fold(df, ["w_crop", "w_dev"], "y", max_features=1, anchor="training_mean")
    new = select_features_in_fold(df, ["w_crop", "w_dev"], "y", max_features=1, anchor="zero")
    assert old == ["w_crop"] and new == ["w_dev"]


def test_anchor_config_validation():
    assert target_anchor_mode({"target_anchor": None}) == "zero"
    with pytest.raises(ValueError, match="target_anchor must be an object"):
        target_anchor_mode({"target_anchor": "zero"})
    with pytest.raises(ValueError, match="anchor must be one of"):
        ClimatologyBaseline("Zero")


@pytest.mark.parametrize("module", ["experiment_lodo", "experiment_scaled_shrinkage", "experiment_calibrated_intervals"])
def test_experiments_honour_the_anchor_override(module, tmp_path):
    """Run each experiment on synthetic data under both anchors and check what Climatology predicts."""
    import importlib

    from yield_forecast.tests.test_multi_year import light_config, make_dataset

    mod = importlib.import_module(f"yield_forecast.{module}")
    data = tmp_path / "data.csv"
    make_dataset(range(2012, 2020), seed=11).to_csv(data, index=False)
    cfg = light_config(tmp_path, {"method": "forward_chaining", "mode": "fixed_origin",
                                  "train_end_year": 2016, "min_training_rows": 8})

    def climatology_preds(anchor):
        if module == "experiment_scaled_shrinkage":
            out = mod.run(str(data), cfg, str(tmp_path), target_anchor=anchor)
        else:
            out = mod.run(str(data), cfg, target_anchor=anchor)
        rows = out[0] if isinstance(out, tuple) else out
        return rows.loc[rows["model"] == "Climatology", "pred"].to_numpy()

    assert np.allclose(climatology_preds("zero"), 0.0)
    assert not np.allclose(climatology_preds("training_mean"), 0.0)


def test_five_year_experiment_accepts_the_anchor_override():
    import inspect

    import yield_forecast.experiment_five_year_loyo as mod

    assert "target_anchor" in inspect.signature(mod.run).parameters
