"""The assistant's predictor: CV+ intervals per family, P(in range), and the
deployed model saved in models/assistant/."""
import joblib
import numpy as np
import pytest

from boiling_point.assistant import deployed, predictor


@pytest.fixture(scope="module")
def model():
    return deployed.load()


def synthetic(n=3000, k=3, scale=10.0, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(0, scale, n), rng.integers(0, k, n)


def test_probability_over_the_90_percent_interval_is_close_to_0_9():
    res, fold = synthetic()
    fams = np.array(["a"] * len(res))
    fold_preds = np.full((3, 1), 100.0)
    lo, hi = predictor.interval(fold_preds, ["a"], np.abs(res), fold, fams)
    samples = predictor.predictive_samples(fold_preds, ["a"], res, fold, fams)
    p = predictor.prob_in_range(samples, lo[0], hi[0])[0]
    assert abs(p - 0.9) < 0.02
    assert hi[0] - lo[0] == pytest.approx(2 * 1.645 * 10, rel=0.1)


def test_probability_is_monotone_in_the_window():
    res, fold = synthetic()
    fams = np.array(["a"] * len(res))
    samples = predictor.predictive_samples(np.array([[90.0], [100.0], [110.0]]), ["a"], res, fold, fams)
    ps = [predictor.prob_in_range(samples, 100 - w, 100 + w)[0] for w in (0, 5, 10, 20, 40, 80)]
    assert ps == sorted(ps) and ps[-1] == 1.0


def test_each_family_is_calibrated_on_its_own_residuals():
    narrow, fold_a = synthetic(scale=5.0, seed=1)
    wide, fold_b = synthetic(scale=30.0, seed=2)
    res = np.concatenate([narrow, wide])
    fold = np.concatenate([fold_a, fold_b])
    fams = np.array(["a"] * len(narrow) + ["b"] * len(wide))
    lo, hi = predictor.interval(np.full((3, 2), 100.0), ["a", "b"], np.abs(res), fold, fams)
    assert (hi - lo)[1] > 4 * (hi - lo)[0]
    pooled_lo, pooled_hi = predictor.interval(np.full((3, 2), 100.0), ["a", "b"], np.abs(res), fold, fams,
                                              mondrian=False)
    assert pooled_hi[0] - pooled_lo[0] == pooled_hi[1] - pooled_lo[1]


def test_a_family_too_small_for_its_own_interval_uses_every_residual():
    res, fold = synthetic(n=500)
    fams = np.array(["a"] * 495 + ["rare"] * 5)
    lo, hi = predictor.interval(np.full((3, 1), 0.0), ["rare"], np.abs(res), fold, fams)
    pooled = predictor.interval(np.full((3, 1), 0.0), ["rare"], np.abs(res), fold, fams, mondrian=False)
    assert np.isfinite(lo).all() and (lo, hi) == pooled


def test_saved_then_loaded_model_predicts_identically(model, tmp_path):
    joblib.dump(model.predictor.model, tmp_path / "m.joblib")
    reloaded = predictor.Predictor(joblib.load(tmp_path / "m.joblib"), model.predictor.recipe,
                                   model.training["family"], model.training["boiling_point_kelvin"])
    smiles = ["CCO", "CCCCCCCCN", "C=CCCCC", "CC(C)CC(C)(C)C"]
    a, b = model.predictor.predict_smiles(smiles), reloaded.predict_smiles(smiles)
    assert np.array_equal(a.estimate, b.estimate) and np.array_equal(a.lower, b.lower)


def test_deployed_predictions_are_sensible(model):
    train = model.training
    hexanol = train.loc[train["cmpdname"] == "1-Hexanol", "boiling_point_kelvin"].iloc[0]
    p = model.predictor.predict_smiles(["CCCCCCO"])
    assert p.lower[0] <= p.estimate[0] <= p.upper[0]
    assert abs(p.estimate[0] - hexanol) < 10                 # a training compound: in-sample, so close
    assert model.config["recipe"] == "ensemble" and model.config["similarity_threshold"] == 0.4


def test_models_disagree_rule_reports_the_interval_midpoint(model, monkeypatch):
    p = model.predictor.predict_smiles(["CCCCCCO"])
    monkeypatch.setattr(predictor.modelling, "predict", lambda *a, **k: p.upper + 50)
    q = model.predictor.predict_smiles(["CCCCCCO"])
    assert q.models_disagree[0] and q.estimate[0] == pytest.approx((q.lower[0] + q.upper[0]) / 2)
    assert q.model_estimate[0] == pytest.approx(p.upper[0] + 50)


def test_probability_is_withheld_for_ranges_the_check_did_not_pass(model):
    p = model.predictor.predict_smiles(["CCCCCCO"])
    pr = model.predictor
    old = pr.min_p_width
    try:
        pr.min_p_width = 40.0
        assert pr.prob(p, 420, 440) is None and pr.prob(p, 410, 450) is not None
        pr.min_p_width = None
        assert pr.prob(p, 0, 2000) is None
    finally:
        pr.min_p_width = old
