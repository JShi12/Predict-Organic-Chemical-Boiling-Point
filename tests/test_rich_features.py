import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold

from boiling_point.descriptors import (
    CURATED_COLUMNS, LOG_COLUMNS, DropCorrelated, curated_descriptors, log_size_shape,
)
from boiling_point.families import assign_family, merge_rare_families
from boiling_point.validation import (
    fit_final_model, fold_metrics, outer_splits, run_outer_fold, stratification_labels,
)


# --- descriptors ---

def test_wiener_index_is_smaller_for_the_branched_isomer():
    d = curated_descriptors(["CCCC", "CC(C)C"])  # n-butane, isobutane

    assert d["WienerIndex"].tolist() == [10.0, 9.0]


def test_element_counts_and_unsaturation_counts():
    d = curated_descriptors(["ClC(Cl)(Cl)Cl", "C=CC#C"]).iloc
    assert d[0]["n_Cl"] == 4 and d[0]["n_C"] == 1
    assert d[1]["n_double_CC"] == 1 and d[1]["n_triple_CC"] == 1


def test_kappa3_is_zero_for_molecules_too_small_to_define_it():
    d = curated_descriptors(["CO", "C=C", "CN", "CCCC"])

    assert d["Kappa3"].tolist()[:3] == [0.0, 0.0, 0.0]   # RDKit alone gives -27, -6, -27
    assert d["Kappa3"].iloc[3] > 0
    assert not log_size_shape(d).isna().any().any()


def test_curated_descriptors_have_every_column_and_no_nans():
    d = curated_descriptors(["CCO", "CCN(C)C", "CCCCCCCC", "OCCOCCO"])

    assert list(d.columns) == CURATED_COLUMNS
    assert not d.isna().any().any()


def test_log_size_shape_compresses_only_size_and_shape_columns():
    d = curated_descriptors(["CCCC", "C" * 40])
    logged = log_size_shape(d)

    assert "log_WienerIndex" in logged and "WienerIndex" not in logged
    np.testing.assert_allclose(logged["log_WienerIndex"], np.log1p(d["WienerIndex"]))
    assert "BalabanJ" in logged and "BalabanJ" not in LOG_COLUMNS
    pd.testing.assert_series_equal(logged["TPSA"], d["TPSA"])
    # The 40-carbon chain is ~1,000x the butane's Wiener index but only ~7 log units apart
    assert d["WienerIndex"].iloc[1] / d["WienerIndex"].iloc[0] > 1000
    assert logged["log_WienerIndex"].iloc[1] - logged["log_WienerIndex"].iloc[0] < 8


def test_drop_correlated_keeps_one_of_each_near_duplicate_pair():
    rng = np.random.default_rng(0)
    a = rng.normal(size=200)
    X = np.c_[a, 2 * a + 0.001 * rng.normal(size=200), rng.normal(size=200)]

    kept = DropCorrelated(0.95).fit(X).keep_

    assert kept.tolist() == [0, 2]
    assert DropCorrelated().fit(X[:, :1]).transform(X[:, :1]).shape == (200, 1)


# --- families ---

@pytest.mark.parametrize("smiles, family", [
    ("CCO", "alcohol/phenol"),
    ("CC(=O)O", "carboxylic acid"),          # acid outranks the OH it contains
    ("CCOC(C)=O", "ester"),
    ("CCCCCC", "alkane"),
    ("CCN", "amine"),
    ("C=CC", "alkene/alkyne"),
    ("OCCOCCO", "alcohol/phenol"),           # glycol ether: OH outranks ether
    ("B(CC)(CC)CC", "other"),
])
def test_assign_family(smiles, family):
    assert assign_family(smiles) == family


def test_merge_rare_families_and_stratification_labels():
    fams = pd.Series(["a"] * 30 + ["b"] * 10 + ["c"] * 3)

    assert merge_rare_families(fams, min_count=25).value_counts().to_dict() == {"a": 30, "other": 13}
    labels = stratification_labels(fams, n_splits=5)
    assert set(labels) == {"a", "b"}  # 'c' (3 < 5 folds) is split with the largest family


# --- validation ---

def _synthetic(n=150, seed=0):
    rng = np.random.default_rng(seed)
    families = np.array(["x"] * (n // 2) + ["y"] * (n - n // 2))
    X = rng.uniform(0, 5, size=(n, 3))
    y = 300 + 20 * X[:, 0] + 30 * (families == "y") + rng.normal(scale=2, size=n)
    return X, y, families


def test_outer_splits_predict_every_row_once_per_repeat_with_family_balance():
    _, _, families = _synthetic()
    splits = outer_splits(families, n_splits=5, n_repeats=2)

    for repeat in (0, 1):
        tested = np.concatenate([te for r, _, _, te in splits if r == repeat])
        assert sorted(tested) == list(range(len(families)))
    for _, _, _, te in splits:
        assert abs((families[te] == "x").mean() - 0.5) < 0.05


def test_run_outer_fold_never_tunes_on_outer_test_rows(monkeypatch):
    import boiling_point.validation as v
    X, y, families = _synthetic()
    _, _, train_idx, test_idx = outer_splits(families, n_splits=5, n_repeats=1)[0]
    seen_sizes = []
    original = v._tune

    def spy(model, X_fit, y_fit, strat, n_inner, n_iter, random_state, **kwargs):
        seen_sizes.append(len(X_fit))
        return original(model, X_fit, y_fit, strat, n_inner, n_iter, random_state, **kwargs)

    monkeypatch.setattr(v, "_tune", spy)
    preds, rows = run_outer_fold(X, y, families, families, train_idx, test_idx, "toy", 0, 0,
                                 n_inner=2, n_iter=2)

    assert max(seen_sizes) == len(train_idx)
    assert set(preds["row"]) == set(test_idx)
    assert set(preds["model"]) == {"ridge", "xgboost", "mlp", "ensemble"}
    ens = preds[preds["model"] == "ensemble"].set_index("row")["y_pred"]
    members = preds[preds["model"] != "ensemble"].groupby("row")["y_pred"].mean()
    np.testing.assert_allclose(ens.sort_index(), members.sort_index())


def test_grouped_inner_folds_never_split_a_group(monkeypatch):
    import boiling_point.validation as v
    X, y, families = _synthetic()
    groups = np.arange(len(y)) // 3          # e.g. three stereoisomers per structure
    _, _, train_idx, test_idx = outer_splits(families, n_splits=5, n_repeats=1)[0]
    seen = []
    original = v._inner_cv

    def spy(strat, n_splits, random_state, groups=None):
        folds = original(strat, n_splits, random_state, groups)
        seen.append((groups, folds))
        return folds

    monkeypatch.setattr(v, "_inner_cv", spy)
    run_outer_fold(X, y, families, families, train_idx, test_idx, "toy", 0, 0, n_inner=3, n_iter=2, groups=groups)
    fit_final_model("xgboost", X, y, families, n_inner=3, n_iter=2, groups=groups)

    assert len(seen) == 4                      # three models in the fold, one final model
    for g, folds in seen[:3]:
        np.testing.assert_array_equal(g, groups[train_idx])   # the training rows' groups, in order
    for g, folds in seen:
        for tr, te in folds:
            assert not set(g[tr]) & set(g[te])


def test_inner_folds_stay_ungrouped_without_groups():
    from boiling_point.validation import _inner_cv
    strat = np.array(["x", "y"] * 30)
    folds = _inner_cv(strat, 3, 0)
    expected = StratifiedKFold(3, shuffle=True, random_state=0).split(np.zeros(60), strat)
    for (tr, te), (tr2, te2) in zip(folds, expected):
        np.testing.assert_array_equal(te, te2)


def test_per_family_models_only_for_large_families_and_reproducible():
    X, y, families = _synthetic()
    _, _, train_idx, test_idx = outer_splits(families, n_splits=5, n_repeats=1)[0]
    kwargs = dict(n_inner=2, n_iter=2, per_family_min=50)

    a, _ = run_outer_fold(X, y, families, families, train_idx, test_idx, "toy", 0, 0, **kwargs)
    b, _ = run_outer_fold(X, y, families, families, train_idx, test_idx, "toy", 0, 0, **kwargs)

    per_family = a[a["model"] == "xgboost_per_family"]
    assert set(per_family["family"]) == {"x", "y"}
    pd.testing.assert_frame_equal(a, b)


def test_fold_metrics_and_final_model_use_all_rows():
    X, y, families = _synthetic()
    preds = pd.DataFrame({"feature_set": "toy", "model": "m", "repeat": 0, "fold": 0,
                          "row": np.arange(4), "y_true": [1.0, 2, 3, 4], "y_pred": [1.0, 2, 3, 6]})
    m = fold_metrics(preds, hard_mask=np.array([False, False, True, True])).iloc[0]
    assert m["rmse"] == pytest.approx(1.0) and m["rmse_hard"] == pytest.approx(np.sqrt(2))

    from boiling_point.validation import SELECTION_SCORING, make_search
    assert SELECTION_SCORING == "neg_mean_absolute_error"
    assert make_search("ridge", 2, n_iter=2).scoring == "neg_mean_absolute_error"

    model, params = fit_final_model("ensemble", X, y, families, n_inner=2, n_iter=2)
    assert set(params) == {"ridge", "xgboost", "mlp"}
    assert model.predict(X).shape == (len(y),)


class _FailsWhenLarge:
    """Toy regressor that 'diverges' (raises) when its parameter is large."""
    def __init__(self, a=0):
        self.a = a

    def get_params(self, deep=True):
        return {"a": self.a}

    def set_params(self, **params):
        self.a = params.get("a", self.a)
        return self

    def fit(self, X, y):
        if self.a > 5:
            raise ValueError("Solver produced non-finite parameter weights.")
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


def test_refit_best_falls_back_to_the_next_ranked_candidate_that_fits():
    from boiling_point.validation import refit_best
    cv_results = {"params": [{"a": 1}, {"a": 9}, {"a": 3}],
                  "rank_test_score": np.array([3, 1, 2]),
                  "mean_test_score": np.array([-5.0, -1.0, -2.0])}
    X, y = np.zeros((4, 1)), np.array([1.0, 2, 3, 4])

    tuned = refit_best(_FailsWhenLarge(), cv_results, X, y)

    assert tuned.best_params_ == {"a": 3}       # best (a=9) diverges, next-best is used
    assert tuned.refit_fallbacks == 1
    np.testing.assert_allclose(tuned.predict(X), 2.5)
