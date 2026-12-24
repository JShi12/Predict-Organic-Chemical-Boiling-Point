"""Build the assistant's model on one training set.

The recipe is the project's final one: Ridge, XGBoost and an MLP on the
curated (log) descriptors plus the family one-hot, each tuned by randomized
search on structure-grouped, family-stratified inner folds
(validation._tune, exactly as scripts/compare_grouped_splits.py tunes them),
averaged into the ensemble. For 90% CV+ intervals (conformal.py) the tuned
members are refitted on each of the same 3 inner folds, keeping each fold
model and every training compound's out-of-fold prediction.

One function, build(), serves the evaluation on the 15 outer folds
(scripts/ensemble_cvplus.py), the deployed model on all 1,236 labels
(scripts/build_assistant_model.py) and the tool-level evaluation
(scripts/evaluate_assistant.py), so the deployed intervals come from the
procedure whose coverage was measured.
"""
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning

from .. import descriptors, families, validation

FEATURE_SET = "curated (log) + family"
N_INNER, N_ITER, RANDOM_STATE = 3, 25, 0
N_STRAT_SPLITS = 5        # as in compare_grouped_splits.py: families too small for 5 folds split with the largest
RECIPES = {"ensemble": validation.BASE_MODELS, "xgboost": ("xgboost",)}


def features(smiles, family_columns=None) -> pd.DataFrame:
    """The feature study's 'curated (log) + family' matrix for these SMILES.
    family_columns: the training matrix's one-hot columns, in order (a
    one-hot of a single molecule has only its own family's column)."""
    smiles = pd.Series(list(smiles))
    curated = descriptors.log_size_shape(descriptors.curated_descriptors(smiles))
    onehot = pd.get_dummies(families.assign_families(smiles), prefix="family", dtype=float)
    if family_columns is not None:
        onehot = onehot.reindex(columns=list(family_columns), fill_value=0.0)
    return pd.concat([curated.reset_index(drop=True), onehot.reset_index(drop=True)], axis=1)


@dataclass
class Model:
    members: dict          # member name -> estimator fitted on every training row
    fold_members: list     # one dict per inner fold: member name -> estimator fitted without that fold
    inner_fold: np.ndarray  # (n,) the inner fold each training row was left out of
    oof: dict              # member name -> (n,) prediction for each training row by the fold model without it
    params: dict           # member name -> tuned hyperparameters
    feature_columns: list
    family_columns: list


def build(X: pd.DataFrame, y, strat, groups, members=validation.BASE_MODELS) -> Model:
    """Tune each member on (X, y) with grouped inner folds and fit it on all
    rows and on each inner fold. strat: stratification labels (from
    validation.stratification_labels on the full table, as in the study);
    groups: structure groups, so stereoisomers never straddle an inner split."""
    columns = list(X.columns)
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    strat, groups = np.asarray(strat), np.asarray(groups)
    folds = validation._inner_cv(strat, N_INNER, RANDOM_STATE, groups)     # the folds _tune uses
    tuned = {m: validation._tune(m, X, y, strat, N_INNER, N_ITER, RANDOM_STATE, groups=groups) for m in members}
    inner_fold = np.full(len(y), -1)
    oof = {m: np.full(len(y), np.nan) for m in members}
    fold_members = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for k, (tr, va) in enumerate(folds):
            fitted = {m: clone(tuned[m].best_estimator_).fit(X[tr], y[tr]) for m in members}
            for m, est in fitted.items():
                oof[m][va] = est.predict(X[va])
            inner_fold[va] = k
            fold_members.append(fitted)
    for m in members:
        if not np.isfinite(oof[m]).all():
            raise FloatingPointError(f"{m}: a fold model gave non-finite predictions")
    return Model({m: t.best_estimator_ for m, t in tuned.items()}, fold_members, inner_fold, oof,
                 {m: t.best_params_ for m, t in tuned.items()}, columns,
                 [c for c in columns if c.startswith("family_")])


def predict(model: Model, recipe: str, X) -> np.ndarray:
    """Point estimates: the mean of the recipe's members fitted on all rows."""
    X = np.asarray(X, dtype=float)
    return np.mean([model.members[m].predict(X) for m in RECIPES[recipe]], axis=0)


def fold_predict(model: Model, recipe: str, X) -> np.ndarray:
    """(K, m) predictions of the recipe's K inner-fold models."""
    X = np.asarray(X, dtype=float)
    return np.array([np.mean([fm[m].predict(X) for m in RECIPES[recipe]], axis=0) for fm in model.fold_members])


def residuals(model: Model, recipe: str, y) -> np.ndarray:
    """(n,) signed out-of-fold residuals y - prediction of the recipe."""
    return np.asarray(y, dtype=float) - np.mean([model.oof[m] for m in RECIPES[recipe]], axis=0)
