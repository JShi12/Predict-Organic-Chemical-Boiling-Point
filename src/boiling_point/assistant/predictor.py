"""Point estimate, 90% interval and P(boiling point in a range).

- Point estimate: the recipe fitted on every training row.
- 90% interval: K-fold CV+ (conformal.cv_plus_interval; Barber et al. 2021),
  calibrated per family (Mondrian): only the residuals of training compounds
  in the candidate's family are used, so a family with larger errors (amines)
  gets a wider interval than one with small errors (alkanes). A family with
  too few residuals for a finite interval falls back to all residuals, as in
  scripts/run_uncertainty.py.
- P(in [low, high]): the share of the cross-conformal predictive distribution
  {mu_-k(i)(x) + e_i} inside the range (Vovk et al. 2018, "Cross-conformal
  predictive distributions", COPA), where e_i is training compound i's signed
  out-of-fold residual and mu_-k(i) the fold model that didn't see i; over the
  same family's compounds as the interval, so the two agree.
- If the point estimate falls outside its own interval (the fold models and
  the full model disagree), the interval is reported as computed, its
  midpoint becomes the estimate, and `models_disagree` is set.
"""
from dataclasses import dataclass

import numpy as np

from .. import conformal
from . import modelling

ALPHA = 0.1


def min_family_size(alpha: float = ALPHA) -> int:
    """Fewest residuals for which a CV+ interval at level alpha is finite."""
    n = 1
    while conformal._lower_rank(alpha, n) < 1 or conformal._upper_rank(alpha, n) > n:
        n += 1
    return n


def _calibration_rows(family, res_families, mondrian: bool) -> np.ndarray:
    own = np.flatnonzero(res_families == family)
    if mondrian and len(own) >= min_family_size():
        return own
    return np.arange(len(res_families))


def interval(fold_preds, families, res_abs, res_fold, res_families, mondrian: bool = True, alpha: float = ALPHA):
    """(lower, upper) of the 90% CV+ interval for m compounds.
    fold_preds: (K, m); families: (m,) their families; res_*: (n,) the
    training compounds' |residual|, inner fold and family."""
    fold_preds = np.atleast_2d(np.asarray(fold_preds, dtype=float))
    families, res_families = np.asarray(families), np.asarray(res_families)
    res_abs, res_fold = np.abs(np.asarray(res_abs, dtype=float)), np.asarray(res_fold, dtype=int)
    lower, upper = np.empty(fold_preds.shape[1]), np.empty(fold_preds.shape[1])
    for f in np.unique(families):
        sel, rows = families == f, _calibration_rows(f, res_families, mondrian)
        lower[sel], upper[sel] = conformal.cv_plus_interval(fold_preds[:, sel], res_fold[rows], res_abs[rows], alpha)
    return lower, upper


def predictive_samples(fold_preds, families, residuals, res_fold, res_families, mondrian: bool = True) -> list:
    """For each of m compounds, its sorted predictive sample {mu_-k(i)(x) + e_i}."""
    fold_preds = np.atleast_2d(np.asarray(fold_preds, dtype=float))
    families, res_families = np.asarray(families), np.asarray(res_families)
    residuals, res_fold = np.asarray(residuals, dtype=float), np.asarray(res_fold, dtype=int)
    out = [None] * fold_preds.shape[1]
    for f in np.unique(families):
        rows = _calibration_rows(f, res_families, mondrian)
        for j in np.flatnonzero(families == f):
            out[j] = np.sort(fold_preds[res_fold[rows], j] + residuals[rows])
    return out


def prob_in_range(samples: list, low: float, high: float) -> np.ndarray:
    """Share of each predictive sample inside [low, high] (both ends included)."""
    return np.array([(np.searchsorted(s, high, side="right") - np.searchsorted(s, low, side="left")) / len(s)
                     for s in samples])


@dataclass
class Predictions:
    estimate: np.ndarray        # reported estimate (the interval's midpoint where the models disagree)
    model_estimate: np.ndarray  # the full model's prediction
    lower: np.ndarray
    upper: np.ndarray
    models_disagree: np.ndarray
    fold_preds: np.ndarray      # (K, m)
    families: np.ndarray


class Predictor:
    """A built model (modelling.Model) with its calibration residuals.

    min_p_width: the narrowest range for which P(in range) is reported (0:
    any range; None: never), set by the calibration check in
    scripts/ensemble_cvplus.py."""

    def __init__(self, model: modelling.Model, recipe: str, train_families, y_train, mondrian: bool = True,
                 min_p_width: float = 0.0):
        self.model, self.recipe, self.mondrian, self.min_p_width = model, recipe, mondrian, min_p_width
        self.res = modelling.residuals(model, recipe, y_train)
        self.res_fold = np.asarray(model.inner_fold)
        self.res_families = np.asarray(train_families)

    def features(self, smiles):
        return modelling.features(smiles, self.model.family_columns)

    def predict_features(self, X, families) -> Predictions:
        X = X[self.model.feature_columns] if hasattr(X, "columns") else X
        est = modelling.predict(self.model, self.recipe, X)
        folds = modelling.fold_predict(self.model, self.recipe, X)
        families = np.asarray(families)
        lo, hi = interval(folds, families, self.res, self.res_fold, self.res_families, self.mondrian)
        disagree = (est < lo) | (est > hi)
        reported = np.where(disagree, (lo + hi) / 2, est)
        return Predictions(reported, est, lo, hi, disagree, folds, families)

    def predict_smiles(self, smiles) -> Predictions:
        from .. import families as fam
        smiles = list(smiles)
        return self.predict_features(self.features(smiles), [fam.assign_family(s) for s in smiles])

    def samples(self, p: Predictions) -> list:
        return predictive_samples(p.fold_preds, p.families, self.res, self.res_fold, self.res_families,
                                  self.mondrian)

    def p_allowed(self, low: float, high: float) -> bool:
        return self.min_p_width is not None and (high - low) >= self.min_p_width - 1e-9

    def prob(self, p: Predictions, low: float, high: float):
        """P(in [low, high]) per compound, or None if the range is narrower
        than the calibration check allows."""
        if not self.p_allowed(low, high):
            return None
        return prob_in_range(self.samples(p), low, high)
