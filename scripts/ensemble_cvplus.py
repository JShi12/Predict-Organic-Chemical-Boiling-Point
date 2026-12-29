"""Intervals and range probabilities for the assistant's model, on the 15
structure-grouped folds (assistant plan, Step 2a).

On each outer fold of results/representation_study/splits.csv the model is
built exactly as the deployed one (assistant/modelling.build: tuning as in
compare_grouped_splits.py, plus the 3 inner-fold models), and the held-out
compounds get the deployed point estimate, 90% CV+ interval (per family, and
pooled for comparison) and P(in range) (assistant/predictor.py). Done for the
ensemble and for its XGBoost member, which is tuned in the same run.

Then the rules fixed in the plan before these numbers were seen:
- calibration of P, separately for 20 K and 40 K windows on a grid of centres
  every 25 K across each fold's range: in reliability bins [0, .1, .3, .5,
  .7, .9, 1] with at least 30 cases the observed rate is within 0.10 of the
  mean P, and the 95% bootstrap interval (by compound) of the Brier skill
  score over the base rate lies above 0;
- fallback to XGBoost if the ensemble covers < 0.88 overall or < 0.85 in any
  family (mean over folds), or its median width exceeds 1.2 x XGBoost's, or
  its P fails at a width where XGBoost's passes;
- similarity threshold: keep 0.4 unless the chosen model's coverage in the
  0.4-0.5 similarity bin is below 0.85, then 0.5;
- P is reported only for window widths at which the chosen model passed.

Writes results/assistant_eval/ensemble_cvplus*.csv and the decision to
results/assistant_eval/ensemble_cvplus_decision.json.

Usage:
    python scripts/ensemble_cvplus.py [--n-jobs -1]
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from boiling_point import validation
from boiling_point.assistant import domain, evaluation, modelling, predictor, sources

OUT = sources.EVAL_DIR
N_REPEATS, N_FOLDS = 3, 5
WIDTHS = evaluation.WIDTHS
SIM_BINS = [0, .2, .3, .4, .5, .6, .7, 1.0001]
COVERAGE_MIN, FAMILY_COVERAGE_MIN, WIDTH_RATIO_MAX = 0.88, 0.85, 1.2
THRESHOLD_BIN_MIN = 0.85


def run_fold(train, X, y, strat, repeat, fold):
    tr, te = sources.fold_rows(train, repeat, fold)
    model = modelling.build(X.iloc[tr], y[tr], strat[tr], train["structure_group"].to_numpy()[tr])
    # the gate as it stood at this step; the multiplicity rules came later, from Step 7(a)
    checker = domain.DomainChecker(train.iloc[tr], verified=train["verified"].to_numpy()[tr], multiplicity=False)
    gate = [checker.check(s) for s in train["isosmiles"].iloc[te]]
    fam_tr, fam_te = train["family"].to_numpy()[tr], train["family"].to_numpy()[te]
    out = {"task": f"r{repeat}f{fold}", "repeat": repeat, "fold": fold, "params": model.params,
           "test": te, "train": tr, "similarity": np.array([g.similarity_value for g in gate]),
           "in_domain": np.array([g.in_domain for g in gate]), "inner_fold": model.inner_fold, "recipes": {}}
    for recipe in modelling.RECIPES:
        pr = predictor.Predictor(model, recipe, fam_tr, y[tr])
        p = pr.predict_features(X.iloc[te], fam_te)
        lo_pool, hi_pool = predictor.interval(p.fold_preds, fam_te, pr.res, pr.res_fold, fam_tr, mondrian=False)
        out["recipes"][recipe] = {"pred": p, "residuals": pr.res, "lower_pooled": lo_pool, "upper_pooled": hi_pool}
    return out


def tables(results, train, y):
    preds, folds, resid = [], [], []
    for r in results:
        te, tr = r["test"], r["train"]
        for recipe, d in r["recipes"].items():
            p = d["pred"]
            preds.append(pd.DataFrame({
                "task": r["task"], "repeat": r["repeat"], "fold": r["fold"], "recipe": recipe,
                "mol_id": train["mol_id"].to_numpy()[te], "family": p.families, "y_true": y[te],
                "model_estimate": p.model_estimate, "estimate": p.estimate, "lower": p.lower, "upper": p.upper,
                "lower_pooled": d["lower_pooled"], "upper_pooled": d["upper_pooled"],
                "models_disagree": p.models_disagree, "similarity": r["similarity"], "in_domain": r["in_domain"]}))
            for k in range(p.fold_preds.shape[0]):
                folds.append(pd.DataFrame({"task": r["task"], "recipe": recipe, "mol_id": train["mol_id"].to_numpy()[te],
                                           "inner_fold": k, "y_pred": p.fold_preds[k]}))
            resid.append(pd.DataFrame({"task": r["task"], "recipe": recipe, "mol_id": train["mol_id"].to_numpy()[tr],
                                       "family": train["family"].to_numpy()[tr], "inner_fold": r["inner_fold"],
                                       "residual": d["residuals"]}))
    return pd.concat(preds, ignore_index=True), pd.concat(folds, ignore_index=True), pd.concat(resid, ignore_index=True)


def grid_probabilities(preds, folds, resid):
    """P and hit for every compound and window on the calibration grid."""
    rows = []
    for (task, recipe), p in preds.groupby(["task", "recipe"], sort=False):
        f = folds[(folds.task == task) & (folds.recipe == recipe)].pivot(index="inner_fold", columns="mol_id",
                                                                          values="y_pred")[p["mol_id"]].to_numpy()
        r = resid[(resid.task == task) & (resid.recipe == recipe)]
        samples = predictor.predictive_samples(f, p["family"].to_numpy(), r["residual"].to_numpy(),
                                               r["inner_fold"].to_numpy(), r["family"].to_numpy())
        rows.append(evaluation.window_grid(samples, p["y_true"].to_numpy(), p["mol_id"].to_numpy())
                    .assign(task=task, recipe=recipe))
    return pd.concat(rows, ignore_index=True)


def calibration(grid):
    rel_rows, checks = [], {}
    rng = np.random.default_rng(evaluation.SEED)
    for (recipe, width), g in grid.groupby(["recipe", "width"]):
        rel, checks[(recipe, width)] = evaluation.calibration_check(g, rng)
        rel_rows.append(rel.assign(recipe=recipe, width=width, bin=rel["bin"].astype(str)))
    return pd.concat(rel_rows, ignore_index=True), checks


def coverage_tables(preds):
    p = preds.assign(covered=(preds.y_true >= preds.lower) & (preds.y_true <= preds.upper),
                     covered_pooled=(preds.y_true >= preds.lower_pooled) & (preds.y_true <= preds.upper_pooled),
                     width=preds.upper - preds.lower, width_pooled=preds.upper_pooled - preds.lower_pooled,
                     ae=(preds.estimate - preds.y_true).abs(), se=(preds.model_estimate - preds.y_true) ** 2,
                     ae_model=(preds.model_estimate - preds.y_true).abs())
    per_fold = p.groupby(["recipe", "task"]).agg(
        mae=("ae_model", "mean"), rmse=("se", lambda s: float(np.sqrt(s.mean()))), mae_reported=("ae", "mean"),
        coverage=("covered", "mean"), coverage_pooled=("covered_pooled", "mean"),
        median_width=("width", "median"), median_width_pooled=("width_pooled", "median"),
        n=("y_true", "size"), models_disagree=("models_disagree", "sum")).reset_index()
    fam_fold = p.groupby(["recipe", "family", "task"]).agg(coverage=("covered", "mean"),
                                                           coverage_pooled=("covered_pooled", "mean"),
                                                           width=("width", "mean"), width_pooled=("width_pooled", "mean"),
                                                           n=("y_true", "size")).reset_index()
    by_family = fam_fold.groupby(["recipe", "family"]).agg(
        coverage=("coverage", "mean"), worst_fold=("coverage", "min"), coverage_pooled=("coverage_pooled", "mean"),
        worst_fold_pooled=("coverage_pooled", "min"), mean_width=("width", "mean"),
        mean_width_pooled=("width_pooled", "mean"), n=("n", "sum")).reset_index()
    by_sim = (p.assign(bin=pd.cut(p.similarity, SIM_BINS, right=False).astype(str))
              .groupby(["recipe", "bin"], observed=True)
              .agg(n=("covered", "size"), coverage=("covered", "mean"), mae=("ae_model", "mean")).reset_index())
    return per_fold, by_family, by_sim


def decide(per_fold, by_family, by_sim, checks):
    ens, xgb = per_fold[per_fold.recipe == "ensemble"], per_fold[per_fold.recipe == "xgboost"]
    fam = by_family[(by_family.recipe == "ensemble") & by_family.family.isin(domain.TRAINED_FAMILIES)]
    reasons = []
    if ens.coverage.mean() < COVERAGE_MIN:
        reasons.append(f"overall coverage {ens.coverage.mean():.3f} < {COVERAGE_MIN}")
    low = fam[fam.coverage < FAMILY_COVERAGE_MIN]
    reasons += [f"{r.family} coverage {r.coverage:.3f} < {FAMILY_COVERAGE_MIN}" for r in low.itertuples()]
    ratio = ens.median_width.median() / xgb.median_width.median()
    if ratio > WIDTH_RATIO_MAX:
        reasons.append(f"median width {ratio:.2f} x XGBoost's > {WIDTH_RATIO_MAX}")
    for w in WIDTHS:
        if not checks[("ensemble", w)]["passes"] and checks[("xgboost", w)]["passes"]:
            reasons.append(f"P fails at {w:g} K where XGBoost's passes")
    recipe = "xgboost" if reasons else "ensemble"
    passed = [w for w in WIDTHS if checks[(recipe, w)]["passes"]]
    min_p_width = 0.0 if len(passed) == len(WIDTHS) else (WIDTHS[-1] if WIDTHS[-1] in passed else None)
    b = by_sim[(by_sim.recipe == recipe) & (by_sim.bin == "[0.4, 0.5)")]
    bin_cov = float(b.coverage.iloc[0])
    threshold = 0.4 if bin_cov >= THRESHOLD_BIN_MIN else 0.5
    return {"recipe": recipe, "fallback_reasons": reasons, "width_ratio_vs_xgboost": float(ratio),
            "min_p_width": min_p_width, "p_passes": {f"{k[0]} {k[1]:g} K": v for k, v in checks.items()},
            "similarity_threshold": threshold, "coverage_0.4_0.5_bin": bin_cov}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    train = sources.load_training()
    X = modelling.features(train["isosmiles"])
    y = train["boiling_point_kelvin"].to_numpy()
    strat = validation.stratification_labels(train["family"], modelling.N_STRAT_SPLITS)
    start = time.time()
    results = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(run_fold)(train, X, y, strat, r, k) for r in range(N_REPEATS) for k in range(N_FOLDS))
    print(f"15 folds built in {time.time() - start:.0f} s")
    preds, folds, resid = tables(results, train, y)
    preds.to_csv(OUT / "ensemble_cvplus_predictions.csv.gz", index=False)
    folds.to_csv(OUT / "ensemble_cvplus_fold_predictions.csv.gz", index=False)
    resid.to_csv(OUT / "ensemble_cvplus_residuals.csv.gz", index=False)
    pd.DataFrame([{"task": r["task"], **{m: json.dumps(v, default=str) for m, v in r["params"].items()}}
                  for r in results]).to_csv(OUT / "ensemble_cvplus_params.csv", index=False)

    per_fold, by_family, by_sim = coverage_tables(preds)
    grid = grid_probabilities(preds, folds, resid)
    rel, checks = calibration(grid)
    per_fold.to_csv(OUT / "ensemble_cvplus.csv", index=False)
    by_family.to_csv(OUT / "ensemble_cvplus_by_family.csv", index=False)
    by_sim.to_csv(OUT / "ensemble_cvplus_by_similarity.csv", index=False)
    rel.to_csv(OUT / "ensemble_cvplus_calibration.csv", index=False)
    decision = decide(per_fold, by_family, by_sim, checks)
    (OUT / "ensemble_cvplus_decision.json").write_text(json.dumps(decision, indent=1) + "\n")

    s = per_fold.groupby("recipe")[["mae", "rmse", "coverage", "coverage_pooled", "median_width"]].agg(["mean", "std"])
    print(s.round(3).to_string())
    print(by_family.round(3).to_string(index=False))
    print(by_sim.round(3).to_string(index=False))
    print(rel.round(3).to_string(index=False))
    print(json.dumps(decision, indent=1))


if __name__ == "__main__":
    main()
