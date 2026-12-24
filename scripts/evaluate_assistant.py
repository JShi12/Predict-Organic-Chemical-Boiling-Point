"""Tool-level evaluation of the boiling-point assistant (assistant plan,
Step 7(a)): deterministic, no LLM.

A check of the deployed pipeline, not an independent test: the similarity
threshold and the plan's figures pool all 15 folds. Each evaluation model is
built exactly as the deployed one (scripts/build_assistant_model.py) but
without one fold of repeat 0 of the study's familiar regime
(results/representation_study/splits.csv: structure-grouped,
family-stratified). While a fold is evaluated, every measured-index record
sharing an InChIKey first block with one of its compounds is hidden (so no
stereoisomer or isotopologue leaks a held-out label), and the tools run
offline with an empty cache: no answer can come from NIST or PubChem.

1. Lookups: every structure in the measured index answers with the status,
   value and source that the precedence rule gives (re-derived here from the
   index rows, not by measured.py); no held-out structure returns a value.
2. Held-out predictions: MAE, 90% coverage and width, overall and by family,
   for every held-out compound and for those the domain gate admits. Two gate
   versions throughout: the original one and the tightened one (with the
   multiplicity rules of assistant/domain.py), which this evaluation led to
   and which is deployed; the tightened gate was chosen after seeing these
   results, so its figures on the familiar folds and the NIST set are
   descriptive only.
3. P(in range): the calibration check of assistant/evaluation.py on the
   held-out compounds.
4. Domain gate on the NIST external set, with the final model: declined
   versus admitted, coverage (Wilson 95% interval) and MAE, and the two
   triggers fixed in the plan (gate insufficient if the Wilson upper bound for
   coverage on admitted compounds is below 0.80, or their MAE is more than
   twice the familiar MAE from part 2).
5. In-domain external test: NIST values from the batch lookup
   (data/nist_assistant_lookups.csv) for structures the gate admits that are
   not training compounds, predicted by the final model; same triggers,
   descriptive only below 20 compounds.
6. Range search with the held-out fold's admitted compounds as the candidate
   pool, windows 20 K and 40 K wide at centres every 25 K: hits@5 and @10 as a
   share of the achievable maximum min(k, compounds in the window), and
   recall, for the tool's P ranking and three baselines (the point estimate's
   distance to the window centre; part 5's molecular-weight rule, a fit of
   boiling point on log molecular weight over the fold's training compounds;
   random picking, as its expectation k x positives / pool size).
Per-fold figures are reported as mean ± SD over the 5 folds.

Writes results/assistant_eval/evaluate_*.csv and evaluate_summary.json.

Usage:
    python scripts/evaluate_assistant.py [--n-jobs 5]
"""
import argparse
import json
import tempfile
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from rdkit import Chem
from rdkit.Chem import Descriptors

from boiling_point import families as fam_mod
from boiling_point import validation
from boiling_point.assistant import deployed as deployed_mod
from boiling_point.assistant import domain, evaluation, measured, modelling, predictor, search, sources, tools

OUT = sources.EVAL_DIR
REPEAT, N_FOLDS = 0, 5
KS = (5, 10)
GATE_COVERAGE_MIN, GATE_MAE_RATIO, EXTERNAL_MIN, EXTERNAL_P_MIN = 0.80, 2.0, 20, 30
NO_VALUE = ("predicted", "outside domain")


# --- 1. what each lookup should return ----------------------------------------------------

def expected_answers(index: pd.DataFrame) -> pd.DataFrame:
    """Status, value and source for every structure in the index, from the
    precedence rule: a plausible NIST value (the one with most measurements)
    is the measured value; else a verified literature label; an unverified
    label is 'literature value, unverified'; an audit-excluded label or an
    implausible NIST value is 'flagged'; else no value."""
    rows = []
    for key, g in index.groupby("inchikey", sort=False):
        mol = Chem.MolFromSmiles(g.smiles.iloc[0])
        if len(Chem.GetMolFrags(mol)) > 1 or Chem.GetFormalCharge(mol) != 0:     # salts and ions: refused
            rows.append({"inchikey": key, "smiles": g.smiles.iloc[0], "expected": "not supported",
                         "value_k": np.nan, "source": "", "has_value": bool(g.source_type.isin(["literature", "nist"]).any())})
            continue
        lit = g[g.source_type == "literature"]
        nist = g[g.source_type == "nist"]
        good = nist[nist.plausible.astype(str).str.lower() == "true"]
        if len(good):
            best = good.loc[good.n_measurements.idxmax()]
            exp = ("measured (NIST)", best.value_k, f"ID {best.nist_id} (")
        elif len(lit):
            status = lit.status.iloc[0]
            kind = {"verified": "measured (literature)", "unverified": measured.UNVERIFIED}.get(status, measured.FLAGGED)
            exp = (kind, lit.value_k.iloc[0], sources.LITERATURE_SOURCE)
        elif len(nist):
            exp = (measured.FLAGGED, nist.value_k.iloc[0], f"ID {nist.nist_id.iloc[0]} (")
        else:
            exp = ("no value", np.nan, "")
        rows.append({"inchikey": key, "smiles": g.smiles.iloc[0], "expected": exp[0], "value_k": exp[1],
                     "source": exp[2], "has_value": exp[0] != "no value"})
    return pd.DataFrame(rows)


def lookup_correct(d: dict, e) -> bool:
    if e.expected == "no value":
        return d.get("status") in NO_VALUE
    if e.expected == "not supported":
        return d.get("status") == "not supported"
    k = tools.temperature(e.value_k)["kelvin"]
    if e.expected.startswith("measured"):
        return d.get("status") == "measured" and d["boiling_point"]["kelvin"] == k and e.source in d["source"]
    if e.expected == measured.UNVERIFIED:
        return d.get("status") == measured.UNVERIFIED and d["boiling_point"]["kelvin"] == k and e.source in d["source"]
    return d.get("status") == measured.FLAGGED and d["flagged_value"]["kelvin"] == k and e.source in d["source"]


# --- one fold ------------------------------------------------------------------------------

def pool_table(held: pd.DataFrame, gate) -> pd.DataFrame:
    return pd.DataFrame({
        "inchikey14": held["inchikey14"].to_numpy(),
        "inchikey": [Chem.MolToInchiKey(Chem.MolFromSmiles(s)) for s in held["isosmiles"]],
        "cmpdname": held["cmpdname"].to_numpy(), "isosmiles": held["isosmiles"].to_numpy(),
        "family": held["family"].to_numpy(), "heavy_atoms": [g.heavy_atoms for g in gate],
        "similarity": [g.similarity_value for g in gate], "audit_category": np.nan,
        "boiling_point_kelvin": held["boiling_point_kelvin"].to_numpy(), "mol_id": held["mol_id"].to_numpy()})


def molecular_weight(smiles) -> np.ndarray:
    return np.array([Descriptors.MolWt(Chem.MolFromSmiles(s)) for s in smiles])


def evaluate_fold(train, X, y, strat, fold, config, expected, index_keys, cache_dir):
    tr, te = sources.fold_rows(train, REPEAT, fold)
    model = modelling.build(X.iloc[tr], y[tr], strat[tr], train["structure_group"].to_numpy()[tr])
    families = train["family"].to_numpy()
    pred = predictor.Predictor(model, config["recipe"], families[tr], y[tr], mondrian=True,
                               min_p_width=config["min_p_width"])
    threshold = Fraction(config["similarity_threshold"]).limit_denominator(100)
    checker = domain.DomainChecker(train.iloc[tr], verified=train["verified"].to_numpy()[tr], threshold=threshold,
                                   multiplicity=config["gate"]["multiplicity_rules"])
    original = domain.DomainChecker(train.iloc[tr], verified=train["verified"].to_numpy()[tr], threshold=threshold,
                                    multiplicity=False)
    dep = deployed_mod.Deployed(pred, checker, train.iloc[tr].reset_index(drop=True), config)
    held = train.iloc[te].reset_index(drop=True)
    blocks = set(held["inchikey14"])
    hidden = [k for k in index_keys if k[:14] in blocks]
    gate = [checker.check(s) for s in held["isosmiles"]]
    admitted = np.array([g.in_domain for g in gate])
    admitted_original = np.array([original.check(s).in_domain for s in held["isosmiles"]])
    pool = pool_table(held, gate)[admitted].reset_index(drop=True)
    assistant = tools.Assistant(offline=True, hidden=hidden, cache_dir=cache_dir, pool=pool, deployed=dep)
    out = {"fold": fold}

    # 1. lookups, and no held-out value
    shown = expected[~expected["inchikey"].isin(set(hidden))]
    rows = []
    for e in shown.itertuples():
        d = assistant.get_boiling_point(e.smiles)
        rows.append({"fold": fold, "inchikey": e.inchikey, "expected": e.expected, "correct": lookup_correct(d, e),
                     "got_status": d.get("status")})
    for s, key in zip(held["isosmiles"], pool_table(held, gate)["inchikey"]):
        d = assistant.get_boiling_point(s)
        rows.append({"fold": fold, "inchikey": key, "expected": "held out: no value",
                     "correct": d.get("status") in NO_VALUE and "variants" not in d, "got_status": d.get("status")})
    out["lookups"] = pd.DataFrame(rows)

    # 2. held-out predictions, as the tool computes them (features from the SMILES)
    p = pred.predict_smiles(held["isosmiles"])
    out["heldout"] = pd.DataFrame({
        "fold": fold, "mol_id": held["mol_id"], "cmpdname": held["cmpdname"], "family": p.families,
        "y_true": held["boiling_point_kelvin"], "estimate": p.estimate, "model_estimate": p.model_estimate,
        "lower": p.lower, "upper": p.upper, "models_disagree": p.models_disagree, "admitted": admitted,
        "admitted_original": admitted_original, "similarity": [g.similarity_value for g in gate]})

    # 3. P(in range) on the window grid
    out["grid"] = (evaluation.window_grid(pred.samples(p), held["boiling_point_kelvin"].to_numpy(), held["mol_id"])
                   .merge(pd.DataFrame({"mol_id": held["mol_id"], "admitted": admitted,
                                        "admitted_original": admitted_original}), on="mol_id")
                   .assign(fold=fold))

    # 6. range search over the held-out pool
    truth = dict(zip(pool["inchikey"], pool["boiling_point_kelvin"]))
    yp = pool["boiling_point_kelvin"].to_numpy()
    est = dict(zip(pool["inchikey"], pred.predict_smiles(pool["isosmiles"]).estimate))
    slope, intercept = np.polyfit(np.log(molecular_weight(train["isosmiles"].iloc[tr])), y[tr], 1)
    mw_pred = slope * np.log(molecular_weight(pool["isosmiles"])) + intercept
    rows = []
    for width in evaluation.WIDTHS:
        for c in evaluation.window_centres(yp):
            lo, hi = c - width / 2, c + width / 2
            inside = (yp >= lo) & (yp <= hi)
            positives = int(inside.sum())
            if positives == 0:
                continue
            res = assistant.search.search(lo, hi, include_predicted=True, k=max(KS))
            ranked = {"P(in range), the tool": res.predicted["inchikey"].tolist(),
                      "point estimate": list(pool["inchikey"].to_numpy()[
                          np.argsort(np.abs(np.array([est[k] for k in pool["inchikey"]]) - c), kind="stable")]),
                      "molecular-weight rule": list(pool["inchikey"].to_numpy()[
                          np.argsort(np.abs(mw_pred - c), kind="stable")])}
            for k in KS:
                achievable = min(k, positives)
                for method, keys in ranked.items():
                    hits = sum(lo <= truth[key] <= hi for key in keys[:k])
                    rows.append({"fold": fold, "width": width, "centre": c, "k": k, "method": method,
                                 "positives": positives, "pool": len(pool), "hits": hits, "achievable": achievable})
                rows.append({"fold": fold, "width": width, "centre": c, "k": k, "method": "random",
                             "positives": positives, "pool": len(pool),
                             "hits": min(k, len(pool)) * positives / len(pool), "achievable": achievable})
    out["range"] = pd.DataFrame(rows)
    return out


# --- final-model checks ----------------------------------------------------------------------

def predict_table(dep, original, df: pd.DataFrame, truth_col: str) -> pd.DataFrame:
    gate = [dep.checker.check(s) for s in df["isosmiles"]]
    admitted_original = [original.check(s).in_domain for s in df["isosmiles"]]
    p = dep.predictor.predict_smiles(df["isosmiles"])
    y = df[truth_col].to_numpy(dtype=float)
    return df.assign(
        family=p.families, admitted=[g.in_domain for g in gate], admitted_original=admitted_original,
        similarity=[g.similarity_value for g in gate],
        reasons=["; ".join(g.reasons) for g in gate], estimate=p.estimate, lower=p.lower, upper=p.upper,
        covered=(y >= p.lower) & (y <= p.upper), abs_error=np.abs(p.estimate - y), models_disagree=p.models_disagree)


def summarise(t: pd.DataFrame, familiar_mae: float, label: str) -> dict:
    n, k = len(t), int(t["covered"].sum())
    lo, hi = evaluation.wilson(k, n)
    mae = float(t["abs_error"].mean()) if n else float("nan")
    triggers = []
    if n and hi < GATE_COVERAGE_MIN:
        triggers.append(f"Wilson upper bound for coverage {hi:.2f} < {GATE_COVERAGE_MIN}")
    if n and mae > GATE_MAE_RATIO * familiar_mae:
        triggers.append(f"MAE {mae:.1f} K > {GATE_MAE_RATIO:g} x familiar MAE ({familiar_mae:.2f} K)")
    return {"set": label, "n": n, "covered": k, "coverage": k / n if n else float("nan"), "wilson_95": [lo, hi],
            "mae": mae, "median_width": float((t["upper"] - t["lower"]).median()) if n else float("nan"),
            "triggers": triggers}


def nist_gate(dep, original, train, familiar_mae):
    nist = pd.read_csv(sources.NIST_EXTERNAL_CSV)
    nist = nist[~nist["exclude"].astype(bool) & nist["descriptors_ok"].astype(bool)].reset_index(drop=True)
    nist["inchikey14"] = [Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] for s in nist["isosmiles"]]
    overlap = int(nist["inchikey14"].isin(set(train["inchikey14"])).sum())
    t = predict_table(dep, original, nist, "boiling_point_kelvin")
    summary = {"compounds": len(t), "in_training": overlap}
    for gate, col in (("original gate", "admitted_original"), ("tightened gate (deployed)", "admitted")):
        a = t[col].astype(bool)
        summary[gate] = {"admitted": int(a.sum()), "declined": int((~a).sum()),
                         "admitted_figures": summarise(t[a], familiar_mae, f"NIST, admitted by the {gate}"),
                         "declined_figures": summarise(t[~a], familiar_mae, f"NIST, declined by the {gate}")}
        summary[gate]["gate_insufficient"] = bool(summary[gate]["admitted_figures"]["triggers"])
    summary["tightened gate (deployed)"]["descriptive_only"] = True
    by_subgroup = (t.groupby(["subgroup", "admitted_original", "admitted"])
                   .agg(n=("covered", "size"), coverage=("covered", "mean"), mae=("abs_error", "mean")).reset_index())
    return t, summary, by_subgroup


def external_test(dep, original, train, familiar_mae):
    b = pd.read_csv(sources.NIST_ASSISTANT_CSV, dtype={"nist_values": str})
    found = b[b["status"] == "found"].copy()
    found["nist_median"] = found["nist_median"].astype(float)
    found["plausible"] = [measured.plausibility(s, v)[0] for s, v in zip(found["isosmiles"], found["nist_median"])]
    in_training = found["inchikey14"].isin(set(train["inchikey14"]))
    keep = found[found["plausible"] & ~in_training].reset_index(drop=True)
    t = predict_table(dep, original, keep, "nist_median") if len(keep) else keep
    summary = {"searched": len(b), "found": len(found), "implausible": int((~found["plausible"]).sum()),
               "in_training": int(in_training.sum())}
    for gate, col in (("original gate", "admitted_original"), ("tightened gate (deployed)", "admitted")):
        a = t[t[col].astype(bool)] if len(t) else t
        summary[gate] = {"admitted": len(a), "descriptive_only": len(a) < EXTERNAL_MIN,
                         "figures": summarise(a, familiar_mae, f"batch NIST values, {gate}") if len(a) else None}
    adm = t[t["admitted"].astype(bool)] if len(t) else t
    by_family = (adm.groupby("family").agg(n=("covered", "size"), coverage=("covered", "mean"),
                                           mae=("abs_error", "mean")).reset_index() if len(adm) else pd.DataFrame())
    cal = None
    if len(adm) >= EXTERNAL_P_MIN:
        p = dep.predictor.predict_smiles(adm["isosmiles"])
        grid = evaluation.window_grid(dep.predictor.samples(p), adm["nist_median"].to_numpy(), adm["inchikey"])
        rng = np.random.default_rng(evaluation.SEED)
        cal = {f"{w:g} K": evaluation.calibration_check(g, rng)[1] for w, g in grid.groupby("width")}
    summary["p_calibration"] = cal
    return t, summary, by_family


# --- main ---------------------------------------------------------------------------------------

def subsets(df: pd.DataFrame):
    return [("all held-out", df), ("admitted, original gate", df[df.admitted_original.astype(bool)]),
            ("admitted, tightened gate", df[df.admitted.astype(bool)])]


def to_json(o):
    """numpy scalars as Python numbers, for json.dumps."""
    return o.item() if hasattr(o, "item") else str(o)


def mean_sd(s: pd.Series) -> str:
    return f"{s.mean():.3f} ± {s.std():.3f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n-jobs", type=int, default=N_FOLDS)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.time()
    config = json.loads((sources.MODEL_DIR / "config.json").read_text())
    train = sources.load_training()
    X = modelling.features(train["isosmiles"])
    y = train["boiling_point_kelvin"].to_numpy()
    strat = validation.stratification_labels(train["family"], modelling.N_STRAT_SPLITS)
    index = pd.read_csv(sources.MEASURED_INDEX_CSV, dtype={"nist_id": str})
    expected = expected_answers(index)
    with tempfile.TemporaryDirectory() as cache:
        results = Parallel(n_jobs=args.n_jobs, verbose=5)(
            delayed(evaluate_fold)(train, X, y, strat, k, config, expected, index["inchikey"].unique().tolist(),
                                   Path(cache)) for k in range(N_FOLDS))
        assert not any(Path(cache).rglob("*.json")), "an offline evaluation wrote to the cache"
    print(f"5 folds evaluated in {time.time() - start:.0f} s")
    lookups = pd.concat([r["lookups"] for r in results], ignore_index=True)
    heldout = pd.concat([r["heldout"] for r in results], ignore_index=True)
    grid = pd.concat([r["grid"] for r in results], ignore_index=True)
    ranges = pd.concat([r["range"] for r in results], ignore_index=True)

    # 1. lookups
    lk = lookups.groupby(["fold", "expected"]).agg(n=("correct", "size"), correct=("correct", "sum")).reset_index()
    lk_total = lk.groupby("expected")[["n", "correct"]].sum().reset_index()
    wrong = lookups[~lookups["correct"]]

    # 2. held-out predictions; the familiar MAE uses the reported estimate (what the tool returns)
    h = heldout.assign(covered=(heldout.y_true >= heldout.lower) & (heldout.y_true <= heldout.upper),
                       width=heldout.upper - heldout.lower, ae=(heldout.estimate - heldout.y_true).abs())
    per_fold = []
    for subset, g in subsets(h):
        f = g.groupby("fold").agg(n=("ae", "size"), mae=("ae", "mean"), coverage=("covered", "mean"),
                                  mean_width=("width", "mean"), median_width=("width", "median"),
                                  models_disagree=("models_disagree", "sum")).reset_index()
        per_fold.append(f.assign(subset=subset))
    per_fold = pd.concat(per_fold, ignore_index=True)
    fam_rows = []
    for subset, g in subsets(h):
        f = g.groupby(["family", "fold"]).agg(n=("ae", "size"), mae=("ae", "mean"), coverage=("covered", "mean"),
                                              mean_width=("width", "mean")).reset_index()
        fam_rows.append(f.groupby("family").agg(n=("n", "sum"), mae=("mae", "mean"), mae_sd=("mae", "std"),
                                                coverage=("coverage", "mean"), coverage_sd=("coverage", "std"),
                                                worst_fold_coverage=("coverage", "min"),
                                                mean_width=("mean_width", "mean")).reset_index().assign(subset=subset))
    by_family = pd.concat(fam_rows, ignore_index=True)
    familiar_mae = float(per_fold[per_fold.subset == "all held-out"]["mae"].mean())

    # reproducibility: the same folds in Step 2a gave the same predictions
    prior = pd.read_csv(OUT / "ensemble_cvplus_predictions.csv.gz")
    prior = prior[(prior.repeat == REPEAT) & (prior.recipe == config["recipe"])]
    m = heldout.merge(prior, on=["fold", "mol_id"], suffixes=("", "_2a"))
    repro = float(np.max(np.abs(m[["estimate", "lower", "upper"]].to_numpy() -
                                m[["estimate_2a", "lower_2a", "upper_2a"]].to_numpy())))

    # 3. P calibration
    rng = np.random.default_rng(evaluation.SEED)
    cal_rows, cal = [], {}
    for subset, g in subsets(grid):
        for width, gw in g.groupby("width"):
            rel, check = evaluation.calibration_check(gw, rng)
            brier = float(((gw.p - gw.hit) ** 2).mean())
            cal[f"{subset}, {width:g} K"] = {**check, "brier": brier, "base_rate": float(gw.hit.mean()), "cases": len(gw)}
            cal_rows.append(rel.assign(subset=subset, width=width, bin=rel["bin"].astype(str)))
    calibration = pd.concat(cal_rows, ignore_index=True)

    # 4-5. final model
    dep = deployed_mod.load()
    original = domain.DomainChecker(dep.training, verified=dep.training["verified"], threshold=dep.checker.threshold,
                                    multiplicity=False)
    nist_t, nist_summary, nist_sub = nist_gate(dep, original, train, familiar_mae)
    ext_t, ext_summary, ext_fam = external_test(dep, original, train, familiar_mae)

    # 6. range search
    rs = ranges.assign(share=ranges.hits / ranges.achievable, recall=ranges.hits / ranges.positives)
    rs_fold = rs.groupby(["width", "k", "method", "fold"]).agg(windows=("share", "size"), share=("share", "mean"),
                                                               recall=("recall", "mean")).reset_index()
    rs_sum = rs_fold.groupby(["width", "k", "method"]).agg(
        windows=("windows", "sum"), share_mean=("share", "mean"), share_sd=("share", "std"),
        recall_mean=("recall", "mean"), recall_sd=("recall", "std")).reset_index()

    lk.to_csv(OUT / "evaluate_lookups.csv", index=False)
    wrong.to_csv(OUT / "evaluate_lookups_wrong.csv", index=False)
    heldout.to_csv(OUT / "evaluate_heldout_predictions.csv", index=False)
    per_fold.to_csv(OUT / "evaluate_heldout.csv", index=False)
    by_family.to_csv(OUT / "evaluate_heldout_by_family.csv", index=False)
    calibration.to_csv(OUT / "evaluate_calibration.csv", index=False)
    nist_t.drop(columns=["inchikey14"]).to_csv(OUT / "evaluate_nist_gate.csv", index=False)
    nist_sub.to_csv(OUT / "evaluate_nist_gate_by_subgroup.csv", index=False)
    if len(ext_t):
        ext_t.to_csv(OUT / "evaluate_external.csv", index=False)
    ext_fam.to_csv(OUT / "evaluate_external_by_family.csv", index=False)
    rs_fold.to_csv(OUT / "evaluate_range_search_folds.csv", index=False)
    rs_sum.to_csv(OUT / "evaluate_range_search.csv", index=False)
    summary = {
        "model": {"recipe": config["recipe"], "similarity_threshold": config["similarity_threshold"],
                  "min_p_width": config["min_p_width"], "data_sha256": config["data_sha256"]},
        "lookups": {"checked": int(lk_total.n.sum()), "correct": int(lk_total.correct.sum()),
                    "by_expected": lk_total.set_index("expected").to_dict(orient="index")},
        "reproduces_step_2a_max_abs_diff_k": repro,
        "heldout": {s: {c: mean_sd(g[c]) for c in ("mae", "coverage", "median_width")} | {"n": int(g.n.sum())}
                    for s, g in per_fold.groupby("subset")},
        "familiar_mae_k": familiar_mae,
        "p_calibration": cal,
        "nist_gate": nist_summary,
        "external_test": ext_summary,
        "range_search": rs_sum.to_dict(orient="records"),
        "runtime_s": round(time.time() - start),
    }
    (OUT / "evaluate_summary.json").write_text(json.dumps(summary, indent=1, default=to_json) + "\n")

    pd.set_option("display.width", 200)
    print(lk_total.to_string(index=False))
    if len(wrong):
        print(f"{len(wrong)} wrong lookups:\n{wrong.head(20).to_string(index=False)}")
    print(f"reproduces Step 2a: max |difference| {repro:.2e} K")
    print(per_fold.groupby("subset")[["n", "mae", "coverage", "median_width"]].agg(["mean", "std"]).round(3).to_string())
    print(by_family.round(3).to_string(index=False))
    print(json.dumps(cal, indent=1, default=to_json))
    print(json.dumps(nist_summary, indent=1, default=to_json))
    print(nist_sub.round(3).to_string(index=False))
    print(json.dumps(ext_summary, indent=1, default=to_json))
    print(rs_sum.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
