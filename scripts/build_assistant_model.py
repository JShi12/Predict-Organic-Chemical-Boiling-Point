"""Build the assistant's deployed model on all 1,236 audited labels
(assistant plan, Step 2b).

Uses the recipe, similarity threshold and narrowest window for P that
scripts/ensemble_cvplus.py chose by the plan's pre-stated rules
(results/assistant_eval/ensemble_cvplus_decision.json), and the same build
procedure it evaluated (assistant/modelling.build), so the deployed intervals
come from the procedure whose coverage was measured.

Writes models/assistant/: model.joblib (the fitted members and their 3
inner-fold models), training.csv, residuals.csv and config.json (decisions,
data hashes and library versions; the server warns if the installed versions
differ).

Usage:
    python scripts/build_assistant_model.py
"""
import datetime
import json

import joblib
import numpy as np
import pandas as pd

from boiling_point import validation
from boiling_point.assistant import deployed, domain, modelling, sources


def main():
    decision = json.loads((sources.EVAL_DIR / "ensemble_cvplus_decision.json").read_text())
    train = sources.load_training()
    X = modelling.features(train["isosmiles"])
    y = train["boiling_point_kelvin"].to_numpy()
    strat = validation.stratification_labels(train["family"], modelling.N_STRAT_SPLITS)
    model = modelling.build(X, y, strat, train["structure_group"].to_numpy())

    out = sources.MODEL_DIR
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib", compress=3)
    cols = ["mol_id", "cmpdname", "isosmiles", "inchikey14", "family", "boiling_point_kelvin", "structure_group",
            "verified", "audit_category"]
    train[cols].to_csv(out / "training.csv", index=False)
    recipe = decision["recipe"]
    res = modelling.residuals(model, recipe, y)
    pd.DataFrame({"mol_id": train["mol_id"], "cmpdname": train["cmpdname"], "family": train["family"],
                  "inner_fold": model.inner_fold, "y_true": y, "oof_prediction": y - res, "residual": res}
                 ).round(4).to_csv(out / "residuals.csv", index=False)
    config = {
        "recipe": recipe, "feature_set": modelling.FEATURE_SET, "members": list(modelling.RECIPES[recipe]),
        "params": model.params, "n_training": int(len(train)), "n_inner_folds": modelling.N_INNER,
        "n_iter": modelling.N_ITER, "random_state": modelling.RANDOM_STATE,
        "interval": "90% CV+ per family (Mondrian), residuals of the candidate's family",
        "alpha": 0.1, "similarity_threshold": decision["similarity_threshold"],
        "gate": {"multiplicity_rules": True, "max_oh_groups": domain.MAX_OH_GROUPS,
                 "max_cc_multiple_bonds": domain.MAX_CC_MULTIPLE_BONDS,
                 "why": ("tightened after the tool-level evaluation (scripts/evaluate_assistant.py): the NIST "
                         "gate's MAE trigger fired, and the familiar folds' 90% intervals under-covered diols "
                         "and compounds with three or more C-C multiple bonds")},
        "min_p_width": decision["min_p_width"], "feature_columns": model.feature_columns,
        "family_columns": model.family_columns,
        "data_sha256": {p.name: sources.file_sha256(p) for p in (sources.TRAINING_CSV, sources.LABEL_AUDIT_CSV)},
        "decision": decision, "versions": deployed.versions(), "built": datetime.date.today().isoformat(),
    }
    (out / "config.json").write_text(json.dumps(config, indent=1, default=str) + "\n")

    loaded = deployed.load(out)
    check = loaded.predictor.predict_features(X, train["family"])
    in_sample = np.abs(check.model_estimate - y)
    print(f"built {recipe} on {len(train)} labels; params {model.params}")
    print(f"in-sample MAE {in_sample.mean():.2f} K (optimistic, for a sanity check only); "
          f"out-of-fold MAE {np.abs(res).mean():.2f} K; files: "
          + ", ".join(f"{p.name} {p.stat().st_size / 1e6:.2f} MB" for p in sorted(out.iterdir())))


if __name__ == "__main__":
    main()
