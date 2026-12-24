"""Load the deployed model that scripts/build_assistant_model.py saved in
models/assistant/: the fitted recipe with its 3 inner-fold models, the
training table (for the domain gate and the calibration residuals) and a
config recording the decisions and library versions behind it."""
import json
import platform
import warnings
from dataclasses import dataclass
from fractions import Fraction

import joblib
import pandas as pd

from . import domain, predictor, sources

CHECKED_LIBRARIES = ("numpy", "scikit-learn", "xgboost", "rdkit")


def versions() -> dict:
    import numpy, rdkit, sklearn, xgboost
    return {"python": platform.python_version(), "numpy": numpy.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__, "rdkit": rdkit.__version__}


@dataclass
class Deployed:
    predictor: predictor.Predictor
    checker: domain.DomainChecker
    training: pd.DataFrame
    config: dict


def load(model_dir=sources.MODEL_DIR) -> Deployed:
    config = json.loads((model_dir / "config.json").read_text())
    installed = versions()
    changed = {lib: f"{config['versions'][lib]} -> {installed[lib]}" for lib in CHECKED_LIBRARIES
               if config["versions"].get(lib) != installed[lib]}
    if changed:
        warnings.warn(f"the assistant's model was built with other library versions ({changed}); descriptors, "
                      "fingerprints or predictions may differ slightly. requirements.txt pins the built versions.",
                      RuntimeWarning)
    model = joblib.load(model_dir / "model.joblib")
    training = pd.read_csv(model_dir / "training.csv")
    pred = predictor.Predictor(model, config["recipe"], training["family"], training["boiling_point_kelvin"],
                               mondrian=True, min_p_width=config["min_p_width"])
    checker = domain.DomainChecker(training, verified=training["verified"],
                                   threshold=Fraction(config["similarity_threshold"]).limit_denominator(100),
                                   multiplicity=config.get("gate", {}).get("multiplicity_rules", False))
    return Deployed(pred, checker, training, config)
