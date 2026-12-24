"""Paths and loaders shared by the assistant's modules and scripts."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
TRAINING_CSV = ROOT / "results/representation_study/splits.csv"
NIST_EXTERNAL_CSV = ROOT / "results/representation_study/nist_external.csv"
LABEL_AUDIT_CSV = ROOT / "data/label_audit.csv"
NIST_STRUCTURES_CSV = ROOT / "data/nist_structures.csv"
NIST_ROUND_CSVS = {
    "targeted": ROOT / "data/nist_boiling_points_targeted.csv",
    "feasibility-aware": ROOT / "data/nist_boiling_points_feasibility_aware.csv",
    "uncertainty-only": ROOT / "data/nist_boiling_points_uncertainty_only.csv",
}
NIST_AUDIT_CSV = ROOT / "data/nist_audit_lookups.csv"
NIST_NOISE_FLOOR_CSV = ROOT / "data/nist_noise_floor_lookups.csv"
NIST_ASSISTANT_CSV = ROOT / "data/nist_assistant_lookups.csv"
PUBCHEM_SUBSET_CSV = ROOT / "data/pubchem_subset.csv"
CANDIDATE_POOL_CSV = ROOT / "data/assistant/candidate_pool.csv"
MEASURED_INDEX_CSV = ROOT / "data/assistant/measured_index.csv"
LITERATURE_SOURCE = "literature compilation (J. Chem. Educ., doi:10.1021/acs.jchemed.3c01040)"
NIST_URL = "https://webbook.nist.gov/cgi/cbook.cgi?ID={nist_id}&Units=SI&Type=TBOIL"
MODEL_DIR = ROOT / "models/assistant"
CACHE_DIR = ROOT / "data/assistant_cache"
EVAL_DIR = ROOT / "results/assistant_eval"


def load_training() -> pd.DataFrame:
    """The 1,236 audited measured labels the model is trained on, in the
    representation study's order, with `verified` False for the labels the
    audit kept but couldn't verify (offered neither as analogues nor as
    measured values)."""
    train = pd.read_csv(TRAINING_CSV)
    audit = pd.read_csv(LABEL_AUDIT_CSV)
    kept = audit[~audit["exclude"]].set_index("cmpdname")
    train["verified"] = ~train["cmpdname"].isin(kept.index)
    train["audit_category"] = train["cmpdname"].map(kept["category"])
    train["audit_evidence"] = train["cmpdname"].map(kept["evidence"])
    if (~train["verified"]).sum() != len(kept):
        raise ValueError("a kept-but-unverified audit label is missing from the training table")
    return train


def literature_table() -> pd.DataFrame:
    """Every literature label (1,588) with its structure, as the feature study
    joined them to PubChem (data.build_modelling_table)."""
    from .. import data
    pubchem = data.load_pubchem_data()
    lit = data.build_modelling_table(
        data.load_literature_data(str(ROOT / "data/compound_boiling_points_from_literature.xlsx")), pubchem)
    return lit[["cmpdname", "isosmiles", "boiling_point_kelvin"]].reset_index(drop=True)


def file_sha256(path) -> str:
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fold_rows(train: pd.DataFrame, repeat: int, fold: int):
    """(train positions, test positions) of one structure-grouped outer fold."""
    col = train[f"fold_r{repeat}"].to_numpy()
    return np.flatnonzero(col != fold), np.flatnonzero(col == fold)
