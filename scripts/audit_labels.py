"""Audit the literature boiling-point labels (writes data/label_audit.csv).

Checks every label for being a Joback group-contribution estimate, every
hydrocarbon for physical plausibility, every label against published
boiling points measured at reduced pressure, and stereoisomers of the same
structure for consistent labels. It also records the NIST lookups made for
the compounds every model mispredicts in the same direction
(data/nist_audit_lookups.csv, produced once with
nist_scraper.lookup_boiling_point). Compounds marked exclude=True are left
out of the measured-labels version of the feature study
(scripts/run_feature_study.py --audited) and of the representation study.

Published boiling points come from two files:
- data/label_literature_check.csv: values found by hand for the
  model-flagged labels (NIST WebBook, supplier catalogues, handbooks);
- data/pubchem_boiling_points.csv: PubChem's annotations for every label
  (scripts/screen_pubchem_boiling_points.py), minus the values in
  REJECTED_ANNOTATIONS after review.

Usage:
    python scripts/audit_labels.py
"""

import pandas as pd
from rdkit import Chem

from boiling_point import audit, data

AUDIT_CSV = "data/label_audit.csv"
NIST_LOOKUPS_CSV = "data/nist_audit_lookups.csv"
NIST_STRUCTURES_CSV = "data/nist_structures.csv"
LITERATURE_CHECK_CSV = "data/label_literature_check.csv"
PUBCHEM_CSV = "data/pubchem_boiling_points.csv"
# Found earlier by cross-referencing recurring outliers (01_Boiling_Point_Predictor.ipynb, Conclusions 4)
KNOWN_ERRORS = {
    "2,6-Nonadien-1-ol": "PubChem (WHO/FAO JECFA) gives 469.15 K",
    "N-Methyldodecylamine": "a supplier gives 473.15 K",
}
# Independent evidence for flagged labels that isn't decisive enough to exclude them
NOTES = {
    "cis-2-Butene-1,4-Diol": "the conflicting label (2-butene-1,4-diol, 404.15 K) is a reduced-pressure value; "
                             "NIST's normal boiling point (508.2 K) agrees with this one",
    "Lycopene": "literature check: no measured boiling point found; the published figures are estimates "
                "(660.9 °C, The Good Scents Company and HMDB; 587.6 °C, EPI Suite)",
}
# PubChem annotations judged wrong on review, so they can't trigger the reduced-pressure check:
# {(cmpdname, annotation): reason}
REJECTED_ANNOTATIONS = {}


def published_values() -> pd.DataFrame:
    """Every published boiling point, with columns cmpdname, t_low_k, t_high_k, pressure_mmhg, source."""
    literature = pd.read_csv(LITERATURE_CHECK_CSV)
    pubchem = pd.read_csv(PUBCHEM_CSV)
    rejected = pubchem.apply(lambda r: (r["cmpdname"], r["annotation"]) in REJECTED_ANNOTATIONS, axis=1)
    unknown = set(REJECTED_ANNOTATIONS) - set(zip(pubchem["cmpdname"], pubchem["annotation"]))
    if unknown:
        raise ValueError(f"rejected annotations not in {PUBCHEM_CSV}: {unknown}")
    pubchem = pubchem[~rejected].assign(source=lambda p: "PubChem: " + p["source"].fillna("source not named"))
    columns = ["cmpdname", "t_low_k", "t_high_k", "pressure_mmhg", "source"]
    return pd.concat([literature[columns], pubchem[columns]], ignore_index=True)


def verified_nist_lookups(literature: pd.DataFrame):
    """The audit's NIST lookups, keeping a NIST value only if the compound NIST
    found by name has the label's structure (InChIKey connectivity block).
    Returns (lookups, notes for the lookups whose value was dropped)."""
    lookups = pd.read_csv(NIST_LOOKUPS_CSV)
    structures = pd.read_csv(NIST_STRUCTURES_CSV).query("use == 'label audit'").set_index("cmpdname")
    smiles = literature.set_index("cmpdname")["isosmiles"]
    notes = {}
    for i, r in lookups[lookups["nist_status"] == "found"].iterrows():
        if r["cmpdname"] not in structures.index or pd.isna(structures.loc[r["cmpdname"], "inchikey"]):
            raise ValueError(f"no NIST structure recorded for {r['cmpdname']}; run scripts/verify_nist_structures.py")
        label_key = Chem.MolToInchiKey(Chem.MolFromSmiles(smiles[r["cmpdname"]]))
        if structures.loc[r["cmpdname"], "inchikey"][:14] != label_key[:14]:
            other = structures.loc[r["cmpdname"], "nist_name"]
            notes[r["cmpdname"]] = (f"NIST's name search found a different compound ({other}, "
                                    f"{r['nist_tb']} K), so that value is not used")
            lookups.loc[i, ["nist_tb", "nist_status"]] = [float("nan"), "different compound"]
    return lookups, notes


def main():
    literature = data.build_modelling_table(
        data.load_literature_data("data/compound_boiling_points_from_literature.xlsx"), data.load_pubchem_data())
    lookups, lookup_notes = verified_nist_lookups(literature)
    table = audit.build_label_audit(literature, lookups, KNOWN_ERRORS, notes={**NOTES, **lookup_notes},
                                    published=published_values())
    table.to_csv(AUDIT_CSV, index=False)
    excluded = table["exclude"].sum()
    print(table.groupby(["category", "exclude"]).size().to_string())
    print(f"{excluded} of {len(literature)} labels excluded -> {len(literature) - excluded} measured labels; "
          f"written to {AUDIT_CSV}")


if __name__ == "__main__":
    main()
