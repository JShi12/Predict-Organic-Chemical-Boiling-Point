"""Build the assistant's measured-value index (data/assistant/measured_index.csv).

One row per record, keyed by the structure's InChIKey:
- literature: every literature label (1,588) with its audit status:
  verified (kept, no doubt raised), unverified (kept, but the audit couldn't
  verify it) or flagged (excluded: Joback estimate, reduced-pressure value,
  implausible hydrocarbon, contradicted by NIST, data-entry error);
- nist: every NIST normal-boiling-point value the project has, keyed by
  structure, never by name: the NIST external set (structures verified by
  NIST ID), the uncertainty-only round and the audit's lookups (via
  data/nist_structures.csv), the noise-floor lookups and the assistant's
  batch lookup (both searched by InChI). Each value gets the audit's
  implausible-hydrocarbon check (more than 80 K below the n-alkane with the
  same carbon count; audit.implausible_hydrocarbons); a failing value is kept
  but marked, and the assistant returns it as flagged, never as measured;
- nist_search: definitive negative NIST results (searched by InChI and not
  found, or a NIST page without a boiling point), so the assistant doesn't
  repeat those lookups live.

Usage:
    python scripts/build_measured_index.py
"""
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

from boiling_point.assistant import sources
from boiling_point.assistant.measured import plausibility

RDLogger.DisableLog("rdApp.*")
COLUMNS = ["inchikey", "inchikey14", "name", "smiles", "source_type", "value_k", "n_measurements", "values",
           "nist_id", "origin", "status", "category", "evidence", "plausible", "plausibility_note"]


def key(smiles: str) -> str:
    return Chem.MolToInchiKey(Chem.MolFromSmiles(smiles))


def smiles_from_inchi(inchi: str) -> str:
    return Chem.MolToSmiles(Chem.MolFromInchi(inchi))


def literature_records() -> pd.DataFrame:
    lit = sources.literature_table()
    au = pd.read_csv(sources.LABEL_AUDIT_CSV).set_index("cmpdname")
    status = np.where(~lit["cmpdname"].isin(au.index), "verified",
                      np.where(lit["cmpdname"].map(au["exclude"]).fillna(False).astype(bool), "flagged", "unverified"))
    return pd.DataFrame({
        "inchikey": lit["isosmiles"].map(key), "name": lit["cmpdname"], "smiles": lit["isosmiles"],
        "source_type": "literature", "value_k": lit["boiling_point_kelvin"], "n_measurements": np.nan,
        "values": "", "nist_id": "", "origin": sources.LITERATURE_SOURCE, "status": status,
        "category": lit["cmpdname"].map(au["category"]).fillna(""),
        "evidence": lit["cmpdname"].map(au["evidence"]).fillna("")})


def nist_value_records() -> pd.DataFrame:
    rows = []
    ext = pd.read_csv(sources.NIST_EXTERNAL_CSV)
    for r in ext.itertuples():
        rows.append({"smiles": r.isosmiles, "name": r.cmpdname, "value_k": r.boiling_point_kelvin,
                     "n_measurements": r.n_measurements, "values": "", "nist_id": r.nist_id,
                     "origin": f"NIST WebBook ({r.nist_round} round)"})
    structures = pd.read_csv(sources.NIST_STRUCTURES_CSV).dropna(subset=["inchi"])
    unc = pd.read_csv(sources.NIST_ROUND_CSVS["uncertainty-only"]).query("status == 'found'")
    unc = unc.merge(structures[["nist_id", "inchi"]].drop_duplicates("nist_id"), on="nist_id", how="left")
    missing = unc["inchi"].isna()
    if missing.any():
        print(f"WARNING: no verified structure yet for {unc.loc[missing, 'cmpdname'].tolist()} "
              "(run scripts/verify_nist_structures.py); left out")
    for r in unc[~missing].itertuples():
        rows.append({"smiles": smiles_from_inchi(r.inchi), "name": r.cmpdname, "value_k": r.boiling_point_kelvin,
                     "n_measurements": r.n_measurements, "values": "", "nist_id": r.nist_id,
                     "origin": "NIST WebBook (uncertainty-only round)"})
    aud = pd.read_csv(sources.NIST_AUDIT_CSV).query("nist_status == 'found'")
    aud_struct = structures[structures["use"] == "label audit"].set_index("cmpdname")
    for r in aud.itertuples():
        s = aud_struct.loc[r.cmpdname]
        rows.append({"smiles": smiles_from_inchi(s["inchi"]), "name": r.cmpdname, "value_k": r.nist_tb,
                     "n_measurements": r.nist_n, "values": "", "nist_id": s["nist_id"],
                     "origin": "NIST WebBook (label audit lookup)"})
    train = sources.load_training().set_index("mol_id")
    nf = pd.read_csv(sources.NIST_NOISE_FLOOR_CSV).query("status == 'found'")
    for r in nf.itertuples():
        rows.append({"smiles": train.loc[r.mol_id, "isosmiles"], "name": r.cmpdname, "value_k": r.nist_median,
                     "n_measurements": r.n_measurements, "values": r.nist_values, "nist_id": r.nist_id,
                     "origin": "NIST WebBook (noise-floor lookup by InChI)"})
    if sources.NIST_ASSISTANT_CSV.exists():
        batch = pd.read_csv(sources.NIST_ASSISTANT_CSV).query("status == 'found'")
        for r in batch.itertuples():
            rows.append({"smiles": r.isosmiles, "name": r.cmpdname, "value_k": r.nist_median,
                         "n_measurements": r.n_measurements, "values": r.nist_values, "nist_id": r.nist_id,
                         "origin": f"NIST WebBook (assistant batch lookup by InChI, {r.retrieved})"})
    out = pd.DataFrame(rows)
    out["inchikey"] = out["smiles"].map(key)
    out["source_type"], out["status"], out["category"], out["evidence"] = "nist", "found", "", ""
    # the same NIST compound can come from several lookups: keep the record with every value, else the first
    out["has_values"] = out["values"].fillna("").astype(str) != ""
    out = (out.sort_values("has_values", ascending=False, kind="stable")
           .drop_duplicates(["inchikey", "nist_id"]).drop(columns="has_values"))
    checks = [plausibility(s, v) for s, v in zip(out["smiles"], out["value_k"])]
    out["plausible"] = [c[0] for c in checks]
    out["plausibility_note"] = [c[1] for c in checks]
    return out


def negative_records() -> pd.DataFrame:
    rows = []
    if sources.NIST_ASSISTANT_CSV.exists():
        batch = pd.read_csv(sources.NIST_ASSISTANT_CSV)
        neg = batch[batch["status"].isin(["not_found", "no_boiling_point"])]
        rows += [{"smiles": r.isosmiles, "name": r.cmpdname, "status": r.status, "nist_id": r.nist_id,
                  "origin": f"NIST WebBook (assistant batch lookup by InChI, {r.retrieved})"} for r in neg.itertuples()]
    pub = pd.read_csv(sources.PUBCHEM_SUBSET_CSV).dropna(subset=["isosmiles"]).drop_duplicates("cmpdname")
    pub = pub.set_index("cmpdname")["isosmiles"]
    for round_name, path in sources.NIST_ROUND_CSVS.items():
        d = pd.read_csv(path)
        for r in d[(d["status"] == "no_boiling_point") & d["cmpdname"].isin(pub.index)].itertuples():
            if Chem.MolFromSmiles(pub[r.cmpdname]) is not None:
                rows.append({"smiles": pub[r.cmpdname], "name": r.cmpdname, "status": "no_boiling_point",
                             "nist_id": r.nist_id, "origin": f"NIST WebBook ({round_name} round, by name)"})
    out = pd.DataFrame(rows)
    out["inchikey"] = out["smiles"].map(key)
    out["source_type"], out["value_k"], out["n_measurements"], out["values"] = "nist_search", np.nan, 0, ""
    out["category"], out["evidence"], out["plausible"], out["plausibility_note"] = "", "", True, ""
    return out.drop_duplicates(["inchikey", "status"])


def main():
    lit, nist, neg = literature_records(), nist_value_records(), negative_records()
    lit["plausible"], lit["plausibility_note"] = True, ""
    index = pd.concat([lit, nist, neg], ignore_index=True)
    index["inchikey14"] = index["inchikey"].str.split("-").str[0]
    index["nist_id"] = index["nist_id"].fillna("").astype(str).replace("nan", "")
    index = index[COLUMNS]
    sources.MEASURED_INDEX_CSV.parent.mkdir(parents=True, exist_ok=True)
    index.to_csv(sources.MEASURED_INDEX_CSV, index=False)
    print(index.groupby(["source_type", "status"]).size().to_string())
    bad = nist[~nist["plausible"]]
    print(f"NIST values failing the plausibility check: {len(bad)}")
    print(bad[["name", "value_k", "n_measurements", "plausibility_note", "origin"]].to_string(index=False))
    print(f"{index['inchikey'].nunique()} structures; written to {sources.MEASURED_INDEX_CSV.relative_to(sources.ROOT)}")


if __name__ == "__main__":
    main()
