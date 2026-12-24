"""Record the structure behind every NIST ID the project uses (writes data/nist_structures.csv).

The NIST boiling points were found by searching NIST WebBook by compound
*name* (nist_scraper.lookup_boiling_point takes the first hit). The
structures they are modelled with come from joining that name to PubChem.
A name can mean different compounds in the two databases: NIST's
"Butanediol" (C110634) is 1,4-butanediol, while the PubChem row of that
name is 1,1-butanediol. So this script fetches NIST's own InChI for:
- every row of the representation study's NIST test set (both rounds; the
  lookup files record their NIST IDs);
- the label audit's NIST lookups that found a boiling point
  (data/nist_audit_lookups.csv). That file recorded no ID, so the name
  search is repeated to recover it, and the boiling points are fetched
  again to confirm the search still finds the same compound;
- the uncertainty-only round's 4 hits (perfluorinated compounds outside the
  test set), which the assistant serves as measured values.

A few NIST pages give no InChI. For those, the structure comes from PubChem
by the compound's CAS Registry Number (NIST's ID is "C" plus the CAS digits),
used only when PubChem maps that CAS number to a single structure;
structure_source records which source each row's structure came from.

scripts/build_representation_splits.py and scripts/audit_labels.py compare
these structures with the name-joined ones.

Network and resumable: rows already recorded are skipped, except failed
requests, which are retried rather than stored as "no structure". Respects
NIST's 5-second crawl delay (~20 minutes in all).

Usage:
    python scripts/verify_nist_structures.py
"""
import csv
import os
import time

import nistchempy as nist
import pandas as pd
import requests

from boiling_point import nist_scraper

OUT_CSV = "data/nist_structures.csv"
FIELDS = ["use", "cmpdname", "nist_id", "nist_name", "nist_tb_median", "status", "structure_source", "inchi",
          "inchikey"]
PUBCHEM_CAS_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{cas}/property/InChI,InChIKey/JSON"
NIST_HEURISTIC_LOOKUPS_CSV = "data/nist_boiling_points_targeted.csv"
NIST_HEURISTIC_CSV = "data/compound_boiling_points_from_nist.csv"
NIST_FEASIBILITY_CSV = "data/nist_boiling_points_feasibility_aware.csv"
NIST_AUDIT_LOOKUPS_CSV = "data/nist_audit_lookups.csv"
NIST_UNCERTAINTY_CSV = "data/nist_boiling_points_uncertainty_only.csv"
DELAY = nist_scraper.CRAWL_DELAY_SECONDS


def study_rows() -> pd.DataFrame:
    """The NIST test set's names and IDs, in the order build_representation_splits uses."""
    ids = pd.concat([pd.read_csv(NIST_HEURISTIC_LOOKUPS_CSV), pd.read_csv(NIST_FEASIBILITY_CSV)])
    ids = ids[ids["status"] == "found"].drop_duplicates("cmpdname")[["cmpdname", "nist_id"]]
    heuristic = pd.read_csv(NIST_HEURISTIC_CSV)[["cmpdname"]]
    feasibility = pd.read_csv(NIST_FEASIBILITY_CSV).query("status == 'found'")[["cmpdname"]]
    names = pd.concat([heuristic, feasibility], ignore_index=True)
    rows = names.merge(ids, on="cmpdname", how="left")
    if rows["nist_id"].isna().any():
        raise ValueError(f"no NIST ID for {rows.loc[rows['nist_id'].isna(), 'cmpdname'].tolist()}")
    return rows.assign(use="study NIST test set")


def audit_rows() -> pd.DataFrame:
    lookups = pd.read_csv(NIST_AUDIT_LOOKUPS_CSV)
    return lookups[lookups["nist_status"] == "found"][["cmpdname"]].assign(use="label audit", nist_id="")


def uncertainty_rows() -> pd.DataFrame:
    """The uncertainty-only round's hits (outside the NIST test set; served by the assistant)."""
    lookups = pd.read_csv(NIST_UNCERTAINTY_CSV)
    return lookups[lookups["status"] == "found"][["cmpdname", "nist_id"]].assign(use="uncertainty-only round")


def structure(nist_id: str):
    """(name, InChI, InChIKey, status) of a NIST compound page."""
    compound = nist.get_compound(nist_id)
    time.sleep(DELAY)
    if compound is None:
        return "", "", "", "not_found"
    if not compound.inchi:
        return compound.name or "", "", "", "no_inchi"
    return compound.name or "", compound.inchi, compound.inchi_key or "", "found"


def cas_number(nist_id: str) -> str:
    """NIST IDs for CAS-registered compounds are 'C' + the CAS digits: C110634 -> 110-63-4."""
    d = nist_id[1:]
    return f"{d[:-3]}-{d[-3:-1]}-{d[-1]}"


def pubchem_by_cas(nist_id: str):
    """(InChI, InChIKey) if PubChem maps the CAS number to one structure, else None."""
    if not (nist_id.startswith("C") and nist_id[1:].isdigit()):
        return None
    r = requests.get(PUBCHEM_CAS_URL.format(cas=cas_number(nist_id)), timeout=30)
    time.sleep(0.3)                                  # PubChem asks for at most 5 requests per second
    if r.status_code != 200:
        return None
    found = {(p["InChI"], p["InChIKey"]) for p in r.json()["PropertyTable"]["Properties"]}
    return found.pop() if len(found) == 1 else None


def fill_from_pubchem() -> None:
    """Structures from PubChem by CAS for rows whose NIST page has no InChI."""
    table = pd.read_csv(OUT_CSV, dtype=str).fillna("")
    todo = (table["status"] == "no_inchi") & (table["inchi"] == "")
    for i in table.index[todo]:
        found = pubchem_by_cas(table.loc[i, "nist_id"])
        if found:
            table.loc[i, ["inchi", "inchikey", "structure_source"]] = [*found, "PubChem (by CAS RN)"]
    table.to_csv(OUT_CSV, index=False)


def main():
    todo = pd.concat([study_rows(), audit_rows(), uncertainty_rows()], ignore_index=True)
    done = set()
    if os.path.exists(OUT_CSV):
        previous = pd.read_csv(OUT_CSV, dtype=str).fillna("")
        kept = previous[~previous["status"].str.startswith("error")]
        kept.to_csv(OUT_CSV, index=False)        # failed requests are retried, not kept
        done = set(zip(kept["use"], kept["cmpdname"]))
    with open(OUT_CSV, "a", newline="") as f:
        writer = csv.writer(f)
        if not done:
            writer.writerow(FIELDS)
        for r in todo.itertuples():
            if (r.use, r.cmpdname) in done:
                continue
            nist_id, median = r.nist_id, ""
            try:
                if r.use == "label audit":
                    nist_id = nist_scraper.resolve_compound_id(r.cmpdname) or ""
                    time.sleep(DELAY)
                    if nist_id:
                        values = nist_scraper.fetch_boiling_point(nist_id)
                        time.sleep(DELAY)
                        median = round(sorted(values)[len(values) // 2], 2) if values else ""
                if nist_id:
                    name, inchi, key, status = structure(nist_id)
                else:
                    name, inchi, key, status = "", "", "", "not_found"
            except Exception as e:     # keep going; the row is retried on the next run
                name, inchi, key, status = "", "", "", f"error:{e}"
            source = "NIST WebBook" if inchi else ""
            writer.writerow([r.use, r.cmpdname, nist_id, name, median, status, source, inchi, key])
            f.flush()
            print(r.use, r.cmpdname, nist_id, status, flush=True)
    fill_from_pubchem()
    out = pd.read_csv(OUT_CSV)
    print(out.groupby(["use", "status", "structure_source"], dropna=False).size().to_string())


if __name__ == "__main__":
    main()
