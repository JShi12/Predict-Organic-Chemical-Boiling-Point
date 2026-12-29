"""Batch NIST lookup for the assistant's measured index.

Searches NIST WebBook by InChI (which pins the structure) for:
- every candidate-pool structure (data/assistant/candidate_pool.csv), and
- every literature label the audit excluded or kept unverified
  (data/label_audit.csv),
unless an earlier lookup already gave a definitive answer: a NIST value keyed
by structure (the NIST external set, data/nist_structures.csv), or a NIST page
found by name in an earlier round or the audit's lookups (with or without a
boiling point). Structures earlier rounds searched only by name and didn't
find are searched again: a failed name search doesn't show NIST lacks them.

Every normal-boiling-point measurement is kept. Written row by row to
data/nist_assistant_lookups.csv and resumable; a network error is retried
once after 30 s and recorded as an error, never as "no boiling point" (a rerun
retries error rows). Respects NIST's 5-second crawl delay (about 10 s per
compound); not affiliated with NIST.

Until December 2026 a search whose InChI NIST lists under several species
(a result list rather than a compound page) was recorded as not_found;
--redo-not-found searches those rows again, in place, with the corrected
lookup.

Usage:
    python scripts/lookup_nist_assistant.py --dry-run   # counts only
    python scripts/lookup_nist_assistant.py
    python scripts/lookup_nist_assistant.py --redo-not-found
"""
import argparse
import csv
import datetime
import os
import time

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

from boiling_point import data, nist_scraper, splits
from boiling_point.assistant import sources

RDLogger.DisableLog("rdApp.*")
FIELDS = ["inchikey14", "inchikey", "cmpdname", "isosmiles", "inchi", "target", "nist_id", "status",
          "n_measurements", "nist_values", "nist_median", "retrieved"]
DEFINITIVE = {"found", "no_boiling_point"}


def literature_smiles() -> pd.DataFrame:
    pubchem = data.load_pubchem_data()
    lit = data.build_modelling_table(data.load_literature_data(
        str(sources.ROOT / "data/compound_boiling_points_from_literature.xlsx")), pubchem)
    return lit[["cmpdname", "isosmiles"]].drop_duplicates("cmpdname")


def earlier_name_statuses() -> dict:
    statuses = {}
    for path in sources.NIST_ROUND_CSVS.values():
        d = pd.read_csv(path)
        for name, status in zip(d["cmpdname"], d["status"].astype(str).str.split(":").str[0]):
            statuses.setdefault(name, set()).add(status)
    audit = pd.read_csv(sources.NIST_AUDIT_CSV)
    for name, status in zip(audit["cmpdname"], audit["nist_status"]):
        statuses.setdefault(name, set()).add(status)
    return statuses


def targets() -> pd.DataFrame:
    pool = pd.read_csv(sources.CANDIDATE_POOL_CSV)
    pool = pool.assign(target="candidate pool", all_names=pool["names"].str.split("; "))
    audit = pd.read_csv(sources.LABEL_AUDIT_CSV).merge(literature_smiles(), on="cmpdname", how="left")
    if audit["isosmiles"].isna().any():
        raise ValueError(f"no structure for {audit.loc[audit['isosmiles'].isna(), 'cmpdname'].tolist()}")
    audit = audit.assign(target="label: " + audit["category"], all_names=audit["cmpdname"].map(lambda n: [n]),
                         inchikey=audit["isosmiles"].map(lambda s: Chem.MolToInchiKey(Chem.MolFromSmiles(s))))
    audit["inchikey14"] = audit["inchikey"].str.split("-").str[0]
    audit["heavy_atoms"] = audit["isosmiles"].map(lambda s: Chem.MolFromSmiles(s).GetNumHeavyAtoms())
    cols = ["inchikey14", "inchikey", "cmpdname", "isosmiles", "target", "all_names", "heavy_atoms"]
    both = pd.concat([pool[cols], audit[cols]], ignore_index=True)
    # one row per structure; a pool structure that is also an audit label keeps both target notes
    both = (both.groupby("inchikey14", sort=False)
            .agg({"inchikey": "first", "cmpdname": "first", "isosmiles": "first", "heavy_atoms": "first",
                  "target": lambda t: " + ".join(dict.fromkeys(t)),
                  "all_names": lambda ns: sorted({n for names in ns for n in names})})
            .reset_index())

    nist = pd.read_csv(sources.NIST_EXTERNAL_CSV)
    structures = pd.read_csv(sources.NIST_STRUCTURES_CSV).dropna(subset=["inchikey"])
    keyed = set(nist["isosmiles"].map(splits.inchikey_connectivity)) | set(structures["inchikey"].str[:14])
    statuses = earlier_name_statuses()
    both["earlier"] = both["all_names"].map(lambda ns: sorted({s for n in ns for s in statuses.get(n, ())}))
    both["definitive"] = both["inchikey14"].isin(keyed) | both["earlier"].map(lambda s: bool(set(s) & DEFINITIVE))
    return both


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--redo-not-found", action="store_true",
                        help="search again every structure recorded as not_found")
    args = parser.parse_args()
    if args.redo_not_found:
        nist_scraper.research_rows(str(sources.NIST_ASSISTANT_CSV))
        return
    t = targets()
    todo = t[~t["definitive"]].sort_values(["heavy_atoms", "inchikey14"], kind="stable")
    print(f"{len(t)} structures ({t['target'].str.contains('candidate pool').sum()} in the pool, "
          f"{t['target'].str.contains('label').sum()} audit labels); "
          f"{int(t['definitive'].sum())} have a definitive earlier NIST result; {len(todo)} to search")
    print("earlier name-search result of those to search:",
          todo["earlier"].map(lambda s: ",".join(s) or "never searched").value_counts().to_dict())
    if args.dry_run:
        return
    out = sources.NIST_ASSISTANT_CSV
    done = set()
    if os.path.exists(out):
        prev = pd.read_csv(out)
        done = set(prev.loc[~prev["status"].astype(str).str.startswith("error"), "inchikey14"])
    write_header = not os.path.exists(out)
    with open(out, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(FIELDS)
        for i, r in enumerate(todo.itertuples(), 1):
            if r.inchikey14 in done:
                continue
            inchi = Chem.MolToInchi(Chem.MolFromSmiles(r.isosmiles))
            nist_id, values, status = nist_scraper.lookup_all_boiling_points_by_inchi(inchi)
            if status.startswith("error"):
                time.sleep(30)
                nist_id, values, status = nist_scraper.lookup_all_boiling_points_by_inchi(inchi)
            median = round(float(np.median(values)), 2) if values else ""
            writer.writerow([r.inchikey14, r.inchikey, r.cmpdname, r.isosmiles, inchi, r.target, nist_id,
                             status.replace("\n", " ")[:200], len(values), ";".join(f"{v:g}" for v in values),
                             median, datetime.date.today().isoformat()])
            f.flush()
            print(f"{i}/{len(todo)} {r.cmpdname}: {status[:60]} {len(values)}", flush=True)


if __name__ == "__main__":
    main()
