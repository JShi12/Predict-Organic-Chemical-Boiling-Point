"""Build the assistant's candidate pool: unmeasured in-domain structures for
range suggestions (find_compounds_in_range with include_predicted).

Starts from the committed PubChem subset (data/pubchem_subset.csv), keeps one
row per structure (InChIKey first block, so stereoisomers count once), drops
every structure in the training set or the NIST external set, and keeps those
the deployed domain gate admits (assistant/domain.py, fitted to the 1,236
training labels). Audit-excluded literature names, mostly Joback labels,
stay in the pool, since their labels aren't measurements, and carry their
audit category. Compounds the NIST lookups find
measured are dropped at run time by the range search, not here.

Writes data/assistant/candidate_pool.csv and prints the counts quoted in the
plan's Facts.

Usage:
    python scripts/build_candidate_pool.py
"""
import pandas as pd
from rdkit import Chem, RDLogger

from boiling_point import data, splits
from boiling_point.assistant import deployed, domain, sources

RDLogger.DisableLog("rdApp.*")


def literature_audit_categories() -> dict:
    audit = pd.read_csv(sources.LABEL_AUDIT_CSV)
    return dict(zip(audit["cmpdname"], audit["category"]))


def main():
    train = sources.load_training()
    nist = pd.read_csv(sources.NIST_EXTERNAL_CSV)
    pub = pd.read_csv(sources.PUBCHEM_SUBSET_CSV).dropna(subset=["isosmiles"])
    pub = pub[pub["isosmiles"].map(lambda s: domain.parse(s) is not None)].copy()
    pub["inchikey"] = pub["isosmiles"].map(lambda s: Chem.MolToInchiKey(Chem.MolFromSmiles(s)))
    pub["inchikey14"] = pub["inchikey"].str.split("-").str[0]
    names = pub.groupby("inchikey14")["cmpdname"].apply(lambda s: "; ".join(dict.fromkeys(s)))
    known = set(train["inchikey14"]) | set(nist["isosmiles"].map(splits.inchikey_connectivity))
    unique = pub.drop_duplicates("inchikey14")
    candidates = unique[~unique["inchikey14"].isin(known)].copy()
    print(f"PubChem subset: {len(pub)} parseable rows, {len(unique)} structures; "
          f"{len(candidates)} not in training or the NIST set")

    checker = deployed.load().checker            # the deployed gate, as config.json records it
    results = [checker.check(s) for s in candidates["isosmiles"]]
    candidates["in_domain"] = [r.in_domain for r in results]
    candidates["family"] = [r.family for r in results]
    candidates["heavy_atoms"] = [r.heavy_atoms for r in results]
    candidates["similarity"] = [r.similarity_value for r in results]
    candidates["at_threshold"] = [r.similarity == domain.SIMILARITY_THRESHOLD for r in results]
    candidates["reasons"] = ["; ".join(r.reasons) for r in results]

    structural = candidates["reasons"].map(lambda r: not any(k in r for k in (
        "fragment", "charged", "radical", "elements", "isotope", "ring", "family")))
    similar = candidates["similarity"] >= float(domain.SIMILARITY_THRESHOLD) - 1e-12
    print(f"neutral, acyclic C/H/N/O, one of the four trained families: {int(structural.sum())}; "
          f"of which similarity >= 0.4: {int((structural & similar).sum())}; "
          f"at exactly 2/5: {int((structural & candidates['at_threshold']).sum())}")
    pool = candidates[candidates["in_domain"]].copy()
    pool["names"] = pool["inchikey14"].map(names)
    category = literature_audit_categories()
    pool["audit_category"] = pool["names"].map(
        lambda ns: next((category[n] for n in ns.split("; ") if n in category), ""))
    print(f"POOL (in domain): {len(pool)}; with <= 20 heavy atoms: {int((pool['heavy_atoms'] <= 20).sum())}; "
          f"audit-excluded literature names: {int((pool['audit_category'] != '').sum())}")
    print("pool by family:", pool["family"].value_counts().to_dict())

    sources.CANDIDATE_POOL_CSV.parent.mkdir(parents=True, exist_ok=True)
    cols = ["inchikey14", "inchikey", "cid", "cmpdname", "isosmiles", "names", "family", "heavy_atoms",
            "similarity", "audit_category"]
    pool[cols].round({"similarity": 4}).to_csv(sources.CANDIDATE_POOL_CSV, index=False)
    print(f"written to {sources.CANDIDATE_POOL_CSV.relative_to(sources.ROOT)}")


if __name__ == "__main__":
    main()
