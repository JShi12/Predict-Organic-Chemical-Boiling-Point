"""Screen every literature label against PubChem's boiling-point annotations
(writes data/pubchem_boiling_points.csv).

PubChem collects published boiling points from many sources (HSDB, the
Merck Index, suppliers...), including values measured at reduced pressure.
The label audit (scripts/audit_labels.py) applies its reduced-pressure rule
to every value parsed here, so the check covers every label, not only the
ones a model flagged.

Two steps:
1. fetch: PUG View "Boiling Point" annotations for each compound's CID,
   cached as raw JSON in data/cache/pubchem_boiling_point/ (not
   committed). A 404 (no annotation) is cached; any other failure is not,
   so it is retried on the next run. PubChem asks for at most 5 requests
   per second; this script makes about 3.
2. parse: one row per temperature found in an annotation, with its pressure
   if one is stated (annotations.parse_boiling_point).

Usage:
    python scripts/screen_pubchem_boiling_points.py
"""
import json
import os
import time

import pandas as pd
import requests

from boiling_point import annotations, data

OUT_CSV = "data/pubchem_boiling_points.csv"
CACHE_DIR = "data/cache/pubchem_boiling_point"
URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/{cid}/JSON?heading=Boiling%20Point"
RECORD_URL = "https://pubchem.ncbi.nlm.nih.gov/compound/{cid}#section=Boiling-Point"
DELAY = 0.3


def literature_compounds() -> pd.DataFrame:
    lit = data.build_modelling_table(
        data.load_literature_data("data/compound_boiling_points_from_literature.xlsx"), data.load_pubchem_data())
    cids = pd.read_csv(data.PUBCHEM_SUBSET_PATH, usecols=["cid", "cmpdname"])
    out = lit[["cmpdname", "boiling_point_kelvin"]].merge(cids, on="cmpdname", how="left")
    if out["cid"].isna().any():
        raise ValueError(f"no CID for {out.loc[out['cid'].isna(), 'cmpdname'].tolist()}")
    return out.astype({"cid": int})


def fetch(cids) -> None:
    os.makedirs(CACHE_DIR, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = "boiling-point-label-audit/1.0"
    for i, cid in enumerate(cids):
        path = f"{CACHE_DIR}/cid_{cid}.json"
        if os.path.exists(path):
            continue
        try:
            r = session.get(URL.format(cid=cid), timeout=30)
        except requests.RequestException as e:
            print(f"CID {cid}: {e} (will retry next run)")
            continue
        if r.status_code == 200:
            with open(path, "w") as f:
                f.write(r.text)
        elif r.status_code == 404:
            with open(path, "w") as f:
                json.dump({"status": 404}, f)
        else:
            print(f"CID {cid}: HTTP {r.status_code} (will retry next run)")
        time.sleep(DELAY)
        if i % 200 == 0:
            print(f"{i} of {len(cids)} fetched", flush=True)


def information(record: dict):
    """Every Information item under a 'Boiling Point' heading."""
    for section in record.get("Section", []):
        if section.get("TOCHeading") == "Boiling Point":
            yield from section.get("Information", [])
        yield from information(section)


def parse_cached(compounds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in compounds.itertuples():
        path = f"{CACHE_DIR}/cid_{c.cid}.json"
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path}: fetch incomplete, run the script again")
        with open(path) as f:
            doc = json.load(f)
        if "Record" not in doc:
            continue
        sources = {ref["ReferenceNumber"]: ref for ref in doc["Record"].get("Reference", [])}
        for info in information(doc["Record"]):
            value = info.get("Value", {})
            text = " ".join(s["String"] for s in value.get("StringWithMarkup", []))
            if not text and "Number" in value:
                text = " ".join(str(n) for n in value["Number"]) + " " + value.get("Unit", "")
            source = sources.get(info.get("ReferenceNumber"), {})
            parsed = annotations.parse_boiling_point(text)
            base = {"cmpdname": c.cmpdname, "cid": c.cid, "label": c.boiling_point_kelvin,
                    "source": source.get("SourceName", ""), "source_url": source.get("URL", ""),
                    "record_url": RECORD_URL.format(cid=c.cid), "annotation": text}
            if not parsed:
                rows.append({**base, "t_low_k": None, "t_high_k": None, "pressure_mmhg": None})
            for t_low, t_high, pressure in parsed:
                rows.append({**base, "t_low_k": t_low, "t_high_k": t_high, "pressure_mmhg": pressure})
    return pd.DataFrame(rows)


def main():
    compounds = literature_compounds()
    fetch(compounds["cid"].unique().tolist())
    table = parse_cached(compounds)
    table.to_csv(OUT_CSV, index=False)
    with_value = table.dropna(subset=["t_low_k"])
    reduced = with_value[with_value["pressure_mmhg"] <= annotations.REDUCED_PRESSURE_MAX_MMHG]
    print(f"{compounds['cid'].nunique()} compounds; {table['cmpdname'].nunique()} with a boiling-point annotation; "
          f"{len(table)} rows, {table['t_low_k'].isna().sum()} not parsed; "
          f"{reduced['cmpdname'].nunique()} compounds with a value at <= "
          f"{annotations.REDUCED_PRESSURE_MAX_MMHG:.0f} mmHg; written to {OUT_CSV}")


if __name__ == "__main__":
    main()
