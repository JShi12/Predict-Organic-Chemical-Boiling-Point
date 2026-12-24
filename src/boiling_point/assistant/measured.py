"""The measured-value index: what is known about a structure's normal boiling
point, from data/assistant/measured_index.csv (scripts/build_measured_index.py)
and, for structures without a committed NIST result, a live NIST lookup.

Answer for one structure (InChIKey):
- a NIST value that passes the plausibility check is the measured value
  (median of NIST's measurements, with their number and spread); the
  literature label is shown alongside, with a note where they differ by more
  than the 90th percentile of |label - NIST median| in the noise-floor sample
  (data/nist_noise_floor_lookups.csv);
- otherwise a verified literature label is the measured value;
- a kept-but-unverified label is a "literature value, unverified";
- an audit-excluded label, or a NIST value that fails the plausibility check,
  is "flagged", never measured.
"""
import datetime
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from rdkit import Chem

from .. import audit, families, nist_scraper
from . import sources

MEASURED, UNVERIFIED, FLAGGED = "measured", "literature value, unverified", "flagged"
DISAGREE_QUANTILE = 0.9
HYDROCARBON_MARGIN = 80.0


def disagreement_threshold():
    """(90th percentile of |label - NIST median| in the noise-floor sample, its size)."""
    nf = pd.read_csv(sources.NIST_NOISE_FLOOR_CSV)
    found = nf[nf["status"] == "found"]
    return float((found["label"] - found["nist_median"]).abs().quantile(DISAGREE_QUANTILE)), len(found)


def plausibility(smiles: str, value: float):
    """(plausible, note) under the label audit's implausible-hydrocarbon rule."""
    c = audit.hydrocarbon_carbon_count(smiles)
    ref = audit.N_ALKANE_TB.get(c) if c else None
    if ref is not None and ref - value > HYDROCARBON_MARGIN:
        return False, f"{ref - value:.1f} K below the C{c} n-alkane ({ref} K)"
    return True, ""


def _values(text) -> list:
    return [float(v) for v in str(text).split(";") if v not in ("", "nan")]


@dataclass
class Entry:
    status: str
    value_k: float
    source: str
    name: str
    smiles: str
    inchikey: str
    nist: dict = None
    literature: dict = None
    notes: list = field(default_factory=list)


class LiveNist:
    """NIST lookups by InChI for structures without a committed NIST result,
    cached in data/assistant_cache/nist/ (gitignored). Successful lookups and
    confirmed negatives (not in NIST, or no boiling point) are cached; network
    errors are not. offline: only the cache is read."""

    def __init__(self, cache_dir=None, offline: bool = False, lookup=None):
        self.cache_dir = sources.CACHE_DIR / "nist" if cache_dir is None else cache_dir
        self.offline = offline
        self.lookup = lookup or nist_scraper.lookup_all_boiling_points_by_inchi

    def get(self, inchikey: str, smiles: str):
        path = self.cache_dir / f"{inchikey}.json"
        if path.exists():
            return json.loads(path.read_text())
        if self.offline:
            return None
        inchi = Chem.MolToInchi(Chem.MolFromSmiles(smiles))
        nist_id, values, status = self.lookup(inchi)
        record = {"inchikey": inchikey, "inchi": inchi, "nist_id": nist_id or "", "values": list(values),
                  "status": status.split(":")[0], "retrieved": datetime.date.today().isoformat()}
        if record["status"] in ("found", "not_found", "no_boiling_point"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record))
        return record


class MeasuredIndex:
    """hidden: InChIKeys whose records are left out (the tool-level
    evaluation hides a held-out fold this way)."""

    def __init__(self, path=None, hidden=(), live: LiveNist = None):
        df = pd.read_csv(sources.MEASURED_INDEX_CSV if path is None else path,
                         dtype={"nist_id": str, "values": str, "category": str, "evidence": str,
                                "plausibility_note": str}).fillna({"nist_id": "", "values": "", "category": "",
                                                                   "evidence": "", "plausibility_note": ""})
        hidden = set(hidden)
        self.records = df[~df["inchikey"].isin(hidden)].reset_index(drop=True)
        self.by_key = {k: g for k, g in self.records.groupby("inchikey", sort=False)}
        self.keys_by_block = self.records.groupby("inchikey14")["inchikey"].unique().to_dict()
        self.threshold, self.threshold_n = disagreement_threshold()
        self.live = live
        self._measured = None

    # --- one structure -----------------------------------------------------------

    def has_nist_result(self, inchikey: str) -> bool:
        g = self.by_key.get(inchikey)
        return g is not None and g["source_type"].isin(["nist", "nist_search"]).any()

    def entry(self, inchikey: str, smiles: str = None, use_live: bool = True):
        """The answer for one structure, or None if nothing is known. A live
        NIST lookup is made only if the structure has no committed NIST result
        and no verified literature label."""
        g = self.by_key.get(inchikey)
        lit = None if g is None else g[g["source_type"] == "literature"]
        verified = lit is not None and (lit["status"] == "verified").any()
        live = None
        if use_live and self.live is not None and smiles and not verified and not self.has_nist_result(inchikey):
            live = self.live.get(inchikey, smiles)
        return self._resolve(g, inchikey, smiles, live)

    def variants(self, inchikey: str) -> list:
        """Answers for the other structures sharing the InChIKey's first block
        (stereoisomers, isotopologues)."""
        keys = [k for k in self.keys_by_block.get(inchikey.split("-")[0], []) if k != inchikey]
        out = [self._resolve(self.by_key[k], k, None, None) for k in keys]
        return [e for e in out if e is not None]

    def _resolve(self, g, inchikey, smiles, live):
        lit_rows = pd.DataFrame() if g is None else g[g["source_type"] == "literature"]
        nist_rows = pd.DataFrame() if g is None else g[g["source_type"] == "nist"]
        nist = [self._nist_record(r) for r in nist_rows.itertuples()]
        if live and live.get("status") == "found" and live.get("values"):
            vals = live["values"]
            ok, note = plausibility(smiles, float(np.median(vals)))
            nist.append({"value_k": float(np.median(vals)), "n_measurements": len(vals), "values": vals,
                         "nist_id": live["nist_id"], "origin": f"NIST WebBook (live lookup by InChI, {live['retrieved']})",
                         "plausible": ok, "plausibility_note": note})
        lit = None
        if len(lit_rows):
            r = lit_rows.iloc[0]
            lit = {"value_k": float(r["value_k"]), "status": r["status"], "category": r["category"],
                   "evidence": r["evidence"], "source": r["origin"]}
        if g is None and not nist:
            return None
        name = (lit_rows["name"].iloc[0] if len(lit_rows) else
                nist_rows["name"].iloc[0] if len(nist_rows) else None)
        smiles = smiles or (g["smiles"].iloc[0] if g is not None else None)
        good = [n for n in nist if n["plausible"]]
        bad = [n for n in nist if not n["plausible"]]
        notes = []
        if good:
            best = max(good, key=lambda n: n["n_measurements"])
            if best["n_measurements"] == 1:
                notes.append("single NIST measurement")
            if lit is not None:
                diff = lit["value_k"] - best["value_k"]
                if lit["status"] == "flagged":
                    notes.append(f"the literature label ({lit['value_k']:.1f} K) was excluded by the label audit: "
                                 f"{lit['category']}")
                elif abs(diff) > self.threshold:
                    notes.append(f"sources disagree: the literature label ({lit['value_k']:.1f} K) differs from NIST "
                                 f"by {diff:+.1f} K; in a check of {self.threshold_n} labels against NIST, 9 in 10 "
                                 f"differed by at most {self.threshold:.1f} K")
            return Entry(MEASURED, best["value_k"], self._nist_source(best), name, smiles, inchikey, best, lit, notes)
        if bad:
            notes += [f"NIST value {n['value_k']:.1f} K fails the plausibility check: {n['plausibility_note']}"
                      for n in bad]
        if lit is not None and lit["status"] == "verified":
            return Entry(MEASURED, lit["value_k"], lit["source"], name, smiles, inchikey, None, lit, notes)
        if lit is not None and lit["status"] == "unverified":
            return Entry(UNVERIFIED, lit["value_k"], lit["source"], name, smiles, inchikey, None, lit, notes)
        if lit is not None:
            return Entry(FLAGGED, lit["value_k"], lit["source"], name, smiles, inchikey, bad[0] if bad else None,
                         lit, notes)
        if bad:
            return Entry(FLAGGED, bad[0]["value_k"], self._nist_source(bad[0]), name, smiles, inchikey, bad[0],
                         None, notes)
        return None                       # only negative NIST searches

    @staticmethod
    def _nist_record(r) -> dict:
        vals = _values(r.values)
        return {"value_k": float(r.value_k), "n_measurements": int(r.n_measurements), "values": vals,
                "nist_id": r.nist_id, "origin": r.origin, "plausible": bool(r.plausible),
                "plausibility_note": r.plausibility_note}

    @staticmethod
    def _nist_source(n) -> str:
        count = f"{n['n_measurements']} measurement" + ("s" if n["n_measurements"] != 1 else "")
        return f"NIST Chemistry WebBook, ID {n['nist_id']} (median of {count}); {sources.NIST_URL.format(nist_id=n['nist_id'])}"

    # --- the range search's measured tier ----------------------------------------------

    def measured_table(self) -> pd.DataFrame:
        """Every structure with a measured value in the committed data (never
        the live cache), with family and heavy-atom count for filters."""
        if self._measured is None:
            rows = []
            for k, g in self.by_key.items():
                e = self._resolve(g, k, None, None)
                if e is not None and e.status == MEASURED:
                    mol = Chem.MolFromSmiles(e.smiles)
                    rows.append({"inchikey": k, "name": e.name, "smiles": e.smiles, "value_k": e.value_k,
                                 "source": e.source, "family": families.assign_family(e.smiles),
                                 "heavy_atoms": mol.GetNumHeavyAtoms(), "ring": mol.GetRingInfo().NumRings() > 0,
                                 "notes": "; ".join(e.notes)})
            self._measured = pd.DataFrame(rows).sort_values(["value_k", "name"]).reset_index(drop=True)
        return self._measured
