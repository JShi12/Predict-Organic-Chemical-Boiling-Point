"""Range search: compounds whose normal boiling point lies in [low, high].

Measured tier: every structure with a measured value in the committed data
(MeasuredIndex.measured_table: literature labels that passed the audit and
plausible NIST values, including the batch lookup); never the live cache, so
an answer doesn't depend on earlier queries. Flagged and unverified values are
left out: a 345-355 K search would otherwise list n-methyloctan-1-amine at
351.65 K, a label only 10.5 K above a published value at 8 mmHg.

Predicted tier (only if asked): the candidate pool (data/assistant/
candidate_pool.csv, built by scripts/build_candidate_pool.py: PubChem-subset
structures inside the validated domain that are neither training compounds
nor in the NIST external set), minus every structure with a measured value
(compared by InChIKey first block, so a measured stereoisomer counts), ranked
by P(in range). If P isn't reported for ranges this narrow (the calibration
check's min_p_width), candidates whose interval overlaps the range are ranked
by the distance from their estimate to the range's centre instead.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import domain, predictor, sources

KELVIN_OFFSET = 273.15
MAX_MEASURED = 50
MAX_K = 50
P_RANKING, DISTANCE_RANKING = "P(in range)", "distance from the estimate to the range's centre"
COVERAGE = ("Predictions cover only acyclic compounds of C, H, N and O in four families (alkanes, alkenes and "
            "alkynes, alcohols, amines) that resemble the training compounds; rings, aromatics, halogen, sulfur, "
            "phosphorus or boron compounds, ethers without an OH group, esters, ketones, aldehydes, acids, nitriles "
            "and amides are never predicted.")
SCOPE = "Only the normal boiling point (at 1 atm) was considered: not toxicity, cost, availability or other properties."


def normalise_unit(unit: str) -> str:
    u = str(unit).strip().replace("º", "°").replace(" ", "").upper()
    if u in ("K", "KELVIN"):
        return "K"
    if u in ("°C", "C", "DEGC", "CELSIUS", "DEGREESC"):
        return "°C"
    raise ValueError(f"unit must be K or °C, not {unit!r}")


def to_kelvin(value: float, unit: str) -> float:
    return float(value) + (KELVIN_OFFSET if normalise_unit(unit) == "°C" else 0.0)


FAMILIES = tuple(domain.TRAINED_FAMILIES) + ("ether", "ester", "ketone/aldehyde", "carboxylic acid", "amide",
                                              "nitrile/nitro", "halide", "aromatic", "sulfur compound", "other")
ALIASES = {"alkanes": "alkane", "alkene": "alkene/alkyne", "alkenes": "alkene/alkyne", "alkyne": "alkene/alkyne",
           "alkynes": "alkene/alkyne", "alcohol": "alcohol/phenol", "alcohols": "alcohol/phenol",
           "amines": "amine", "ethers": "ether", "esters": "ester", "ketone": "ketone/aldehyde",
           "aldehyde": "ketone/aldehyde", "ketones": "ketone/aldehyde", "aldehydes": "ketone/aldehyde"}


def check_families(fams):
    """The family filter as a set (None: no filter), in families.assign_family's names."""
    if not fams:
        return None
    if isinstance(fams, str):
        fams = [fams]
    out = {ALIASES.get(str(f).strip().lower(), str(f).strip().lower()) for f in fams}
    bad = sorted(out - set(FAMILIES))
    if bad:
        raise ValueError(f"unknown families {bad}; use any of {list(FAMILIES)}")
    return out


@dataclass
class SearchResult:
    low_k: float
    high_k: float
    measured: pd.DataFrame          # hits shown (at most MAX_MEASURED), sorted by boiling point
    n_measured_hits: int            # all hits
    n_measured_searched: int        # structures with a measured value that pass the filters
    predicted: pd.DataFrame = None  # top-k candidates, if asked
    ranking: str = None
    n_candidates_searched: int = 0  # pool structures that pass the filters
    n_pool_measured: int = 0        # pool structures left out because they have a measured value


class RangeSearch:
    def __init__(self, predictor_: predictor.Predictor, measured: pd.DataFrame, pool: pd.DataFrame = None):
        self.predictor = predictor_
        self.measured = measured
        pool = pd.read_csv(sources.CANDIDATE_POOL_CSV) if pool is None else pool
        is_measured = pool["inchikey14"].isin(set(measured["inchikey"].str[:14]))
        self.n_pool_measured = int(is_measured.sum())
        self.pool = pool[~is_measured].reset_index(drop=True)
        self.pred = predictor_.predict_smiles(self.pool["isosmiles"])
        self.samples = predictor_.samples(self.pred)

    def search(self, low: float, high: float, unit: str = "K", families=None, max_heavy_atoms: int = None,
               include_predicted: bool = False, k: int = 10) -> SearchResult:
        lo, hi = to_kelvin(low, unit), to_kelvin(high, unit)
        if not lo < hi:
            raise ValueError("low must be below high")
        if lo < 0:
            raise ValueError("the range lies below absolute zero")
        if not 1 <= int(k) <= MAX_K:
            raise ValueError(f"k must be between 1 and {MAX_K}")
        fams = check_families(families)

        m = self.measured
        keep = np.ones(len(m), dtype=bool)
        if fams:
            keep &= m["family"].isin(fams).to_numpy()
        if max_heavy_atoms:
            keep &= (m["heavy_atoms"] <= max_heavy_atoms).to_numpy()
        hits = m[keep & m["value_k"].between(lo, hi).to_numpy()]
        result = SearchResult(lo, hi, hits.head(MAX_MEASURED).reset_index(drop=True), len(hits), int(keep.sum()))
        if include_predicted:
            self._predict(result, fams, max_heavy_atoms, int(k))
        return result

    def _predict(self, result: SearchResult, fams, max_heavy_atoms, k):
        lo, hi = result.low_k, result.high_k
        keep = np.ones(len(self.pool), dtype=bool)
        if fams:
            keep &= self.pool["family"].isin(fams).to_numpy()
        if max_heavy_atoms:
            keep &= (self.pool["heavy_atoms"] <= max_heavy_atoms).to_numpy()
        rows = np.flatnonzero(keep)
        p = self.pred
        table = pd.DataFrame({
            "name": self.pool["cmpdname"].to_numpy()[rows], "smiles": self.pool["isosmiles"].to_numpy()[rows],
            "inchikey": self.pool["inchikey"].to_numpy()[rows], "family": self.pool["family"].to_numpy()[rows],
            "heavy_atoms": self.pool["heavy_atoms"].to_numpy()[rows],
            "similarity": self.pool["similarity"].to_numpy()[rows],
            "estimate_k": p.estimate[rows], "lower_k": p.lower[rows], "upper_k": p.upper[rows],
            "models_disagree": p.models_disagree[rows],
            "audit_category": self.pool["audit_category"].fillna("").to_numpy()[rows]})
        table["distance_k"] = (table["estimate_k"] - (lo + hi) / 2).abs()
        if self.predictor.p_allowed(lo, hi):
            table["p_in_range"] = predictor.prob_in_range([self.samples[i] for i in rows], lo, hi)
            table = table[table["p_in_range"] > 0].sort_values(["p_in_range", "distance_k", "name"],
                                                                ascending=[False, True, True])
            result.ranking = P_RANKING
        else:
            table["p_in_range"] = np.nan
            table = table[(table["upper_k"] >= lo) & (table["lower_k"] <= hi)].sort_values(["distance_k", "name"])
            result.ranking = DISTANCE_RANKING
        result.predicted = table.head(k).reset_index(drop=True)
        result.n_candidates_searched = len(rows)
        result.n_pool_measured = self.n_pool_measured
