"""The assistant's three tools as plain functions that return JSON-ready
dicts. server.py exposes them over MCP; the evaluation calls them directly.

Every number is rounded here (half-up): temperatures to 0.1 K and 0.1 °C,
probabilities and similarities to 0.01. Units are converted here too, so the
client never does arithmetic on a number it reports.
"""
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
from rdkit import Chem

from . import deployed as deployed_mod
from . import measured, resolve, search, sources

QUANTITY = "normal boiling point at 1 atm (101.325 kPa)"
DO_NOT_ESTIMATE = ("Do not estimate this compound's boiling point from these analogues or from general knowledge: "
                   "it is outside the range where the model was tested. The analogues show how similar the nearest "
                   "training compounds are; their boiling points are left out so that none is read as an estimate.")
FLAGGED_WARNING = ("This value is not a reliable measurement: do not report it as the boiling point; give the reason "
                   "instead, and the measured value of any variant or the model's estimate if one is given.")
MODELS_DISAGREE = ("The models disagree: the full model's estimate fell outside the interval from the cross-validation "
                   "models, so the estimate given is the interval's midpoint; treat it with extra caution.")


def _round(x, places: int):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


def temperature(value_k):
    """{"kelvin", "celsius"}, each rounded to 0.1, the Celsius value converted exactly before rounding."""
    if value_k is None:
        return None
    k = Decimal(repr(float(value_k)))
    tenth = Decimal("0.1")
    return {"kelvin": float(k.quantize(tenth, ROUND_HALF_UP)),
            "celsius": float((k - Decimal("273.15")).quantize(tenth, ROUND_HALF_UP))}


def prob(x):
    return _round(x, 2)


def _compact(d: dict) -> dict:
    return {k: v for k, v in d.items() if v is not None and v != [] and v != ""}


def _has_isotopes(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    return mol is not None and any(a.GetIsotope() for a in mol.GetAtoms())


class Assistant:
    """offline: no network (PubChem and NIST answers only from the caches).
    hidden: InChIKeys whose records the measured index leaves out (the
    evaluation hides a held-out fold this way). pool: the range search's
    candidates (default data/assistant/candidate_pool.csv)."""

    def __init__(self, offline: bool = False, model_dir=None, index_path=None, hidden=(), cache_dir=None, pool=None,
                 deployed=None):
        cache_dir = sources.CACHE_DIR if cache_dir is None else cache_dir
        self.deployed = deployed or deployed_mod.load(sources.MODEL_DIR if model_dir is None else model_dir)
        live = measured.LiveNist(cache_dir / "nist", offline=offline)
        self.index = measured.MeasuredIndex(index_path, hidden=hidden, live=live)
        self.resolver = resolve.Resolver(resolve.local_names(index_path), cache_dir=cache_dir / "pubchem",
                                         offline=offline)
        self.search = search.RangeSearch(self.deployed.predictor, self.index.measured_table(), pool)

    # --- resolve_compound -------------------------------------------------------------

    def resolve_compound(self, query: str) -> dict:
        r = self.resolver.resolve(query)
        return _compact({"query": query, "status": r.status, "name": r.name, "smiles": r.smiles,
                         "inchikey": r.inchikey, "resolved_by": r.source, "candidates": r.candidates,
                         "reason": r.reason,
                         "next_step": "ask the user which compound they mean" if r.candidates else None})

    # --- get_boiling_point ---------------------------------------------------------------

    def prediction(self, smiles: str, check=None) -> dict:
        """The model's answer for one in-domain structure."""
        check = check or self.deployed.checker.check(smiles)
        p = self.deployed.predictor.predict_smiles([smiles])
        out = {"estimate": temperature(p.estimate[0]),
               "interval_90": {"lower": temperature(p.lower[0]), "upper": temperature(p.upper[0])},
               "similarity_to_training": prob(check.similarity_value), "family": check.family,
               "nearest_training_analogues": self._analogues(check),
               "method": ("Ridge + XGBoost + MLP ensemble on size, shape and functional-group descriptors; 90% "
                          "interval by per-family cross-validation conformal prediction (CV+)")}
        if p.models_disagree[0]:
            out["warning"] = MODELS_DISAGREE
        return out

    @staticmethod
    def _analogues(check) -> list:
        return [{"name": a["name"], "smiles": a["smiles"], "boiling_point": temperature(a["boiling_point_kelvin"]),
                 "similarity": prob(a["similarity"])} for a in check.analogues]

    @staticmethod
    def _outside_domain_analogues(check) -> list:
        """Names and similarities only: in the end-to-end evaluation, the
        client repeated the analogues' boiling points in 5 of 6 outside-domain
        answers despite the warning not to estimate from them."""
        return [{"name": a["name"], "smiles": a["smiles"], "similarity": prob(a["similarity"])}
                for a in check.distinct_analogues]

    def _variants(self, r) -> list:
        out = []
        for e in self.index.variants(r.inchikey):
            relation = "isotopic variant" if _has_isotopes(e.smiles) or _has_isotopes(r.smiles) else "stereoisomer"
            out.append(_compact({"name": e.name, "smiles": e.smiles, "relation": relation, "status": e.status,
                                 "boiling_point": temperature(e.value_k), "source": e.source,
                                 "notes": e.notes or None,
                                 "reason": e.literature["category"] if e.status != measured.MEASURED and e.literature
                                 else None}))
        return out

    def get_boiling_point(self, query: str) -> dict:
        r = self.resolver.resolve(query)
        if r.status != resolve.RESOLVED:
            return self.resolve_compound(query)
        entry = self.index.entry(r.inchikey, r.smiles)
        out = {"query": query, "quantity": QUANTITY,
               "compound": _compact({"name": (entry.name if entry else None) or r.name, "smiles": r.smiles,
                                     "inchikey": r.inchikey, "resolved_by": r.source})}
        variants = self._variants(r)
        if entry is not None and entry.status == measured.MEASURED:
            out.update(self._measured(entry))
        else:
            check = self.deployed.checker.check(r.smiles)
            if entry is not None:
                out.update(self._unmeasured_label(entry))
            if check.in_domain:
                out.setdefault("status", "predicted")
                out["prediction"] = self.prediction(r.smiles, check)
            else:
                out.setdefault("status", "outside domain")
                out["outside_domain"] = {"reasons": check.reasons,
                                         "nearest_measured_analogues": self._outside_domain_analogues(check),
                                         "warning": DO_NOT_ESTIMATE}
        if variants:
            out["variants"] = variants
            if entry is None:
                out["note"] = ("no value for this exact structure; values for its stereoisomers or isotopic variants "
                               "are listed under variants: give them with their label")
        return out

    def _measured(self, e: measured.Entry) -> dict:
        out = {"status": "measured", "boiling_point": temperature(e.value_k), "source": e.source}
        if e.nist:
            vals = e.nist["values"]
            out["n_measurements"] = e.nist["n_measurements"]
            if len(vals) > 1:
                out["measurement_range"] = {"lowest": temperature(min(vals)), "highest": temperature(max(vals))}
        if e.nist and e.literature:
            out["literature_value"] = _compact({"boiling_point": temperature(e.literature["value_k"]),
                                                "status": e.literature["status"], "source": e.literature["source"]})
        if e.notes:
            out["notes"] = e.notes
        return out

    def _unmeasured_label(self, e: measured.Entry) -> dict:
        lit = e.literature or {}
        if e.status == measured.UNVERIFIED:
            return _compact({"status": measured.UNVERIFIED, "boiling_point": temperature(e.value_k),
                             "source": e.source, "audit_category": lit.get("category"),
                             "audit_evidence": lit.get("evidence"), "notes": e.notes or None})
        nist = e.nist
        return _compact({"status": measured.FLAGGED, "flagged_value": temperature(e.value_k), "source": e.source,
                         "reason": lit.get("category") or (nist or {}).get("plausibility_note"),
                         "evidence": lit.get("evidence"),
                         "nist_value": (_compact({"boiling_point": temperature(nist["value_k"]),
                                                  "n_measurements": nist["n_measurements"],
                                                  "plausibility": nist["plausibility_note"]})
                                        if nist else None),
                         "notes": e.notes or None, "warning": FLAGGED_WARNING})

    # --- find_compounds_in_range -----------------------------------------------------------

    def find_compounds_in_range(self, low: float, high: float, unit: str = "K", families=None,
                                max_heavy_atoms: int = None, include_predicted: bool = False, k: int = 10) -> dict:
        try:
            res = self.search.search(low, high, unit, families, max_heavy_atoms, include_predicted, k)
        except ValueError as e:
            return {"status": "invalid input", "reason": str(e)}
        filters = _compact({"families": sorted(search.check_families(families) or []) or None,
                            "max_heavy_atoms": max_heavy_atoms})
        out = {"status": "ok", "quantity": QUANTITY,
               "range": {"low": temperature(res.low_k), "high": temperature(res.high_k), "inclusive": True},
               "filters": filters or "none",
               "measured": {
                   "searched": (f"{res.n_measured_searched} structures with a measured value (literature labels "
                                "that passed the label audit, and NIST WebBook values)"),
                   "count": res.n_measured_hits,
                   "shown": len(res.measured),
                   "compounds": [_compact({"name": r.name, "smiles": r.smiles, "boiling_point": temperature(r.value_k),
                                           "source": r.source, "family": r.family, "notes": r.notes or None})
                                 for r in res.measured.itertuples()],
                   "left_out": ("literature values flagged by the label audit (e.g. estimates) or unverified; ask "
                                "get_boiling_point about a specific compound to see them")}}
        if res.n_measured_hits > len(res.measured):
            out["measured"]["note"] = (f"showing the {len(res.measured)} lowest-boiling of {res.n_measured_hits} "
                                       "hits; narrow the range or add filters to see others")
        if include_predicted:
            out["predicted"] = {
                "searched": (f"{res.n_candidates_searched} unmeasured candidate structures from a PubChem subset "
                             f"that pass the validated-domain check ({res.n_pool_measured} candidates with a "
                             "measured value are listed above instead, if in range)"),
                "ranked_by": res.ranking,
                "candidates": [self._candidate(r) for r in res.predicted.itertuples()]}
            if res.ranking == search.DISTANCE_RANKING:
                out["predicted"]["note"] = ("P(in range) is not reported for ranges this narrow: its calibration "
                                            "was checked only for wider ranges")
            if len(res.predicted) and res.predicted["p_in_range"].max() < 0.5:
                out["predicted"]["note"] = ("even the best candidates are more likely to boil outside the range than "
                                            "inside it")
        out["not_covered"] = search.COVERAGE
        out["scope"] = search.SCOPE
        return out

    @staticmethod
    def _candidate(r) -> dict:
        return _compact({
            "name": r.name, "smiles": r.smiles, "family": r.family,
            "estimate": temperature(r.estimate_k),
            "interval_90": {"lower": temperature(r.lower_k), "upper": temperature(r.upper_k)},
            "p_in_range": prob(r.p_in_range), "similarity_to_training": prob(r.similarity),
            "warning": MODELS_DISAGREE if r.models_disagree else None,
            "literature_note": (f"its literature label was excluded by the label audit ({r.audit_category})"
                                if r.audit_category else None)})
