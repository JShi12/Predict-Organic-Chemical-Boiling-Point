"""Names, SMILES, InChI and InChIKeys to one structure.

Order: InChIKey (local structures, then PubChem); InChI; a bare chain name
without a locant (e.g. "butanol"), which is ambiguous if the name with its
locants removed matches two or more local structures; an exact local name; a
SMILES string; then PubChem's name search (PUG REST). A name is ambiguous if
it matches more than one structure, compared by the InChIKey's first block,
so stereo variants alone don't count (the measured index returns every
stereoisomer's value). Ambiguous names return the candidates so the client
can ask the user. Mixtures, salts and charged species are not supported.

PubChem responses are cached in data/assistant_cache/pubchem/ (tests use
responses recorded once by scripts/record_pubchem_fixtures.py); network
errors are reported, never cached.
"""
import difflib
import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from urllib.parse import quote

import pandas as pd
import requests
from rdkit import Chem, RDLogger

from . import sources

PUBCHEM = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound"
PROPERTIES = "SMILES,InChIKey,Title"
INCHIKEY_RE = re.compile(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$")
_STEREO_PREFIX = re.compile(r"^(\((?:[0-9]*[EZRS],?)+\)|\([+-]\)|cis|trans|dl|d|l|rac)-", re.I)
_INFIX_LOCANT = re.compile(r"(?<=[a-z])-\d+(?:,\d+)*-(?=[a-z])")      # pent-2-ene -> pentene
_LOCANT = re.compile(r"(?:(?<=^)|(?<=[\s(,]))\d+(?:,\d+)*-")            # 2-butanol -> butanol

RESOLVED, AMBIGUOUS, NOT_FOUND, NOT_SUPPORTED, ERROR = "resolved", "ambiguous", "not found", "not supported", "error"


def strip_locants(name: str) -> str:
    """'2-Butanol' -> 'butanol', 'pent-2-ene' -> 'pentene', '(E)-4-undecene' -> 'undecene'."""
    s = name.strip().lower()
    while _STEREO_PREFIX.match(s):
        s = _STEREO_PREFIX.sub("", s, count=1)
    s = _INFIX_LOCANT.sub("", s)
    s = _LOCANT.sub("", s)
    return re.sub(r"-+", "-", s).strip("- ")


def has_locant(name: str) -> bool:
    return bool(re.search(r"\d", name))


def _mol(smiles=None, inchi=None):
    RDLogger.DisableLog("rdApp.*")
    try:
        return Chem.MolFromInchi(inchi) if inchi else Chem.MolFromSmiles(smiles)
    finally:
        RDLogger.EnableLog("rdApp.*")


@dataclass
class Resolution:
    status: str
    query: str
    smiles: str = None
    inchikey: str = None
    name: str = None
    source: str = None
    candidates: list = field(default_factory=list)
    reason: str = ""


class Resolver:
    """local: a table of (name, smiles) pairs known locally (literature, NIST,
    PubChem subset, candidate pool)."""

    def __init__(self, local: pd.DataFrame, cache_dir=None, offline: bool = False, session=None):
        self.cache_dir = sources.CACHE_DIR / "pubchem" if cache_dir is None else cache_dir
        self.offline = offline
        self.session = session or requests
        local = local.dropna(subset=["name", "smiles"]).copy()
        local = local[local["smiles"].map(lambda s: _mol(s) is not None)]
        local["inchikey"] = local["smiles"].map(lambda s: Chem.MolToInchiKey(_mol(s)))
        local = local.drop_duplicates(["name", "inchikey"])
        self.by_name = {n: g for n, g in local.groupby(local["name"].str.lower())}
        self.by_stripped = {n: g for n, g in local.groupby(local["name"].map(strip_locants))}
        self.by_key = local.drop_duplicates("inchikey").set_index("inchikey")
        self.names = sorted(self.by_name)

    # --- PubChem ---------------------------------------------------------------------

    def _pubchem(self, path: str):
        """(status code, JSON) for one PUG REST request, cached by URL."""
        url = f"{PUBCHEM}/{path}/property/{PROPERTIES}/JSON"
        cache = self.cache_dir / (hashlib.sha1(url.encode()).hexdigest() + ".json")
        if cache.exists():
            d = json.loads(cache.read_text())
            return d["status"], d["json"]
        if self.offline:
            return None, None
        try:
            r = self.session.get(url, timeout=30)
            time.sleep(0.2)                      # PubChem asks for at most 5 requests per second
        except requests.RequestException:
            return "error", None
        if r.status_code not in (200, 404):
            return "error", None
        payload = r.json() if r.status_code == 200 else None
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"url": url, "status": r.status_code, "json": payload}))
        return r.status_code, payload

    @staticmethod
    def _properties(payload) -> list:
        return [{"name": p.get("Title"), "smiles": p.get("SMILES") or p.get("IsomericSMILES"),
                 "inchikey": p.get("InChIKey"), "cid": p.get("CID")}
                for p in payload["PropertyTable"]["Properties"] if p.get("SMILES") or p.get("IsomericSMILES")]

    # --- resolution -------------------------------------------------------------------

    def _local_name(self, smiles: str, inchikey: str):
        return self.by_key.loc[inchikey, "name"] if inchikey in self.by_key.index else None

    def _finish(self, query, mol, source, name=None) -> Resolution:
        if len(Chem.GetMolFrags(mol)) > 1:
            return Resolution(NOT_SUPPORTED, query, reason="a mixture or salt: give one compound")
        if Chem.GetFormalCharge(mol) != 0:       # net charge: nitro groups and ozone are neutral
            return Resolution(NOT_SUPPORTED, query, reason="a charged species: only neutral compounds are supported")
        smiles, key = Chem.MolToSmiles(mol), Chem.MolToInchiKey(mol)
        return Resolution(RESOLVED, query, smiles, key, name or self._local_name(smiles, key), source)

    @staticmethod
    def _candidates(rows) -> list:
        """One candidate per InChIKey first block. Where one name covers several
        stereoisomers, the candidate is the structure without stereo, so the
        lookup returns every stereoisomer's value instead of picking one."""
        groups = {}
        for r in rows:
            groups.setdefault(r["inchikey"].split("-")[0], []).append(r)
        out = []
        for rs in groups.values():
            r = rs[0]
            smiles, key = r["smiles"], r["inchikey"]
            if len({x["inchikey"] for x in rs}) > 1:
                mol = _mol(smiles)
                Chem.RemoveStereochemistry(mol)
                smiles, key = Chem.MolToSmiles(mol), Chem.MolToInchiKey(mol)
            out.append({"name": r["name"], "smiles": smiles, "inchikey": key})
        return out

    def resolve(self, query: str) -> Resolution:
        q = (query or "").strip()
        if not q:
            return Resolution(NOT_FOUND, q, reason="empty query")
        if INCHIKEY_RE.match(q):
            if q in self.by_key.index:
                return self._finish(q, _mol(self.by_key.loc[q, "smiles"]), "InChIKey (local data)",
                                    self.by_key.loc[q, "name"])
            status, payload = self._pubchem(f"inchikey/{q}")
            if status == 200:
                props = self._properties(payload)
                return self._finish(q, _mol(props[0]["smiles"]), "PubChem (InChIKey)", props[0]["name"])
            return self._unresolved(q, status)
        if q.startswith("InChI="):
            mol = _mol(inchi=q)
            return self._finish(q, mol, "InChI") if mol else Resolution(NOT_FOUND, q, reason="invalid InChI")

        lower = q.lower()
        if not has_locant(q) and lower in self.by_stripped:
            rows = self._candidates(self.by_stripped[lower].to_dict("records"))
            if len(rows) > 1:
                return Resolution(AMBIGUOUS, q, candidates=rows,
                                  reason="a chain name without locants: several positional isomers exist")
        if lower in self.by_name:
            rows = self._candidates(self.by_name[lower].to_dict("records"))
            if len(rows) > 1:
                return Resolution(AMBIGUOUS, q, candidates=rows, reason="this name is used for several structures")
            return self._finish(q, _mol(rows[0]["smiles"]), "local data", rows[0]["name"])
        if " " not in q:
            mol = _mol(q)
            if mol is not None:
                return self._finish(q, mol, "SMILES")

        status, payload = self._pubchem(f"name/{quote(q, safe='')}")
        if status == 200:
            rows = self._candidates(self._properties(payload))
            if len(rows) > 1:
                return Resolution(AMBIGUOUS, q, candidates=rows, reason="PubChem matches several structures")
            title = rows[0]["name"] or ""
            if not has_locant(q) and has_locant(title) and strip_locants(title) == lower:
                local = self.by_stripped.get(lower)
                more = [] if local is None else local.to_dict("records")
                return Resolution(AMBIGUOUS, q, candidates=self._candidates(rows + more),
                                  reason=f"a chain name without locants: PubChem's best match is {title}, but "
                                         "other positional isomers exist; give the locant")
            return self._finish(q, _mol(rows[0]["smiles"]), "PubChem (name)", title)
        return self._unresolved(q, status)

    def _unresolved(self, q, status) -> Resolution:
        near = difflib.get_close_matches(q.lower(), self.names, n=3, cutoff=0.8)
        candidates = self._candidates([r for n in near for r in self.by_name[n].to_dict("records")])
        if status == "error":
            return Resolution(ERROR, q, candidates=candidates, reason="PubChem could not be reached; try a SMILES")
        reason = "not in the local data, and offline" if status is None else "no compound with this name"
        return Resolution(NOT_FOUND, q, candidates=candidates, reason=reason)


def local_names(index_path=None) -> pd.DataFrame:
    """(name, smiles) pairs from every committed local source: the measured
    index (literature labels, NIST records) and the PubChem subset."""
    index = pd.read_csv(sources.MEASURED_INDEX_CSV if index_path is None else index_path, usecols=["name", "smiles"])
    pub = pd.read_csv(sources.PUBCHEM_SUBSET_CSV, usecols=["cmpdname", "isosmiles"]).dropna()
    return pd.concat([index, pub.rename(columns={"cmpdname": "name", "isosmiles": "smiles"})], ignore_index=True)
