"""Name resolution for the assistant (assistant/resolve.py). PubChem answers
come from responses recorded once by scripts/record_pubchem_fixtures.py;
network failures are simulated."""
import json
from pathlib import Path

import pandas as pd
import pytest
import requests

from boiling_point.assistant import resolve

FIXTURES = Path(__file__).parent / "fixtures" / "assistant" / "pubchem"


@pytest.fixture(scope="module")
def resolver():
    return resolve.Resolver(resolve.local_names(), cache_dir=FIXTURES, offline=True)


def smiles_of(result):
    return {c["smiles"] for c in result.candidates}


@pytest.mark.parametrize("name, stripped", [
    ("2-Butanol", "butanol"), ("pent-2-ene", "pentene"), ("(E)-4-Undecene", "undecene"),
    ("cis-2-Butene-1,4-diol", "butenediol"), ("2,2,4-Trimethylpentane", "trimethylpentane"),
    ("hex-1-en-3-ol", "hexenol"), ("N,N-diethylhexadecylamine", "n,n-diethylhexadecylamine"),
])
def test_strip_locants(name, stripped):
    assert resolve.strip_locants(name) == stripped


def test_bare_chain_names_are_ambiguous(resolver):
    r = resolver.resolve("butanol")
    assert r.status == resolve.AMBIGUOUS and r.smiles is None
    assert {"CCCCO", "CCC(C)O"} <= smiles_of(r)
    assert len(resolver.resolve("Hexene").candidates) >= 2


def test_a_locant_resolves(resolver):
    r = resolver.resolve("1-butanol")
    assert (r.status, r.smiles, r.inchikey) == (resolve.RESOLVED, "CCCCO", "LRHPLDYGYMQRHN-UHFFFAOYSA-N")


def test_pubchem_match_with_a_locant_the_query_lacks_is_ambiguous(resolver):
    # PubChem answers "propanol" with 1-propanol; 2-propanol is stored locally as "Isopropanol"
    r = resolver.resolve("propanol")
    assert r.status == resolve.AMBIGUOUS and "CCCO" in smiles_of(r) and "locant" in r.reason


def test_pubchem_synonym_resolves(resolver):
    r = resolver.resolve("isopropanol")
    assert (r.status, r.smiles, r.source) == (resolve.RESOLVED, "CC(C)O", "PubChem (name)")


def test_unknown_name_offers_local_near_matches(resolver):
    r = resolver.resolve("xylene")              # PubChem's name search answers 404
    assert r.status == resolve.NOT_FOUND and r.reason == "no compound with this name"
    assert len(r.candidates) == 3 and all("xylene" in c["name"].lower() for c in r.candidates)


def test_identifiers(resolver):
    assert resolver.resolve("LRHPLDYGYMQRHN-UHFFFAOYSA-N").source == "InChIKey (local data)"
    caffeine = resolver.resolve("RYYVLZVUVIJVGH-UHFFFAOYSA-N")
    assert (caffeine.status, caffeine.source, caffeine.name) == (resolve.RESOLVED, "PubChem (InChIKey)", "Caffeine")
    inchi = resolver.resolve("InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3")
    assert (inchi.smiles, inchi.name) == ("CCO", "Ethanol")
    smiles = resolver.resolve("OCC")
    assert (smiles.smiles, smiles.source, smiles.name) == ("CCO", "SMILES", "Ethanol")
    assert resolver.resolve("InChI=1S/garbage").status == resolve.NOT_FOUND


@pytest.mark.parametrize("query, reason", [
    ("CCO.O", "mixture"), ("[Na+].[Cl-]", "mixture"), ("C[NH3+]", "charged"), ("CC(=O)[O-]", "charged"),
])
def test_mixtures_salts_and_ions_are_not_supported(resolver, query, reason):
    r = resolver.resolve(query)
    assert r.status == resolve.NOT_SUPPORTED and reason in r.reason


@pytest.mark.parametrize("query", ["C[N+](=O)[O-]", "[O-][O+]=O"])
def test_charge_separated_neutral_molecules_resolve(resolver, query):
    assert resolver.resolve(query).status == resolve.RESOLVED


def test_stereo_named_compound_keeps_its_stereo(resolver):
    assert resolver.resolve("(E)-4-Undecene").smiles == "CCC/C=C/CCCCCC"


def test_one_name_for_several_stereoisomers_resolves_without_stereo():
    local = pd.DataFrame({"name": ["2-Hexene", "2-Hexene"], "smiles": ["C/C=C/CCC", "C/C=C\\CCC"]})
    r = resolve.Resolver(local, cache_dir=FIXTURES, offline=True).resolve("2-hexene")
    assert (r.status, r.smiles) == (resolve.RESOLVED, "CC=CCCC")


class FakeSession:
    def __init__(self, status=None, payload=None, error=False):
        self.status, self.payload, self.error, self.calls = status, payload, error, 0

    def get(self, url, timeout):
        self.calls += 1
        if self.error:
            raise requests.ConnectionError("down")
        response = type("Response", (), {})()
        response.status_code, response.json = self.status, lambda: self.payload
        return response


def test_network_errors_are_reported_not_cached(tmp_path, resolver):
    local = pd.DataFrame({"name": ["Ethanol"], "smiles": ["CCO"]})
    session = FakeSession(error=True)
    r = resolve.Resolver(local, cache_dir=tmp_path, session=session).resolve("propan-2-ol")
    assert r.status == resolve.ERROR and session.calls == 1 and not list(tmp_path.iterdir())


def test_answers_are_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(resolve.time, "sleep", lambda s: None)
    local = pd.DataFrame({"name": ["Ethanol"], "smiles": ["CCO"]})
    payload = {"PropertyTable": {"Properties": [{"CID": 3776, "SMILES": "CC(C)O", "InChIKey":
                                                  "KFZMGEQAYNKOFK-UHFFFAOYSA-N", "Title": "Isopropyl Alcohol"}]}}
    session = FakeSession(200, payload)
    for _ in range(2):
        r = resolve.Resolver(local, cache_dir=tmp_path, session=session).resolve("propan-2-ol")
        assert (r.status, r.smiles) == (resolve.RESOLVED, "CC(C)O")
    assert session.calls == 1 and len(list(tmp_path.iterdir())) == 1
    missing = FakeSession(404)
    for _ in range(2):
        assert resolve.Resolver(local, cache_dir=tmp_path, session=missing).resolve("nonsensol").status == resolve.NOT_FOUND
    assert missing.calls == 1


def test_offline_without_a_recorded_answer(resolver):
    r = resolver.resolve("unobtainium alcohol")
    assert r.status == resolve.NOT_FOUND and "offline" in r.reason


def test_fixtures_hold_only_pubchem_answers():
    files = list(FIXTURES.glob("*.json"))
    assert len(files) >= 6
    for f in files:
        d = json.loads(f.read_text())
        assert d["url"].startswith(resolve.PUBCHEM) and d["status"] in (200, 404)
