"""The assistant's measured-value index (data/assistant/measured_index.csv)
and its live NIST lookups (network mocked)."""
import pandas as pd
import pytest
from rdkit import Chem

from boiling_point.assistant import measured


def key(smiles):
    return Chem.MolToInchiKey(Chem.MolFromSmiles(smiles))


@pytest.fixture(scope="module")
def index():
    return measured.MeasuredIndex()


def test_nist_value_wins_over_an_excluded_label(index):
    e = index.entry(key("CCCCCCC#CCC"), use_live=False)                     # 3-decyne
    assert e.status == measured.MEASURED and e.value_k == 449.0
    assert e.nist["n_measurements"] == 2 and "C2384852" in e.source
    assert e.literature["status"] == "flagged" and any("excluded by the label audit" in n for n in e.notes)


def test_implausible_nist_value_is_flagged_never_measured(index):
    e = index.entry(key("CCCCCCCCC#CCCCCCCCC"), use_live=False)             # 9-octadecyne
    assert e.status == measured.FLAGGED
    assert any("fails the plausibility check" in n for n in e.notes)


def test_kept_but_unverified_label(index):
    e = index.entry(key("CCCCCCCCNC"), use_live=False)                      # n-methyloctan-1-amine
    assert e.status in (measured.UNVERIFIED, measured.MEASURED)            # measured only if NIST has it
    if e.status == measured.UNVERIFIED:
        assert e.value_k == 351.65 and e.literature["category"] == "model-flagged, unverified"


def test_verified_literature_label_is_measured_with_its_source(index):
    e = index.entry(key("CCCCCCO"), use_live=False)                         # 1-hexanol
    assert e.status == measured.MEASURED and "J. Chem. Educ." in e.source


def test_nist_value_comes_from_the_verified_structure_not_the_name(index):
    e = index.entry(key("OCCCCO"), use_live=False)                          # NIST's "Butanediol" is 1,4-butanediol
    assert e.status == measured.MEASURED and e.value_k == pytest.approx(502.88)
    assert index.entry(key("CCCC(O)O"), use_live=False) is None              # not the 1,1-diol the name join gave


def test_stereo_free_query_returns_every_isomer_labelled(index):
    assert index.entry(key("OCC=CCO"), use_live=False) is None
    variants = {v.smiles: v for v in index.variants(key("OCC=CCO"))}
    assert variants["C(/C=C\\CO)O"].status == measured.UNVERIFIED            # cis, 508.15 K
    assert variants["C(/C=C/CO)O"].status == measured.FLAGGED                # trans, a reduced-pressure value


def test_hidden_structures_are_unknown():
    idx = measured.MeasuredIndex(hidden={key("CCCCCCO")})
    assert idx.entry(key("CCCCCCO"), use_live=False) is None


def test_measured_tier_holds_only_measured_values(index):
    t = index.measured_table()
    names = set(t["name"])
    assert "3-Decyne" in names and "9-Octadecyne" not in names and "n-Methyloctan-1-amine" not in names
    assert t["value_k"].is_monotonic_increasing


def synthetic_index(tmp_path, rows):
    cols = ["inchikey", "inchikey14", "name", "smiles", "source_type", "value_k", "n_measurements", "values",
            "nist_id", "origin", "status", "category", "evidence", "plausible", "plausibility_note"]
    df = pd.DataFrame([{c: r.get(c, "") for c in cols} for r in rows])
    df["inchikey14"] = df["inchikey"].str[:14]
    path = tmp_path / "index.csv"
    df.to_csv(path, index=False)
    return path


def test_disagreeing_sources_are_both_returned(tmp_path):
    k = key("CCCCCCCO")
    path = synthetic_index(tmp_path, [
        {"inchikey": k, "name": "x", "smiles": "CCCCCCCO", "source_type": "literature", "value_k": 449.8,
         "status": "verified", "origin": "lit", "plausible": True, "n_measurements": ""},
        {"inchikey": k, "name": "x", "smiles": "CCCCCCCO", "source_type": "nist", "value_k": 449.1,
         "n_measurements": 3, "values": "449;449.1;449.3", "nist_id": "C111706", "origin": "NIST",
         "status": "found", "plausible": True}])
    idx = measured.MeasuredIndex(path)
    e = idx.entry(k, use_live=False)
    assert e.value_k == 449.1 and e.literature["value_k"] == 449.8 and e.nist["values"] == [449.0, 449.1, 449.3]
    assert (idx.threshold < 0.7) == any("sources disagree" in n for n in e.notes)


class FakeLookup:
    def __init__(self, result):
        self.result, self.calls = result, 0

    def __call__(self, inchi):
        self.calls += 1
        return self.result


def test_live_lookup_is_cached_and_used(tmp_path):
    fake = FakeLookup(("C108883", [383.7, 383.8, 383.75], "found"))
    live = measured.LiveNist(tmp_path, lookup=fake)
    idx = measured.MeasuredIndex(live=live)
    e = idx.entry(key("Cc1ccccc1"), "Cc1ccccc1")                            # toluene: not in the local data
    assert e.status == measured.MEASURED and e.value_k == 383.75 and "live lookup" in e.nist["origin"]
    idx.entry(key("Cc1ccccc1"), "Cc1ccccc1")
    assert fake.calls == 1                                                  # second time from the cache
    offline = measured.MeasuredIndex(live=measured.LiveNist(tmp_path, offline=True))
    assert offline.entry(key("Cc1ccccc1"), "Cc1ccccc1").value_k == 383.75


def test_network_errors_are_not_cached(tmp_path):
    fake = FakeLookup(("", [], "error:timeout"))
    idx = measured.MeasuredIndex(live=measured.LiveNist(tmp_path, lookup=fake))
    assert idx.entry(key("Cc1ccccc1"), "Cc1ccccc1") is None
    assert not list(tmp_path.iterdir())


def test_no_live_lookup_for_verified_labels_or_offline(tmp_path):
    fake = FakeLookup(("C1", [1.0], "found"))
    idx = measured.MeasuredIndex(live=measured.LiveNist(tmp_path, lookup=fake))
    idx.entry(key("CCCCCCO"), "CCCCCCO")                                    # verified literature label
    measured.MeasuredIndex(live=measured.LiveNist(tmp_path, offline=True, lookup=fake)).entry(
        key("ClC(Cl)Cl"), "ClC(Cl)Cl")
    assert fake.calls == 0
