"""The range search (assistant/search.py) and the tools' answers
(assistant/tools.py), offline: no PubChem or NIST request is made."""
import json
import re

import numpy as np
import pandas as pd
import pytest

from boiling_point import representations as rep
from boiling_point.assistant import search, tools

FIXTURES = __import__("pathlib").Path(__file__).parent / "fixtures" / "assistant"


@pytest.fixture(scope="module")
def assistant(tmp_path_factory):
    cache = tmp_path_factory.mktemp("cache")
    (cache / "pubchem").symlink_to((FIXTURES / "pubchem").resolve())
    return tools.Assistant(offline=True, cache_dir=cache)


# --- units and rounding -----------------------------------------------------------------

@pytest.mark.parametrize("value, unit, kelvin", [
    (78.35, "°C", 351.5), (78.35, "C", 351.5), (78.35, "celsius", 351.5), (351.5, "K", 351.5), (351.5, "kelvin", 351.5),
    (-273.15, "ºC", 0.0),
])
def test_to_kelvin(value, unit, kelvin):
    assert search.to_kelvin(value, unit) == pytest.approx(kelvin)


def test_unknown_unit_is_refused():
    with pytest.raises(ValueError, match="K or °C"):
        search.to_kelvin(100, "F")


@pytest.mark.parametrize("kelvin, rounded", [
    (351.65, {"kelvin": 351.7, "celsius": 78.5}),      # half-up, not the float's 351.6
    (273.15, {"kelvin": 273.2, "celsius": 0.0}),
    (300.04, {"kelvin": 300.0, "celsius": 26.9}),
    (449, {"kelvin": 449.0, "celsius": 175.9}),
])
def test_temperatures_are_rounded_half_up(kelvin, rounded):
    assert tools.temperature(kelvin) == rounded


def test_probabilities_round_to_two_places():
    assert (tools.prob(0.125), tools.prob(0.5), tools.prob(np.nan), tools.prob(None)) == (0.13, 0.5, None, None)


def test_family_aliases():
    assert search.check_families(["Alcohols", "alkyne"]) == {"alcohol/phenol", "alkene/alkyne"}
    assert search.check_families("amine") == {"amine"}
    assert search.check_families(None) is None
    with pytest.raises(ValueError, match="unknown families"):
        search.check_families(["sugars"])


# --- range search on a small synthetic table -------------------------------------------

@pytest.fixture(scope="module")
def small(assistant):
    measured = pd.DataFrame({
        "inchikey": ["AAAAAAAAAAAAAA-UHFFFAOYSA-N", "BBBBBBBBBBBBBB-UHFFFAOYSA-N", "CCCCCCCCCCCCCC-UHFFFAOYSA-N",
                     "ZSIAUFGUXNUGDI-UHFFFAOYSA-N"],
        "name": ["low end", "inside", "high end", "1-Hexanol"], "smiles": ["C", "CC", "CCC", "CCCCCCO"],
        "value_k": [340.0, 345.5, 350.0, 430.1], "source": ["s"] * 4,
        "family": ["alkane", "alkane", "amine", "alcohol/phenol"], "heavy_atoms": [5, 25, 5, 7],
        "ring": [False] * 4, "notes": [""] * 4})
    pool = pd.DataFrame({
        "inchikey14": ["ZSIAUFGUXNUGDI", "AQNHGRWDXDSPRQ", "BTANRVKWQNVYAZ", "YDNLNVZZTACNJX"],
        "inchikey": ["ZSIAUFGUXNUGDI-NOSTEREOXX-N", "AQNHGRWDXDSPRQ-UHFFFAOYSA-N", "BTANRVKWQNVYAZ-UHFFFAOYSA-N",
                     "YDNLNVZZTACNJX-UHFFFAOYSA-N"],
        "cmpdname": ["hexanol stereo variant", "3-pentanol", "2-butanol", "isopropylamine"],
        "isosmiles": ["CCCCCCO", "CCC(O)CC", "CCC(C)O", "CC(C)N"],
        "family": ["alcohol/phenol", "alcohol/phenol", "alcohol/phenol", "amine"],
        "heavy_atoms": [7, 6, 5, 4], "similarity": [1.0, 1.0, 1.0, 1.0], "audit_category": [np.nan, "Joback estimate",
                                                                                           np.nan, np.nan]})
    return search.RangeSearch(assistant.deployed.predictor, measured, pool)


def test_measured_hits_include_both_ends_and_are_sorted(small):
    r = small.search(340, 350)
    assert r.measured["name"].tolist() == ["low end", "inside", "high end"] and r.n_measured_hits == 3


def test_celsius_range(small):
    r = small.search(340 - 273.15, 350 - 273.15, unit="°C")
    assert r.n_measured_hits == 3 and r.low_k == pytest.approx(340.0)


def test_filters_apply_to_both_tiers(small):
    assert small.search(340, 350, families=["alkane"]).measured["name"].tolist() == ["low end", "inside"]
    assert small.search(340, 350, max_heavy_atoms=10).measured["name"].tolist() == ["low end", "high end"]
    r = small.search(300, 500, families=["amine"], include_predicted=True)
    assert set(r.predicted["family"]) == {"amine"} and r.n_candidates_searched == 1


def test_pool_drops_structures_with_a_measured_value_by_first_block(small):
    assert small.n_pool_measured == 1 and "hexanol stereo variant" not in small.pool["cmpdname"].tolist()


def test_predicted_tier_is_ranked_by_probability(small):
    r = small.search(360, 380, include_predicted=True, k=3)
    assert r.ranking == search.P_RANKING
    p = r.predicted["p_in_range"].to_numpy()
    assert (np.diff(p) <= 0).all() and (p > 0).all()


def test_narrow_ranges_fall_back_to_distance_ranking(small, monkeypatch):
    monkeypatch.setattr(small.predictor, "min_p_width", 40.0)
    r = small.search(360, 380, include_predicted=True, k=3)
    assert r.ranking == search.DISTANCE_RANKING and r.predicted["p_in_range"].isna().all()
    assert (np.diff(r.predicted["distance_k"]) >= 0).all()


@pytest.mark.parametrize("args, message", [
    ((350, 340), "below high"), ((-300, -280, "°C"), "absolute zero"), ((340, 350, "K", None, None, True, 0), "k must"),
])
def test_invalid_ranges(small, args, message):
    with pytest.raises(ValueError, match=message):
        small.search(*args)


# --- the tools on the committed data -------------------------------------------------------

def test_range_search_leaves_out_flagged_and_unverified_values(assistant):
    names = {c["name"].lower() for c in assistant.find_compounds_in_range(345, 355)["measured"]["compounds"]}
    assert "n-methyloctan-1-amine" not in names          # unverified label, 351.65 K
    names = {c["name"].lower() for c in assistant.find_compounds_in_range(414, 416)["measured"]["compounds"]}
    assert "9-octadecyne" not in names                   # flagged, 415.0 K


def test_range_search_reports_what_was_searched(assistant):
    d = assistant.find_compounds_in_range(150, 160, unit="°C", families=["alcohol"], include_predicted=True, k=3)
    assert d["range"]["low"] == {"kelvin": 423.2, "celsius": 150.0} and d["filters"] == {"families": ["alcohol/phenol"]}
    assert all(c["family"] == "alcohol/phenol" for c in d["measured"]["compounds"] + d["predicted"]["candidates"])
    assert len(d["predicted"]["candidates"]) == 3 and d["predicted"]["ranked_by"] == search.P_RANKING
    assert "toxicity" in d["scope"] and "rings" in d["not_covered"]
    assert assistant.find_compounds_in_range(400, 300)["status"] == "invalid input"


def test_wide_ranges_are_capped(assistant):
    d = assistant.find_compounds_in_range(200, 700)
    assert d["measured"]["shown"] == search.MAX_MEASURED < d["measured"]["count"] and "narrow" in d["measured"]["note"]


def test_measured_with_the_flagged_label_alongside(assistant):
    d = assistant.get_boiling_point("3-decyne")
    assert (d["status"], d["boiling_point"]["kelvin"], d["n_measurements"]) == ("measured", 449.0, 2)
    assert d["literature_value"]["status"] == "flagged" and "C2384852" in d["source"]


def test_flagged_value_comes_with_a_warning_and_an_estimate(assistant):
    d = assistant.get_boiling_point("9-octadecyne")
    assert d["status"] == "flagged" and "not a reliable measurement" in d["warning"]
    assert d["prediction"]["interval_90"]["lower"]["kelvin"] > d["flagged_value"]["kelvin"]


def test_unverified_label_comes_with_the_audit_evidence(assistant):
    d = assistant.get_boiling_point("n-methyloctan-1-amine")
    assert d["status"] in ("literature value, unverified", "measured")
    if d["status"] != "measured":
        assert d["boiling_point"]["kelvin"] == 351.7 and "8 mmHg" in d["audit_evidence"] and "prediction" in d


def test_outside_domain_gives_reasons_and_no_estimate(assistant):
    d = assistant.get_boiling_point("Cc1ccccc1")
    assert d["status"] == "outside domain" and "prediction" not in d
    assert any("ring" in r for r in d["outside_domain"]["reasons"]) and "Do not estimate" in d["outside_domain"]["warning"]


def test_outside_domain_result_holds_no_temperature(assistant):
    d = assistant.get_boiling_point("ClCCCC(C)CCC")       # 1-chloro-4-methylheptane: no record, no variants
    assert d["status"] == "outside domain"
    assert "kelvin" not in json.dumps(d) and "celsius" not in json.dumps(d)
    analogues = d["outside_domain"]["nearest_measured_analogues"]
    assert [set(a) for a in analogues] == [{"name", "smiles", "similarity"}] * 3
    assert len({rep.model_smiles(a["smiles"]) for a in analogues}) == 3    # 4-methyloctane's enantiomer not repeated


def test_prediction_for_an_unmeasured_in_domain_compound(assistant):
    d = assistant.get_boiling_point("CCCCCCC(CC)CCCO")     # 4-ethyldecan-1-ol: in no source, not even the PubChem subset
    assert d["status"] == "predicted"
    p = d["prediction"]
    assert p["interval_90"]["lower"]["kelvin"] <= p["estimate"]["kelvin"] <= p["interval_90"]["upper"]["kelvin"]
    assert len(p["nearest_training_analogues"]) == 3 and p["family"] == "alcohol/phenol"
    assert p["similarity_to_training"] >= 0.4


def test_stereo_free_structure_lists_its_stereoisomers(assistant):
    d = assistant.get_boiling_point("OCC=CCO")
    assert {v["relation"] for v in d["variants"]} == {"stereoisomer"} and len(d["variants"]) == 2


def test_isotopic_variant(assistant):
    d = assistant.get_boiling_point("C")
    assert any(v["relation"] == "isotopic variant" for v in d["variants"])


def test_ambiguous_name_asks_the_user(assistant):
    d = assistant.get_boiling_point("butanol")
    assert d["status"] == "ambiguous" and d["next_step"].startswith("ask the user") and len(d["candidates"]) == 2


def test_every_number_is_rounded_and_the_answer_is_json(assistant):
    answers = [assistant.get_boiling_point(q) for q in ("3-decyne", "9-octadecyne", "OCC=CCO", "toluene")]
    answers.append(assistant.find_compounds_in_range(70, 80, unit="°C", include_predicted=True))
    text = json.dumps(answers, ensure_ascii=False)
    floats = re.findall(r'"(kelvin|celsius|p_in_range|similarity|similarity_to_training)": (-?\d+\.\d+)', text)
    assert floats
    for key, number in floats:
        places = 1 if key in ("kelvin", "celsius") else 2
        assert len(number.split(".")[1]) <= places, (key, number)
