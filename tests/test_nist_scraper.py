import pandas as pd

from boiling_point.nist_scraper import parse_boiling_point_table, select_targeted_candidates

# Trimmed excerpt of a real NIST WebBook Type=TBOIL page's structure
# (verified against Thianthrene, https://webbook.nist.gov/cgi/cbook.cgi?ID=C92853&Units=SI&Type=TBOIL).
_SAMPLE_TBOIL_HTML = """
<html><body>
<h2 id="TBOIL">Normal boiling point</h2>
<table class="data" aria-label="Normal boiling point"><tr>
<th scope="col">Tboil (K)</th><th scope="col">Reference</th><th scope="col">Comment</th></tr>
<tr class="exp"><td class="right-nowrap">639.2</td><td>Weast and Grasselli, 1989</td><td>BS</td></tr>
</table>
</body></html>
"""

_SAMPLE_NO_TBOIL_HTML = """
<html><body>
<h2 id="Refs">References</h2>
</body></html>
"""


def test_parse_boiling_point_table_extracts_values():
    values = parse_boiling_point_table(_SAMPLE_TBOIL_HTML)

    assert values == [639.2]


def test_parse_boiling_point_table_returns_empty_when_no_section():
    values = parse_boiling_point_table(_SAMPLE_NO_TBOIL_HTML)

    assert values == []


def _synthetic_pubchem_df():
    return pd.DataFrame({
        "cmpdname": [
            "Simple Diol",           # already have this one
            "Undecaethylene glycol", # high polararea, simple name -> candidate
            "Low Polarity Alkane",   # low polararea/rotbonds -> excluded
            "CID 12345",             # placeholder name -> excluded
            "Complex, Ester (name)", # punctuation -> excluded
            "Very-Long-Hyphenated-Chemical-Name-ol",  # too many hyphens -> excluded
        ],
        "polararea": [50.0, 60.0, 5.0, 60.0, 60.0, 60.0],
        "rotbonds": [3, 20, 1, 20, 20, 20],
    })


def test_select_targeted_candidates_applies_all_filters():
    df = _synthetic_pubchem_df()

    result = select_targeted_candidates(df, already_have_names={"Simple Diol"})

    assert list(result) == ["Undecaethylene glycol"]


def test_lookup_all_boiling_points_by_inchi_keeps_every_value(monkeypatch):
    from types import SimpleNamespace
    from boiling_point import nist_scraper
    searches = []
    page = SimpleNamespace(compound_ids=["C71363"], compounds=[SimpleNamespace(ID="C71363")], success=True, message="")
    # what nistchempy returns for NIST's not-found page: no IDs, success False, the page header as message
    missing = SimpleNamespace(compound_ids=[], compounds=[], success=False, message="NIST Chemistry\n  WebBook , SRD 69")

    def fake_search(identifier, search_type, use_SI=True):
        searches.append((identifier, search_type))
        return page if identifier == "InChI=found" else missing

    monkeypatch.setattr(nist_scraper.nist, "run_search", fake_search)
    monkeypatch.setattr(nist_scraper, "fetch_boiling_point", lambda cid: [390.8, 390.7, 355.7])

    assert nist_scraper.lookup_all_boiling_points_by_inchi("InChI=found", crawl_delay=0) == \
        ("C71363", [390.8, 390.7, 355.7], "found")
    assert nist_scraper.lookup_all_boiling_points_by_inchi("InChI=missing", crawl_delay=0) == ("", [], "not_found")
    assert searches[0] == ("InChI=found", "inchi")


def test_inchi_matching_several_species_keeps_the_best_measured(monkeypatch):
    """A result list (IDs in compound_ids, nothing loaded) is not 'not found':
    the listed species with the most measurements wins, ties to NIST's order."""
    from types import SimpleNamespace
    from boiling_point import nist_scraper
    listing = SimpleNamespace(compound_ids=["C143088", "C28473214"], compounds=[], success=True, message="")
    monkeypatch.setattr(nist_scraper.nist, "run_search", lambda identifier, search_type, use_SI=True: listing)
    tables = {"C143088": [486.0, 487.0], "C28473214": [485.0]}
    monkeypatch.setattr(nist_scraper, "fetch_boiling_point", lambda cid: tables[cid])
    assert nist_scraper.lookup_all_boiling_points_by_inchi("InChI=1S/C9H20O", crawl_delay=0) == \
        ("C143088", [486.0, 487.0], "found")
    tables.update({"C143088": [], "C28473214": [485.0]})
    assert nist_scraper.lookup_all_boiling_points_by_inchi("InChI=1S/C9H20O", crawl_delay=0) == \
        ("C28473214", [485.0], "found")
    tables.update({"C143088": [486.0], "C28473214": [485.0]})
    assert nist_scraper.lookup_all_boiling_points_by_inchi("InChI=1S/C9H20O", crawl_delay=0)[0] == "C143088"


def test_inchi_lookup_failure_is_an_error_not_a_miss(monkeypatch):
    """A failed request, or an empty page without NIST's not-found text, must be
    retried, never recorded as 'NIST lacks this compound'."""
    from types import SimpleNamespace
    from boiling_point import nist_scraper
    for result in (SimpleNamespace(compound_ids=[], compounds=[], success=False, message=nist_scraper.SEARCH_FAILED),
                   SimpleNamespace(compound_ids=[], compounds=[], success=True, message="")):
        monkeypatch.setattr(nist_scraper.nist, "run_search", lambda identifier, search_type, use_SI=True: result)
        nist_id, values, status = nist_scraper.lookup_all_boiling_points_by_inchi("InChI=x", crawl_delay=0)
        assert (nist_id, values) == ("", []) and status.startswith("error:")


def test_research_rows_replaces_only_the_selected_rows_in_place(monkeypatch, tmp_path):
    from boiling_point import nist_scraper
    path = tmp_path / "lookups.csv"
    original = ("cmpdname,inchi,nist_id,status,n_measurements,nist_values,nist_median,retrieved\r\n"
                "Octane,InChI=octane,C111659,found,2,398.8;398.7,398.75,2026-11-01\r\n"
                "1-Nonanol,InChI=nonanol,,not_found,0,,,2026-11-01\r\n"
                "Ghost,InChI=ghost,,not_found,0,,,2026-11-01\r\n")
    path.write_bytes(original.encode())
    results = {"InChI=nonanol": ("C143088", [486.0, 487.0], "found"), "InChI=ghost": ("", [], "not_found")}
    monkeypatch.setattr(nist_scraper, "lookup_all_boiling_points_by_inchi", lambda inchi, delay=0: results[inchi])
    assert nist_scraper.research_rows(str(path), retry_after=0) == 2
    lines = path.read_bytes().decode().split("\r\n")
    assert lines[1] == "Octane,InChI=octane,C111659,found,2,398.8;398.7,398.75,2026-11-01"      # untouched
    assert lines[2].startswith("1-Nonanol,InChI=nonanol,C143088,found,2,486;487,486.5,")
    assert lines[3].startswith("Ghost,InChI=ghost,,not_found,0,,,")


def test_http_error_on_the_boiling_point_page_is_an_error(monkeypatch):
    import requests
    from types import SimpleNamespace
    from boiling_point import nist_scraper

    class Busy:
        text = "<html>Service Unavailable</html>"
        def raise_for_status(self):
            raise requests.HTTPError("503 Server Error")

    page = SimpleNamespace(compound_ids=["C71363"], compounds=[], success=True, message="")
    monkeypatch.setattr(nist_scraper.nist, "run_search", lambda identifier, search_type, use_SI=True: page)
    monkeypatch.setattr(nist_scraper.requests, "get", lambda url, timeout=15: Busy())
    nist_id, values, status = nist_scraper.lookup_all_boiling_points_by_inchi("InChI=x", crawl_delay=0)
    assert status.startswith("error:") and "503" in status
