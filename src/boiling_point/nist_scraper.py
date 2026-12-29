"""Scrapes normal boiling point data from the NIST Chemistry WebBook
(https://webbook.nist.gov) for candidate compounds not already in our
literature-sourced dataset, to help address the error analysis finding that
high polar-area/rotatable-bond compounds are underrepresented.

Not affiliated with, maintained by, or endorsed by NIST. Respects the
5-second crawl-delay from NIST's robots.txt (see CRAWL_DELAY_SECONDS).
"""
import csv
import datetime
import time

import nistchempy as nist
import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

from .features import in_hard_region

CRAWL_DELAY_SECONDS = 5.0
NIST_TBOIL_URL = "https://webbook.nist.gov/cgi/cbook.cgi?ID={compound_id}&Units=SI&Type=TBOIL"
CSV_FIELDS = ["cmpdname", "nist_id", "boiling_point_kelvin", "n_measurements", "status"]

# Suffixes typical of the simple, common organic compounds NIST WebBook's
# curated ~7000-compound database actually covers well (verified empirically:
# random PubChem names had a 0% hit rate, this filter got 25% on a general
# sample and ~4% on the harder high-polararea/rotbonds subset).
_SIMPLE_NAME_SUFFIXES = (
    "ol", "olamine", "amine", "diol", "triol", "glycol", "ane", "ene", "yne",
    "ether", "acid", "one", "al", "amide", "imine",
)


def select_nist_likely_candidates(pubchem_df: pd.DataFrame, already_have_names,
                                   max_name_length: int = 25, max_hyphens: int = 1) -> pd.DataFrame:
    """PubChem rows not already in our dataset whose names look simple
    enough that NIST WebBook is likely to actually have them (random PubChem
    names had a 0% hit rate). No filter on chemical region -- used as the
    candidate pool for model-driven selection."""
    candidates = pubchem_df[~pubchem_df["cmpdname"].isin(already_have_names)]
    suffix_pattern = "(?:" + "|".join(_SIMPLE_NAME_SUFFIXES) + ")$"
    return candidates[
        (~candidates["cmpdname"].str.contains(r"[,()\[\]]", regex=True, na=True))
        & (candidates["cmpdname"].str.len() <= max_name_length)
        & (candidates["cmpdname"].str.count("-") <= max_hyphens)
        & (~candidates["cmpdname"].str.match(r"^CID ", na=False))
        & (candidates["cmpdname"].str.contains(suffix_pattern, regex=True, case=False, na=False))
    ]


def select_targeted_candidates(pubchem_df: pd.DataFrame, already_have_names,
                                polararea_threshold: float = 40, rotbonds_threshold: float = 14,
                                max_name_length: int = 25, max_hyphens: int = 1) -> pd.Series:
    """Candidate compound names for scraping: not already in our dataset,
    high polar area and/or rotatable bonds (the underrepresented outlier
    region from the error analysis), and simple-looking names (biases
    toward names NIST WebBook is likely to actually have)."""
    candidates = select_nist_likely_candidates(pubchem_df, already_have_names,
                                               max_name_length, max_hyphens)
    targeted = candidates[in_hard_region(candidates, polararea_threshold, rotbonds_threshold)]
    return targeted["cmpdname"]


def parse_boiling_point_table(html: str) -> list:
    """Extract normal boiling point measurements (K) from a NIST WebBook
    Type=TBOIL page's HTML. Returns an empty list if the compound has no
    boiling point section."""
    soup = BeautifulSoup(html, "html.parser")
    header = soup.find(id="TBOIL")
    if header is None:
        return []
    table = header.find_next("table", class_="data")
    values = []
    for row in table.find_all("tr")[1:]:
        cells = row.find_all("td")
        if cells:
            try:
                values.append(float(cells[0].get_text(strip=True)))
            except ValueError:
                pass
    return values


def resolve_compound_id(name: str):
    """Look up a compound's NIST WebBook ID by name. Returns None if not found.
    A name that matches several species (a result list, not a compound page)
    also returns None: a name alone can't say which species is meant."""
    search = nist.run_search(name, "name", use_SI=True)
    if not search.compounds:
        return None
    compound = search.compounds[0]
    return getattr(compound, "ID", None) or getattr(compound, "compound_id", None)


def fetch_boiling_point(compound_id: str) -> list:
    """Fetch normal boiling point measurements (K) for a NIST compound ID. An
    HTTP error (e.g. 429 or 503) raises rather than reading as "no table", so
    callers record an error, not "no boiling point"."""
    response = requests.get(NIST_TBOIL_URL.format(compound_id=compound_id), timeout=15)
    response.raise_for_status()
    return parse_boiling_point_table(response.text)


def scrape_boiling_points(names, output_path: str, crawl_delay: float = CRAWL_DELAY_SECONDS,
                           resume: bool = True) -> None:
    """Look up each name on NIST WebBook and append results to output_path
    one row at a time (flushed immediately), so progress survives
    interruption. If resume=True and output_path already has rows, names
    already recorded there are skipped."""
    already_done = set()
    if resume:
        try:
            already_done = set(pd.read_csv(output_path)["cmpdname"])
        except FileNotFoundError:
            pass

    write_header = not already_done
    with open(output_path, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(CSV_FIELDS)

        for name in names:
            if name in already_done:
                continue
            writer.writerow(lookup_boiling_point(name, crawl_delay))
            f.flush()


# nistchempy's message when the HTTP request itself failed (status >= 400 after retries)
SEARCH_FAILED = "Search request failed."
MAX_SPECIES = 3  # listed species whose boiling-point tables an InChI lookup reads


def found_compound_ids(search) -> list:
    """Every NIST ID a search found, in NIST's order. A search that matches one
    species goes straight to its page (nistchempy fills `compounds` and
    `compound_ids`); one that matches several returns a result list, whose IDs
    nistchempy keeps in `compound_ids` only. Several species can share an
    InChI, e.g. 1-nonanol (C143088) and the generic entry "Nonanol"
    (C28473214)."""
    ids = list(getattr(search, "compound_ids", None) or [])
    if not ids:
        ids = [getattr(c, "ID", None) or getattr(c, "compound_id", None) for c in getattr(search, "compounds", [])]
    return [i for i in ids if i]


def lookup_all_boiling_points_by_inchi(inchi: str, crawl_delay: float = CRAWL_DELAY_SECONDS):
    """Every NIST normal-boiling-point measurement (K) for the compound with
    this InChI, sleeping crawl_delay after each request. Searching by InChI
    pins the exact structure, which a name search can't guarantee.

    When NIST lists several species for the InChI, reads the boiling-point
    table of each (up to MAX_SPECIES) and keeps the one with the most
    measurements, ties going to NIST's order. "not_found" needs NIST's
    not-found page; a failed request or an unexpected empty page is an error,
    so a rerun retries it rather than recording that NIST lacks the compound.
    Returns (compound_id, values, status), status as in lookup_boiling_point."""
    try:
        search = nist.run_search(inchi, "inchi", use_SI=True)
        time.sleep(crawl_delay)
        ids = found_compound_ids(search)
        if not ids:
            message = " ".join(str(getattr(search, "message", "") or "").split())
            if getattr(search, "success", True) is False and message and message != SEARCH_FAILED:
                return "", [], "not_found"
            return "", [], f"error:no compound listed and no not-found page ({message or 'empty result'})"
        best_id, best = ids[0], []
        for compound_id in ids[:MAX_SPECIES]:
            values = fetch_boiling_point(compound_id)
            time.sleep(crawl_delay)
            if len(values) > len(best):
                best_id, best = compound_id, values
        return best_id, best, "found" if best else "no_boiling_point"
    except Exception as e:
        return "", [], f"error:{e}"


def research_rows(path: str, statuses=("not_found",), retry_after: float = 30.0,
                  crawl_delay: float = CRAWL_DELAY_SECONDS) -> int:
    """Search NIST again, by each row's own InChI, for every row of a lookup
    CSV (columns inchi, nist_id, status, n_measurements, nist_values,
    nist_median, optionally retrieved) whose status is in `statuses`, and
    replace those rows' result columns in place. Other rows stay byte for
    byte; the file is saved after each row (CRLF line endings, as csv.writer
    wrote it), so an interruption loses at most one search. An error is
    retried once after retry_after seconds. Returns the number searched."""
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    todo = rows.index[rows["status"].str.split(":").str[0].isin(statuses)]
    print(f"searching again {len(todo)} rows of {path} with status in {list(statuses)}", flush=True)
    for n, i in enumerate(todo, 1):
        nist_id, values, status = lookup_all_boiling_points_by_inchi(rows.at[i, "inchi"], crawl_delay)
        if status.startswith("error"):
            time.sleep(retry_after)
            nist_id, values, status = lookup_all_boiling_points_by_inchi(rows.at[i, "inchi"], crawl_delay)
        rows.loc[i, ["nist_id", "status", "n_measurements", "nist_values", "nist_median"]] = [
            nist_id, status.replace("\n", " ")[:200], str(len(values)), ";".join(f"{v:g}" for v in values),
            str(round(float(np.median(values)), 2)) if values else ""]
        if "retrieved" in rows:
            rows.loc[i, "retrieved"] = datetime.date.today().isoformat()
        rows.to_csv(path, index=False, lineterminator="\r\n")
        print(f"{n}/{len(todo)} {rows.at[i, 'cmpdname']}: {status[:60]} {len(values)}", flush=True)
    return len(todo)


def lookup_boiling_point(name: str, crawl_delay: float = CRAWL_DELAY_SECONDS) -> list:
    """Look up one compound on NIST WebBook, sleeping crawl_delay after each
    request. Returns a row matching CSV_FIELDS; status is found /
    not_found / no_boiling_point / error:<message>."""
    try:
        compound_id = resolve_compound_id(name)
        time.sleep(crawl_delay)
        if compound_id is None:
            return [name, "", "", 0, "not_found"]
        values = fetch_boiling_point(compound_id)
        time.sleep(crawl_delay)
        if values:
            median = sorted(values)[len(values) // 2]
            return [name, compound_id, round(median, 2), len(values), "found"]
        return [name, compound_id, "", 0, "no_boiling_point"]
    except Exception as e:
        return [name, "", "", 0, f"error:{e}"]
