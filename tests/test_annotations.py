import pytest

from boiling_point.annotations import parse_boiling_point


@pytest.mark.parametrize("text, expected", [
    # real PubChem annotations
    ("99.00 to 100.00 °C. @ 10.00 mm Hg", [(372.15, 373.15, 10.0)]),
    ("66 °C (20 mm Hg)", [(339.15, 339.15, 20.0)]),
    ("563 °F at 3.5 mmHg (NTP, 1992)", [(568.15, 568.15, 3.5)]),
    ("290-295 °C at 3.50E+00 mm Hg", [(563.15, 568.15, 3.5)]),
    ("BP: 182 °C at 1 atm", [(455.15, 455.15, 760.0)]),
    ("at 4kPa: 276 °C", [(549.15, 549.15, 30.002)]),
    ("-47.7 °C @760 [mm Hg]", [(225.45, 225.45, 760.0)]),
    ("[99.5] °C", [(372.65, 372.65, None)]),
    ("-44 °F", [(230.93, 230.93, None)]),
    ("195-196.9 °C", [(468.15, 470.05, None)]),
    ("107-110 °C at 0.01 mm Hg; 125-128 °C at 0.06 mm Hg", [(380.15, 383.15, 0.01), (398.15, 401.15, 0.06)]),
    ("BP: 85.8 °C at 20 mm Hg; 42.4deg C at 1.0 mm Hg", [(358.95, 358.95, 20.0), (315.55, 315.55, 1.0)]),
    # Merck Index shorthand: bp at 7 mmHg
    ("bp7 100-101°C", [(373.15, 374.15, 7.0)]),
    ("373.2 K", [(373.2, 373.2, None)]),
])
def test_parse_boiling_point_reads_temperature_range_and_pressure(text, expected):
    assert parse_boiling_point(text) == expected


@pytest.mark.parametrize("text", [
    "No boiling point at normal pressure; decomposes at >160 °C",   # a decomposition temperature
    "Sublimes",
    "Boiling points at various pressures. [Table#1649]",
    "146.3 °",                                                       # no unit: ambiguous
    "118 °C @ 15 MM HG (2 kPa)",                                     # one value, two pressures
])
def test_parse_boiling_point_skips_what_it_cannot_pair_safely(text):
    assert parse_boiling_point(text) == []


def test_parse_boiling_point_does_not_read_bp_with_a_space_as_a_pressure():
    assert parse_boiling_point("BP 182 °C") == [(455.15, 455.15, None)]
