"""Parsing published boiling points, as PubChem's annotations state them.

An annotation is free text, such as "99.00 to 100.00 °C. @ 10.00 mm Hg",
"563 °F at 3.5 mmHg (NTP, 1992)" or "at 4kPa: 276 °C", and can hold
several values separated by semicolons. parse_boiling_point returns one
(t_low, t_high, pressure) per value: temperatures in K (equal for a single
value), pressure in mmHg, or None when the text states no pressure.

Parts that describe something else (decomposition, sublimation) are skipped,
and so is any part whose temperatures and pressures can't be paired one to
one, so an ambiguous text yields nothing rather than a wrong pairing.
"""
import re

# At or below this pressure a liquid boils far below its normal boiling point:
# by the Clausius-Clapeyron equation with Trouton's rule, by roughly 10-15% of
# the normal boiling point in kelvin (tens of kelvin). So a label within a few
# kelvin of such a value can't be a normal boiling point (audit.reduced_pressure_labels).
REDUCED_PRESSURE_MAX_MMHG = 100.0

_TO_MMHG = {"mmhg": 1.0, "mm": 1.0, "torr": 1.0, "kpa": 7.50062, "hpa": 0.750062, "mbar": 0.750062,
            "bar": 750.062, "atm": 760.0, "pa": 0.00750062, "psi": 51.7149}
_NUMBER = r"-?\d+(?:\.\d+)?"
_TEMPERATURE = re.compile(rf"(?P<a>{_NUMBER})(?:\s*(?:-|to)\s*(?P<b>{_NUMBER}))?\s*(?:°|deg\.?)\s*(?P<unit>[CFK])\b"
                          rf"|(?P<k>{_NUMBER})\s*K\b")
_PRESSURE = re.compile(rf"(?P<p>\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*(?P<unit>mm\s*hg|torr|kpa|hpa|mbar|bar|atm|pa|psi|mm)\b"
                       r"|\bbp(?P<bp>\d+(?:\.\d+)?)\b", re.IGNORECASE)
_SKIP = re.compile(r"decompos|sublim", re.IGNORECASE)


def _kelvin(value: float, unit: str) -> float:
    if unit == "C":
        return value + 273.15
    if unit == "F":
        return (value - 32) * 5 / 9 + 273.15
    return value


def _temperatures(part: str) -> list:
    out = []
    for m in _TEMPERATURE.finditer(part):
        if m.group("k") is not None:
            t = float(m.group("k"))
            out.append((t, t))
            continue
        low = _kelvin(float(m.group("a")), m.group("unit"))
        high = _kelvin(float(m.group("b")), m.group("unit")) if m.group("b") is not None else low
        out.append((round(min(low, high), 2), round(max(low, high), 2)))
    return out


def _pressures(part: str) -> list:
    out = []
    for m in _PRESSURE.finditer(part):
        if m.group("bp") is not None:          # Merck-style "bp7 100-101°": at 7 mmHg
            out.append(float(m.group("bp")))
        else:
            unit = re.sub(r"\s+", "", m.group("unit").lower())
            out.append(round(float(m.group("p")) * _TO_MMHG[unit], 3))
    return out


def parse_boiling_point(text: str) -> list:
    """[(t_low_K, t_high_K, pressure_mmHg or None), ...] for every boiling
    point stated in `text`."""
    text = str(text).replace("\u2212", "-").replace("\u2013", "-").replace("[", "").replace("]", "")
    values = []
    for part in text.split(";"):
        if _SKIP.search(part):
            continue
        temperatures, pressures = _temperatures(part), _pressures(part)
        if not temperatures:
            continue
        if not pressures:
            values.extend((low, high, None) for low, high in temperatures)
        elif len(pressures) == len(temperatures):
            values.extend((low, high, p) for (low, high), p in zip(temperatures, pressures))
    return values
