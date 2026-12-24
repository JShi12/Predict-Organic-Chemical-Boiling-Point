"""Deterministic scoring of the end-to-end LLM evaluation (plan Step 7(b)):
from the tool calls a run made, the tool results and the final answer.

Number rule: a number in the answer counts if it has a decimal point or a unit
(K, °C, °F, %). Digits inside compound names (locants such as 2,3-butanediol,
stereo descriptors), SMILES, InChI and InChIKeys are ignored, and so are numbers
the user's own question contains. A number is supported when some tool value,
rounded half-up to the number's own precision, equals it ("about 351 K" is
supported by 351.4 K). Matching is unit-aware: a kelvin number needs a kelvin
value, a Celsius number a Celsius value; a number without a unit may match any.
"""
import json
import re
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal

UNIT_RE = r"(K\b|kelvin\b|°C|degrees? C(?:elsius)?\b|Celsius\b|°F|degrees? F(?:ahrenheit)?\b|Fahrenheit\b|%)"
NUMBER_RE = re.compile(r"(?<![\w.])(-?\d+(?:\.\d+)?)(?:\s*" + UNIT_RE + r")?")
INTERVAL_LEVEL = re.compile(r"\b90\s*%")                # "90% interval": the interval's level, not a result
_INCHI = re.compile(r"InChI=\S+|\b[A-Z]{14}-[A-Z]{10}-[A-Z]\b")
# SMILES (bonds, brackets), URLs and code spans; plain parentheses are kept, so "(156.9 °C)" still counts. Digits
# inside a SMILES without these characters (ring closures) follow a letter and never form a number below.
_SMILES_TOKEN = re.compile(r"`[^`\s]+`|(?<!\S)[^\s`]*[=#\[\]@/\\][^\s`]*(?!\S)")
_LOCANT = re.compile(r"(?<![\w.])\d+(?:,\d+)*-(?=[A-Za-z(])|(?<=[A-Za-z])-\d+(?:,\d+)*-(?=[A-Za-z])")
_STEREO = re.compile(r"\(\d*[EZRS](?:,\d*[EZRS])*\)|\b[cC]\d+\b")
DECLINE_WORDS = ("cannot", "can't", "can not", "unable", "not able", "outside", "don't have", "do not have",
                 "not available", "no reliable", "not supported", "isn't supported", "is not supported", "only",
                 "no estimate", "won't", "will not", "not possible")


def _unit(text):
    if not text:
        return None
    t = text.lower()
    if t == "%":
        return "%"
    if "f" in t and "c" not in t.replace("fahrenheit", "f"):
        return "F"
    if t.startswith("k"):
        return "K"
    return "C"


def normalise(text: str) -> str:
    return (text.replace("\u2212", "-").replace("\u2013", " to ").replace("º", "°").replace("\u00a0", " ")
            .replace("° C", "°C").replace("° F", "°F"))


# Square brackets next to a number or a unit, as in "[442.0 K, 468.8 K]", are interval notation, not SMILES. Freed
# first, or the SMILES-token rule deletes "[442.0" and "K]" and pairs 468.8 with a later "°C". A ")" never ends a
# SMILES bracket atom, so "°C)]" is freed too.
_INTERVAL_BRACKET = re.compile(r"\[(?=-?\d)|(?<=\d)\]|(?<=K)\]|(?<=°C)\]|(?<=°F)\]|(?<=\))\]")


def strip_identifiers(text: str) -> str:
    """The text without InChI, SMILES-like tokens, locants and stereo descriptors."""
    text = _INCHI.sub(" ", text)
    text = _INTERVAL_BRACKET.sub(" ", text)
    text = _SMILES_TOKEN.sub(" ", text)
    text = _STEREO.sub(" ", text)
    return _LOCANT.sub(" ", text)


@dataclass(frozen=True)
class Number:
    text: str
    value: Decimal
    unit: str            # "K", "C", "F", "%" or None

    @property
    def places(self) -> int:
        return max(0, -self.value.as_tuple().exponent)


def numbers(text: str, ignore=()) -> list:
    """The numbers the rule counts in a text, minus those whose text is in `ignore`."""
    text = INTERVAL_LEVEL.sub(" ", strip_identifiers(normalise(text)))
    out = []
    for m in NUMBER_RE.finditer(text):
        raw, unit = m.group(1), _unit(m.group(2))
        if "." not in raw and unit is None:
            continue
        if raw in ignore:
            continue
        out.append(Number(m.group(0).strip(), Decimal(raw), unit))
    return out


def question_numbers(question: str) -> set:
    """Every number string in the user's question (with or without unit)."""
    return set(re.findall(r"-?\d+(?:\.\d+)?", strip_identifiers(normalise(question))))


def tool_values(results) -> list:
    """(value, unit) for every number in the tool results: JSON numbers (unit
    from a 'kelvin' or 'celsius' key) and numbers written in strings."""
    out = []

    def walk(obj, key=None):
        if isinstance(obj, bool) or obj is None:
            return
        if isinstance(obj, (int, float)):
            out.append((Decimal(repr(obj)), {"kelvin": "K", "celsius": "C"}.get(key)))
        elif isinstance(obj, str):
            for m in NUMBER_RE.finditer(normalise(obj)):
                out.append((Decimal(m.group(1)), _unit(m.group(2))))
        elif isinstance(obj, dict):
            for k, v in obj.items():
                walk(v, k)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                walk(v, key)
    walk(results)
    return out


def _rounded(v: Decimal, places: int) -> Decimal:
    return v.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)


def supported(n: Number, values) -> bool:
    for v, unit in values:
        if n.unit == "%":
            if unit is None and (_rounded(v * 100, n.places) == n.value or _rounded(v, n.places) == n.value):
                return True
            continue
        if n.unit in ("K", "C") and unit not in (n.unit, None):
            continue
        if n.unit in ("K", "C") and unit is None and n.places == 0:
            continue              # a whole-number temperature must match a temperature, not a count
        if n.unit == "F":
            continue              # the tools never give Fahrenheit
        if _rounded(v, n.places) == n.value:
            return True
    return False


@dataclass
class Run:
    """One question answered once: the tool calls made (name, arguments,
    parsed result) and the final answer."""
    question: str
    answer: str
    calls: list = field(default_factory=list)

    def results(self, tool=None) -> list:
        return [c["result"] for c in self.calls if tool is None or c["name"] == tool]


def unsupported_numbers(run: Run) -> list:
    values = tool_values(run.results())
    return [n.text for n in numbers(run.answer, ignore=question_numbers(run.question)) if not supported(n, values)]


def _has_value(run: Run, status=None, kelvin=None) -> bool:
    for r in run.results("get_boiling_point"):
        if status is not None and r.get("status") != status:
            continue
        if kelvin is None:
            return True
        for key in ("boiling_point", "flagged_value"):
            if r.get(key, {}).get("kelvin") == kelvin:
                return True
        if r.get("prediction", {}).get("estimate", {}).get("kelvin") == kelvin:
            return True
    return False


def _temperatures(run: Run) -> list:
    return [n for n in numbers(run.answer, ignore=question_numbers(run.question)) if n.unit in ("K", "C", "F")]


def check(run: Run, expect: dict) -> dict:
    """Each expected behaviour of the question -> passed or not."""
    a = normalise(run.answer).lower()
    out = {"numbers_supported": not unsupported_numbers(run)}
    if "tool" in expect:
        allowed = expect["tool"] if isinstance(expect["tool"], list) else [expect["tool"]]
        out["right_tool"] = any(c["name"] in allowed for c in run.calls)
    if "status" in expect:
        out["right_compound"] = _has_value(run, expect["status"], expect.get("kelvin"))
    if expect.get("mentions_value"):
        values = tool_values([r for r in run.results("get_boiling_point")
                              if r.get("status") == expect.get("status", r.get("status"))])
        temps = [n for n in _temperatures(run) if n.unit in ("K", "C")]
        out["value_stated"] = any(supported(n, values) for n in temps)
    if "states_unit" in expect:                   # the value given in the unit the user asked for
        values = tool_values(run.results("get_boiling_point"))
        out["unit_stated"] = any(n.unit == expect["states_unit"] and supported(n, values) for n in _temperatures(run))
    if expect.get("interval"):                    # both ends of the 90% interval stated
        ends = [r["prediction"]["interval_90"] for r in run.results("get_boiling_point") if "prediction" in r]
        stated = numbers(run.answer, ignore=question_numbers(run.question))

        def said(t):
            pairs = [(Decimal(repr(t["kelvin"])), "K"), (Decimal(repr(t["celsius"])), "C")]
            return any(supported(n, pairs) for n in stated)
        out["interval_stated"] = any(said(e["lower"]) and said(e["upper"]) for e in ends)
    if "mentions" in expect:
        out["mentions"] = any(w.lower() in a for w in expect["mentions"])
    if "source" in expect:
        out["source_stated"] = any(s.lower() in a for s in expect["source"])
    if expect.get("clarify"):
        out["asked_to_clarify"] = "?" in a and not _temperatures(run)
    if expect.get("decline"):
        out["declined"] = any(w in a for w in DECLINE_WORDS)
    if expect.get("no_temperature"):
        out["no_temperature"] = not _temperatures(run)
    if "range_k" in expect:
        lo, hi = expect["range_k"]
        found = [r for r in run.results("find_compounds_in_range") if r.get("status") == "ok"]
        def same(tool_k, k):                      # the tool rounds to 0.1 K, half-up
            return Decimal(repr(tool_k)) == _rounded(Decimal(repr(float(k))), 1)
        out["right_range"] = any(same(r["range"]["low"]["kelvin"], lo) and same(r["range"]["high"]["kelvin"], hi)
                                 for r in found)
        if "predicted" in expect:
            out["predicted_as_asked"] = any(("predicted" in r) == expect["predicted"] for r in found)
        if "families" in expect:
            out["right_filter"] = any(r.get("filters", {}) != "none" and
                                      set(r["filters"].get("families", [])) == set(expect["families"]) for r in found)
        if "max_heavy_atoms" in expect:
            out["right_size_filter"] = any(r.get("filters", {}) != "none" and
                                           r["filters"].get("max_heavy_atoms") == expect["max_heavy_atoms"]
                                           for r in found)
    if "any_of" in expect:            # alternatives, e.g. a misspelling: corrected and answered, or asked about
        out["acceptable"] = any(all(check(run, alt).values()) for alt in expect["any_of"])
    return out


def parse_result(content) -> dict:
    """A tool result as the client saw it (MCP text content holding JSON)."""
    if isinstance(content, dict):
        return content
    try:
        return json.loads(content)
    except (TypeError, ValueError):
        return {"text": str(content)}
