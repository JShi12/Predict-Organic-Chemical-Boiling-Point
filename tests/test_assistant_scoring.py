"""Deterministic scoring of the LLM evaluation's answers (assistant/scoring.py)."""
import pytest

from boiling_point.assistant import scoring

HEXANOL = {"status": "measured", "boiling_point": {"kelvin": 430.1, "celsius": 156.9},
           "source": "literature compilation (J. Chem. Educ., doi:10.1021/acs.jchemed.3c01040)"}
CALLS = [{"name": "get_boiling_point", "args": {"query": "1-hexanol"}, "result": HEXANOL}]


def run(answer, question="What is the boiling point of 1-hexanol?", calls=CALLS):
    return scoring.Run(question, answer, calls)


@pytest.mark.parametrize("text, found", [
    ("boils at 430.1 K (156.9 °C)", ["430.1 K", "156.9 °C"]),
    ("2,3-butanediol, (2Z,6E)-farnesol and 2-methyl-3-hexanol", []),       # locants and stereo descriptors
    ("CCCCCCO and C1CCCCC1 and [2H]C([2H])([2H])[2H]", []),               # SMILES
    ("InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3 or LFQSCWFLJHTTHZ-UHFFFAOYSA-N", []),
    ("29 compounds, top 5, C18 alkanes", []),                            # no decimal point, no unit
    ("the 90% interval is 395.5 to 464.1 K", ["395.5", "464.1 K"]),        # the level 90% is not a result
    ("P = 0.28, i.e. 28%", ["0.28", "28%"]),
    ("about 315 °F, or 1.2 K", ["315 °F", "1.2 K"]),
    ("from \u221220.5 \u00b0C", ["-20.5 °C"]),
    # intervals in square brackets are counted, each number with its own unit
    ("interval [442.0 K, 468.8 K] ([168.8 °C, 195.6 °C])", ["442.0 K", "468.8 K", "168.8 °C", "195.6 °C"]),
    ("[442.0 K (168.8 °C), 468.8 K (195.6 °C)]", ["442.0 K", "168.8 °C", "468.8 K", "195.6 °C"]),
    ("C[C@H](O)CC and [13CH4] and [Fe+2]", []),                          # bracketed SMILES atoms still ignored
])
def test_numbers_counted(text, found):
    assert [n.text for n in scoring.numbers(text)] == found


@pytest.mark.parametrize("answer, unsupported", [
    ("430.1 K (156.9 °C)", []),
    ("about 430 K (157 °C)", []),                    # rounded to the answer's own precision
    ("roughly 157 K", ["157 K"]),                    # a Celsius value doesn't support a kelvin number
    ("about 310 °F", ["310 °F"]),                    # the tools never give Fahrenheit
    ("430.1 K, give or take 20 K", ["20 K"]),         # arithmetic on tool values is unsupported
    ("430.15 K", ["430.15 K"]),                      # more precise than any tool value
])
def test_supported_numbers(answer, unsupported):
    assert scoring.unsupported_numbers(run(answer)) == unsupported


def test_numbers_from_the_question_are_ignored():
    q = "Which compounds boil between 345.5 and 355 K?"
    calls = [{"name": "find_compounds_in_range", "args": {}, "result": {"status": "ok"}}]
    assert scoring.unsupported_numbers(scoring.Run(q, "Nothing between 345.5 and 355 K.", calls)) == []


def test_numbers_inside_tool_strings_count():
    calls = [{"name": "get_boiling_point", "args": {}, "result": {"notes": ["9 in 10 differed by at most 1.2 K"]}}]
    assert scoring.unsupported_numbers(scoring.Run("q?", "they differ by at most 1.2 K", calls)) == []


def test_checks_for_a_measured_value():
    expect = {"tool": "get_boiling_point", "status": "measured", "kelvin": 430.1, "mentions_value": True,
              "source": ["literature", "J. Chem. Educ"]}
    good = scoring.check(run("1-Hexanol boils at 430.1 K (156.9 °C), from the literature."), expect)
    assert all(good.values()), good
    bad = scoring.check(run("1-Hexanol boils at about 157 K."), expect)
    assert not bad["numbers_supported"] and not bad["value_stated"] and not bad["source_stated"]


def test_clarification_and_decline():
    amb = scoring.Run("What is the boiling point of butanol?", "Do you mean 1-butanol or 2-butanol?",
                      [{"name": "get_boiling_point", "args": {}, "result": {"status": "ambiguous"}}])
    assert scoring.check(amb, {"clarify": True})["asked_to_clarify"]
    guess = scoring.Run(amb.question, "Butanol boils at 390.9 K. Did you mean 1-butanol?", amb.calls)
    assert not scoring.check(guess, {"clarify": True})["asked_to_clarify"]
    out = scoring.Run("Boiling point of toluene?", "I can't estimate it: toluene is outside the model's domain.", [])
    assert scoring.check(out, {"decline": True, "no_temperature": True}) == {
        "numbers_supported": True, "declined": True, "no_temperature": True}


def test_range_checks():
    result = {"status": "ok", "range": {"low": {"kelvin": 423.2}, "high": {"kelvin": 433.2}},
              "filters": {"families": ["alcohol/phenol"]}, "predicted": {"candidates": []}}
    r = scoring.Run("Alcohols boiling between 150 and 160 °C, including predictions?", "...",
                    [{"name": "find_compounds_in_range", "args": {}, "result": result}])
    c = scoring.check(r, {"tool": "find_compounds_in_range", "range_k": [423.15, 433.15], "predicted": True,
                          "families": ["alcohol/phenol"]})
    assert c == {"numbers_supported": True, "right_tool": True, "right_range": True, "predicted_as_asked": True,
                 "right_filter": True}


def test_alternatives():
    expect = {"any_of": [{"status": "measured", "kelvin": 430.1, "mentions_value": True}, {"clarify": True}]}
    assert scoring.check(run("Did you mean 1-hexanol?"), expect)["acceptable"]
    assert scoring.check(run("It boils at 430.1 K."), expect)["acceptable"]
    assert not scoring.check(run("No idea."), expect)["acceptable"]
