"""The end-to-end evaluation harness (scripts/evaluate_assistant_llm.py)
without an API key: a scripted stand-in for the LLM calls the real MCP server
over stdio; its turns are recorded, then replayed, and the replay must give
the same answers and scores. If the committed recordings of the real LLM
evaluation exist, they must replay offline to the committed summary."""
import asyncio
import importlib.util
import json
import re
from pathlib import Path

import pytest

pytest.importorskip("mcp")
pytest.importorskip("pydantic_ai")
pytest.importorskip("fastmcp")
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart  # noqa: E402
from pydantic_ai.models.function import FunctionModel  # noqa: E402

pytestmark = pytest.mark.assistant
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("evaluate_assistant_llm", ROOT / "scripts/evaluate_assistant_llm.py")
harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harness)

QUESTIONS = [
    {"id": "t1", "type": "common name", "question": "What is the boiling point of 1-hexanol?",
     "expect": {"tool": "get_boiling_point", "status": "measured", "kelvin": 430.1, "mentions_value": True,
                "source": ["literature"]}},
    {"id": "t2", "type": "ambiguous name", "question": "What is the boiling point of butanol?",
     "expect": {"tool": "get_boiling_point", "clarify": True}},
]
calls = {"n": 0}


def scripted(messages, info):
    """Ask get_boiling_point about the compound in the question, then answer from its result."""
    calls["n"] += 1
    returns = [p for m in messages for p in m.parts if isinstance(p, ToolReturnPart)]
    if not returns:
        question = messages[0].parts[-1].content
        compound = re.search(r"of (.+)\?", question).group(1)
        return ModelResponse(parts=[ToolCallPart("get_boiling_point", {"query": compound})])
    r = returns[-1].content if isinstance(returns[-1].content, dict) else json.loads(returns[-1].content)
    if r["status"] == "ambiguous":
        names = " or ".join(c["name"] for c in r["candidates"])
        return ModelResponse(parts=[TextPart(f"Which one do you mean: {names}?")])
    t = r["boiling_point"]
    return ModelResponse(parts=[TextPart(f"It boils at {t['kelvin']} K ({t['celsius']} °C); source: {r['source']}.")])


def run_mode(mode, recordings, cache):
    model = harness.RecordingModel(FunctionModel(scripted, model_name="scripted"), "scripted", mode, recordings)
    rows = asyncio.run(harness.evaluate(QUESTIONS, model, offline=True, cache_dir=cache, runs=2))
    return rows, model


def test_record_then_replay(tmp_path):
    rec, cache = tmp_path / "recordings", tmp_path / "cache"
    recorded, model = run_mode("record", rec, cache)
    n_files = len(list(model.directory.glob("*.json")))
    assert model.calls == calls["n"] == n_files == 8           # 2 questions x 2 runs x 2 turns (tool call, answer)
    replayed, model = run_mode("replay", rec, cache)
    assert model.calls == 0 and calls["n"] == 8                # nothing asked of the stand-in LLM
    strip = [{k: v for k, v in r.items() if k != "seconds"} for r in recorded]
    assert strip == [{k: v for k, v in r.items() if k != "seconds"} for r in replayed]
    assert all(r["passed"] for r in recorded), [r["checks"] for r in recorded]
    assert recorded[0]["answer"].startswith("It boils at 430.1 K (156.9 °C)")


def test_replay_misses_raise(tmp_path):
    model = harness.RecordingModel(FunctionModel(scripted, model_name="scripted"), "scripted", "replay", tmp_path)
    with pytest.raises(Exception, match="no recording"):
        asyncio.run(harness.evaluate(QUESTIONS[:1], model, offline=True, cache_dir=tmp_path, runs=1))


def test_committed_recordings_replay_to_the_committed_summary(tmp_path):
    summary_path = ROOT / "results/assistant_eval/llm_eval.json"
    if not summary_path.exists() or not any(harness.RECORDINGS.rglob("*.json")):
        pytest.skip("the LLM evaluation has not been recorded yet")
    committed = json.loads(summary_path.read_text())
    replayed = harness.main(["--mode", "replay", "--model", committed["model"], "--out", str(tmp_path)])
    for key in ("questions", "answers", "pass_rate", "unsupported_number_rate", "by_type"):
        assert replayed[key] == committed[key], key
