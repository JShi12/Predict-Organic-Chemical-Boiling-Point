"""Smoke test of the MCP server over stdio: start it as a client would, list
its tools and call each once. Offline with an empty cache, so no PubChem or
NIST request is made. Needs the `assistant` extra (the MCP SDK)."""
import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp")
from mcp.client import Client                      # noqa: E402
from mcp.client.stdio import StdioServerParameters  # noqa: E402

pytestmark = pytest.mark.assistant
ROOT = Path(__file__).resolve().parents[1]


def run(cache_dir):
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "boiling_point.assistant.server", "--offline", "--cache-dir", str(cache_dir)],
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, cwd=str(ROOT))

    async def session():
        async with Client(params) as client:
            tools = (await client.list_tools()).tools
            calls = {
                "resolve_compound": {"query": "butanol"},
                "get_boiling_point": {"query": "3-decyne"},
                "find_compounds_in_range": {"low": 150, "high": 160, "unit": "°C", "families": ["amine"],
                                            "include_predicted": True, "k": 2},
            }
            results = {name: await client.call_tool(name, args) for name, args in calls.items()}
            bad = await client.call_tool("find_compounds_in_range", {"low": 150, "high": 160, "k": 0})
            return client.instructions, tools, results, bad

    return asyncio.run(session())


def test_server_over_stdio(tmp_path):
    instructions, tools, results, bad = run(tmp_path)
    assert "Never state a boiling point" in instructions
    assert {t.name for t in tools} == {"resolve_compound", "get_boiling_point", "find_compounds_in_range"}
    for t in tools:
        assert t.annotations.read_only_hint and not t.annotations.open_world_hint   # offline
        assert t.output_schema is not None
    for name, r in results.items():
        assert not r.is_error, name
        assert json.loads(r.content[0].text) == r.structured_content
    assert results["resolve_compound"].structured_content["status"] == "ambiguous"
    bp = results["get_boiling_point"].structured_content
    assert (bp["status"], bp["boiling_point"]) == ("measured", {"kelvin": 449.0, "celsius": 175.9})
    found = results["find_compounds_in_range"].structured_content
    assert found["status"] == "ok" and len(found["predicted"]["candidates"]) == 2
    assert bad.is_error
    assert not list(tmp_path.iterdir())          # nothing fetched, nothing cached
