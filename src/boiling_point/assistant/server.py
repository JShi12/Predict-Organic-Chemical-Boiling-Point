"""MCP server for the boiling-point assistant (stdio transport).

    boiling-point-mcp [--offline] [--cache-dir DIR]
    python -m boiling_point.assistant.server [--offline]

Three read-only tools: resolve_compound, get_boiling_point and
find_compounds_in_range (logic in tools.py). The only network access is to
PubChem (name resolution) and the NIST Chemistry WebBook (live lookups for
compounds without a committed NIST result), both cached; --offline uses the
caches only. Not every client passes the server instructions to the model, so
each tool description repeats the rules that apply to it.
"""
import argparse
from pathlib import Path
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from pydantic import Field

from . import search
from .tools import Assistant

INSTRUCTIONS = """\
Boiling-point assistant: measured normal boiling points with their sources, and model estimates with 90% intervals \
for acyclic compounds of C, H, N and O in four families (alkanes, alkenes/alkynes, alcohols, amines).
Rules:
1. Never state a boiling point, or any other number, that a tool did not return. Quote temperatures as the tool gives \
them (kelvin and Celsius are both provided); never convert or round them yourself.
2. Always say where a value comes from: measured (give the source), literature value not verified, flagged, or the \
model's estimate (give the 90% interval).
3. All values are normal boiling points at 1 atm. For other pressures, say these tools cannot answer.
4. If a name is ambiguous, ask the user which compound they mean; never pick one yourself.
5. Never estimate a boiling point from analogues or general knowledge, in particular when a tool says a compound is \
outside the validated domain.
6. Never report a flagged value as the boiling point: give the reason it was flagged instead.
7. In range searches, give measured compounds first; predicted candidates are predictions, each with its probability \
of lying in the range and its interval. Say what was searched and what isn't covered, and that only boiling point was \
considered.
"""

GET_DESCRIPTION = """\
Normal boiling point (1 atm) of one compound, given by name, SMILES, InChI or InChIKey (resolved internally: pass the \
user's text as it is). The result's status is one of:
- "measured": the value and its source (NIST values carry the number of measurements and their range);
- "literature value, unverified": a literature label the audit could not confirm; say so, and give the model's \
estimate if one is included;
- "flagged": a value known to be unreliable (e.g. an estimate, a reduced-pressure value): never report it as the \
boiling point; give the reason, and the model's estimate if one is included;
- "predicted": the model's estimate with its 90% interval (inside the validated domain only);
- "outside domain": no estimate; give the reasons and never estimate from the listed analogues or from general \
knowledge;
- "ambiguous" (ask the user which candidate they mean), "not found", "not supported" (mixtures, salts, ions) or \
"error".
"variants" lists stereoisomers or isotopic variants with their own values: give each with its label. Quote \
temperatures exactly as returned, with the source."""

RESOLVE_DESCRIPTION = """\
Identify a compound from a name, SMILES, InChI or InChIKey: its canonical SMILES, InChIKey and name. For an ambiguous \
name (e.g. "butanol") the result lists candidate structures: ask the user which one they mean, never pick one. \
"not found" may list near matches; "not supported" covers mixtures, salts and charged species. get_boiling_point \
resolves names itself, so call this only to check what a name refers to."""

RANGE_DESCRIPTION = f"""\
Compounds whose normal boiling point (1 atm) lies in [low, high], ends included; unit "K" or "°C". Measured compounds \
come first (literature labels that passed the label audit, and NIST values); flagged and unverified literature values \
are left out. With include_predicted=true, also the top k unmeasured candidates from a PubChem subset inside the \
validated domain, ranked by the model's probability that the boiling point lies in the range, each with its estimate \
and 90% interval: present these as predictions, never as measurements. Optional filters: families (any of \
{", ".join(search.FAMILIES)}) and max_heavy_atoms. Tell the user what was searched and what isn't covered, as the \
result states, and that only boiling point was considered: not toxicity, cost or availability."""


def build(assistant: Assistant, offline: bool = False) -> MCPServer:
    server = MCPServer(name="boiling-point", instructions=INSTRUCTIONS)
    hints = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=not offline)

    @server.tool(name="resolve_compound", description=RESOLVE_DESCRIPTION, annotations=hints, structured_output=True)
    def resolve_compound(query: Annotated[str, Field(description="a compound name, SMILES, InChI or InChIKey")]) -> dict:
        return assistant.resolve_compound(query)

    @server.tool(name="get_boiling_point", description=GET_DESCRIPTION, annotations=hints, structured_output=True)
    def get_boiling_point(query: Annotated[str, Field(description="a compound name, SMILES, InChI or InChIKey")]) -> dict:
        return assistant.get_boiling_point(query)

    @server.tool(name="find_compounds_in_range", description=RANGE_DESCRIPTION, annotations=hints, structured_output=True)
    def find_compounds_in_range(
        low: Annotated[float, Field(description="lower end of the boiling-point range")],
        high: Annotated[float, Field(description="upper end of the boiling-point range")],
        unit: Annotated[str, Field(description='"K" or "°C"')] = "K",
        families: Annotated[list[str] | None, Field(description="keep only these compound families")] = None,
        max_heavy_atoms: Annotated[int | None, Field(description="keep only compounds with at most this many "
                                                                 "non-hydrogen atoms", ge=1)] = None,
        include_predicted: Annotated[bool, Field(description="also list unmeasured candidates ranked by the "
                                                             "model")] = False,
        k: Annotated[int, Field(description="number of predicted candidates", ge=1, le=search.MAX_K)] = 10,
    ) -> dict:
        return assistant.find_compounds_in_range(low, high, unit, families, max_heavy_atoms, include_predicted, k)

    return server


def main(argv=None):
    parser = argparse.ArgumentParser(prog="boiling-point-mcp", description=__doc__.split("\n\n")[0])
    parser.add_argument("--offline", action="store_true",
                        help="no network: PubChem and NIST answers come only from the caches")
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help="where PubChem and NIST answers are cached (default data/assistant_cache)")
    args = parser.parse_args(argv)
    build(Assistant(offline=args.offline, cache_dir=args.cache_dir), offline=args.offline).run("stdio")


if __name__ == "__main__":
    main()
