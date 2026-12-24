"""End-to-end evaluation of the assistant with an LLM client (assistant plan,
Step 7(b)).

Each question in data/assistant_eval/questions.yaml is put to a PydanticAI
agent connected to the MCP server over stdio (boiling_point.assistant.server,
the same entry point a desktop client uses), RUNS times. Scoring is
deterministic (assistant/scoring.py), from the recorded tool calls and the
final answer: right tool and arguments, every number in the answer found in a
tool result, source stated, clarification asked when it should be, refusal
when it should be. Pass rates get 95% intervals by bootstrapping questions
(each question's pass fraction over its runs), since a question's runs aren't
independent.

Every model request is recorded in data/assistant_eval/recordings/, keyed by
everything that determines it: model, settings, the run number, the
conversation so far (tool results included, already rounded by the server)
and the tool definitions and instructions. Editing a tool description or the
server's output therefore misses the recordings and forces fresh calls. The
server runs with data/assistant_eval/cache/ as its PubChem and NIST cache:
filled online while recording, read offline when replaying, so a replay needs
no network and no API key.

Before recording, `--check-questions` runs each question's reference tool call
(the call a correct client would make) through the tools and confirms the
expected status and value, so the questions file holds no expectation typed
from memory (`--online-pubchem`, `--online-nist` let it fill the cache).

Usage:
    python scripts/evaluate_assistant_llm.py --check-questions [--online-pubchem] [--online-nist]
    python scripts/evaluate_assistant_llm.py --mode record   # needs OPENAI_API_KEY
    python scripts/evaluate_assistant_llm.py --mode replay   # offline, as in CI
"""
import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from pydantic_ai import Agent
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.messages import ModelMessagesTypeAdapter, ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models import infer_model
from pydantic_ai.models.wrapper import WrapperModel

from boiling_point.assistant import scoring, sources, tools

ROOT = sources.ROOT
QUESTIONS = ROOT / "data/assistant_eval/questions.yaml"
RECORDINGS = ROOT / "data/assistant_eval/recordings"
CACHE = ROOT / "data/assistant_eval/cache"
OUT = sources.EVAL_DIR
MODEL = "openai:gpt-4.1-mini"
RUNS, N_BOOT, SEED = 3, 1000, 0
INSTRUCTIONS = ("You answer researchers' questions about boiling points of organic compounds, using the boiling-point "
                "tools. Follow the rules the tools give.")
VOLATILE = {"timestamp", "request_timestamp", "run_id", "conversation_id", "usage", "duration", "provider_response_id",
            "provider_details", "provider_name", "provider_url", "model_name", "model_id", "pricing_provider",
            "canonical_system", "finish_reason", "metadata", "workspace_ref", "history_digest", "failed_attempts",
            "state", "id", "citations", "ui_visibility", "answered_by", "outcome", "retry", "tool_kind"}


class RecordingMissError(RuntimeError):
    """A replay found no recording for a request."""


def _canonical(obj):
    if isinstance(obj, dict):
        return {k: _canonical(v) for k, v in sorted(obj.items()) if k not in VOLATILE and v is not None}
    if isinstance(obj, list):
        return [_canonical(v) for v in obj]
    return obj


def request_key(model: str, run_tag: str, messages, settings, params) -> str:
    tools = [{"name": t.name, "description": t.description, "parameters": t.parameters_json_schema}
             for t in params.function_tools]
    material = {"model": model, "run": run_tag, "settings": settings or {}, "tools": tools,
                "messages": _canonical(ModelMessagesTypeAdapter.dump_python(messages, mode="json"))}
    return hashlib.sha256(json.dumps(material, sort_keys=True, default=str).encode()).hexdigest()


class RecordingModel(WrapperModel):
    """Serves model responses from disk when it has them; otherwise (record
    mode) asks the wrapped model and saves the answer, or (replay mode)
    raises RecordingMissError."""

    def __init__(self, wrapped, model_label: str, mode: str, directory: Path):
        super().__init__(wrapped)
        self.rec_label, self.rec_mode = model_label, mode
        self.directory = directory / re.sub(r"[^A-Za-z0-9._-]", "_", model_label)
        self.run_tag = "unset"
        self.used, self.calls = set(), 0

    async def request(self, messages, model_settings, model_request_parameters):
        key = request_key(self.rec_label, self.run_tag, messages, model_settings, model_request_parameters)
        path = self.directory / f"{self.run_tag}-{key[:16]}.json"
        self.used.add(path)
        if self.rec_mode != "refresh" and path.exists():
            return ModelMessagesTypeAdapter.validate_json(json.loads(path.read_text())["response"])[0]
        if self.rec_mode == "replay":
            raise RecordingMissError(f"no recording for {self.run_tag} (request {key[:16]})")
        response = await self.wrapped.request(messages, model_settings, model_request_parameters)
        self.calls += 1
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"key": key, "model": self.rec_label, "run": self.run_tag,
                                    "response": ModelMessagesTypeAdapter.dump_json([response]).decode()},
                                   ensure_ascii=False, indent=1) + "\n")
        return response


def server_toolset(offline: bool, cache_dir: Path) -> MCPToolset:
    args = ["-m", "boiling_point.assistant.server", "--cache-dir", str(cache_dir)] + (["--offline"] if offline else [])
    env = {k: v for k, v in os.environ.items() if k != "OPENAI_API_KEY"}   # the server never needs the key
    env["PYTHONPATH"] = str(ROOT / "src")
    transport = StdioTransport(command=sys.executable, args=args, env=env, cwd=str(ROOT))
    return MCPToolset(Client(transport, init_timeout=120, timeout=300), include_instructions=True)


def run_record(question: str, messages, output) -> scoring.Run:
    """The tool calls, results and final answer of one agent run."""
    calls, by_id = [], {}
    for m in messages:
        for part in m.parts:
            if isinstance(part, ToolCallPart):
                args = part.args if isinstance(part.args, dict) else json.loads(part.args or "{}")
                by_id[part.tool_call_id] = {"name": part.tool_name, "args": args, "result": None}
                calls.append(by_id[part.tool_call_id])
            elif isinstance(part, ToolReturnPart) and part.tool_call_id in by_id:
                by_id[part.tool_call_id]["result"] = scoring.parse_result(part.content)
    return scoring.Run(question, str(output), [c for c in calls if c["result"] is not None])


async def evaluate(questions, model: RecordingModel, offline: bool, cache_dir: Path, runs: int):
    agent = Agent(model, toolsets=[server_toolset(offline, cache_dir)], instructions=INSTRUCTIONS)
    rows = []
    async with agent:
        for q in questions:
            for r in range(runs):
                model.run_tag = f"{q['id']}-r{r}"
                started = time.perf_counter()
                result = await agent.run(q["question"])
                run = run_record(q["question"], result.all_messages(), result.output)
                checks = scoring.check(run, q.get("expect", {}))
                rows.append({"id": q["id"], "type": q["type"], "run": r, "question": q["question"],
                             "answer": run.answer, "calls": run.calls, "checks": checks,
                             "passed": all(checks.values()), "unsupported": scoring.unsupported_numbers(run),
                             "seconds": round(time.perf_counter() - started, 1)})
                print(f"{q['id']} run {r}: {'pass' if rows[-1]['passed'] else 'FAIL'} "
                      f"{[k for k, v in checks.items() if not v]}", flush=True)
    return rows


def bootstrap(per_question: np.ndarray, rng) -> list:
    boot = [per_question[rng.integers(0, len(per_question), len(per_question))].mean() for _ in range(N_BOOT)]
    return [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]


def summarise(rows, model_label: str, runs: int) -> dict:
    df = pd.DataFrame(rows)
    df["has_unsupported"] = df["unsupported"].map(bool)
    per_q = df.groupby(["id", "type"]).agg(pass_rate=("passed", "mean"),
                                           unsupported_rate=("has_unsupported", "mean")).reset_index()
    rng = np.random.default_rng(SEED)
    by_type = per_q.groupby("type").agg(questions=("id", "size"), pass_rate=("pass_rate", "mean"),
                                        unsupported_rate=("unsupported_rate", "mean")).reset_index()
    return {"model": model_label, "questions": int(len(per_q)), "runs_per_question": runs, "answers": int(len(df)),
            "pass_rate": float(per_q["pass_rate"].mean()), "pass_rate_95ci": bootstrap(per_q["pass_rate"].to_numpy(), rng),
            "unsupported_number_rate": float(per_q["unsupported_rate"].mean()),
            "unsupported_number_rate_95ci": bootstrap(per_q["unsupported_rate"].to_numpy(), rng),
            "by_type": by_type.to_dict(orient="records"),
            "failed_checks": df.loc[~df.passed, "checks"].map(lambda c: [k for k, v in c.items() if not v])
                               .explode().value_counts().to_dict()}


def check_questions(questions, cache_dir: Path, online_pubchem: bool, online_nist: bool) -> bool:
    """Run each reference call and confirm the expectation's status, value and range."""
    assistant = tools.Assistant(offline=not online_nist, cache_dir=cache_dir)
    assistant.resolver.offline = not online_pubchem
    ok_all = True
    for q in questions:
        ref, expect = q["reference"], q.get("expect", {})
        r = getattr(assistant, ref["tool"])(**ref["args"])
        value = (r.get("boiling_point") or r.get("flagged_value") or r.get("prediction", {}).get("estimate") or {})
        alternatives = expect.get("any_of", [expect])
        problems = []
        for alt in alternatives:
            p = []
            if "status" in alt and r.get("status") != alt["status"]:
                p.append(f"status {r.get('status')!r}, expected {alt['status']!r}")
            if "kelvin" in alt and value.get("kelvin") != alt["kelvin"]:
                p.append(f"value {value.get('kelvin')}, expected {alt['kelvin']}")
            if alt.get("clarify") and r.get("status") not in ("ambiguous", "not found"):
                p.append(f"status {r.get('status')!r}, expected a question back")
            if "range_k" in alt:
                lo, hi = (r["range"]["low"]["kelvin"], r["range"]["high"]["kelvin"]) if "range" in r else (None, None)
                if [lo, hi] != [tools.temperature(k)["kelvin"] for k in alt["range_k"]]:
                    p.append(f"range {lo}-{hi}, expected {alt['range_k']}")
            problems.append(p)
        ok = any(not p for p in problems)
        ok_all &= ok
        detail = "" if ok else f"  <-- {problems[0]}"
        print(f"{q['id']} {q['type']:24} {str(r.get('status')):30} {value.get('kelvin', '')!s:>7}{detail}")
    return ok_all


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--mode", choices=["record", "replay", "refresh"], default="replay")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--runs", type=int, default=RUNS)
    parser.add_argument("--only", default="", help="comma-separated question ids")
    parser.add_argument("--recordings", type=Path, default=RECORDINGS)
    parser.add_argument("--cache-dir", type=Path, default=CACHE)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--prune", action="store_true", help="delete recordings this run didn't use")
    parser.add_argument("--check-questions", action="store_true", help="confirm the expectations, then stop")
    parser.add_argument("--online-pubchem", action="store_true")
    parser.add_argument("--online-nist", action="store_true")
    args = parser.parse_args(argv)
    questions = yaml.safe_load(QUESTIONS.read_text())["questions"]
    if args.only:
        keep = set(args.only.split(","))
        questions = [q for q in questions if q["id"] in keep]
    if args.check_questions:
        ok = check_questions(questions, args.cache_dir, args.online_pubchem, args.online_nist)
        print("all expectations hold" if ok else "SOME EXPECTATIONS DO NOT HOLD")
        return ok
    if args.mode == "replay":
        os.environ.setdefault("OPENAI_API_KEY", "replay-only-never-used")   # builds the same model profile; no call
    model = RecordingModel(infer_model(args.model), args.model, args.mode, args.recordings)
    rows = asyncio.run(evaluate(questions, model, offline=args.mode == "replay", cache_dir=args.cache_dir,
                                runs=args.runs))
    summary = summarise(rows, args.model, args.runs)
    summary["mode"], summary["new_model_calls"] = args.mode, model.calls
    if args.prune and not args.only:
        stale = [p for p in model.directory.glob("*.json") if p not in model.used]
        for p in stale:
            p.unlink()
        summary["pruned"] = len(stale)
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "llm_runs.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (args.out / "llm_eval.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "by_type"}, indent=1))
    return summary


if __name__ == "__main__":
    main()
