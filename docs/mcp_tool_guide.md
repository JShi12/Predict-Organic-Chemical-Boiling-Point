# Wrapping a research model as an MCP tool

A short guide for researchers who have a validated property model and want colleagues to query it through an AI
assistant (Claude Desktop, Claude Code or any other Model Context Protocol (MCP) client) without the assistant
giving numbers the model can't support. It describes the pattern used for this project's boiling-point assistant
(`src/boiling_point/assistant/`); the evaluation is in [`07_Assistant.ipynb`](../07_Assistant.ipynb).

## 1. The pattern

Split the work into three steps, each its own code path, and return a **status** with every answer:

| Step | What it does | Rule |
|---|---|---|
| Resolve | name, SMILES, InChI or InChIKey → one structure | Ambiguous names return candidates; the client asks the user. Never guess |
| Look up | measured values, by structure | A measured value comes before any prediction, with its source. Known-bad values are flagged, never reported as measured |
| Predict | the model's estimate and interval | Only inside a domain gate (section 2). Outside it, return the reasons and the nearest training compounds without their values, and say not to estimate |

Then:
- **Compute every number in code**, including unit conversions and rounding (here 0.1 K, 0.01 for probabilities). The
  language model only quotes. Rounding also keeps recorded replays identical across platforms.
- **Put the rules in two places.** The server instructions hold them all ("never state a number a tool did not
  return", "ask when a name is ambiguous"), and each tool description repeats the ones that apply to it, because not
  every client passes server instructions to the model.
- **Don't return a number you don't want quoted.** Outside-domain results here first listed the nearest analogues'
  boiling points, with a warning not to estimate from them. In 5 of 6 such answers the client declined, then quoted
  them anyway. The tool now names the analogues without their values.
- **Make the tools read-only and idempotent**, and say so in the tool annotations. Cache every network call, and offer
  an offline mode that uses the cache only.

A minimal server with the MCP Python SDK (v2):

```python
from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

server = MCPServer(name="boiling-point", instructions=RULES)
hints = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=True)

@server.tool(name="get_boiling_point", description=GET_DESCRIPTION, annotations=hints, structured_output=True)
def get_boiling_point(query: str) -> dict:
    return assistant.get_boiling_point(query)   # {"status": "measured" | "predicted" | "outside domain" | ..., ...}

server.run()   # stdio transport, launched by the client
```

## 2. The domain gate

The gate decides which questions the model may answer. Build it from the training data, then test it on data it
hasn't seen.
- **Start with hard rules the training set implies:** elements, rings, size range, families, and the combinations of
  functional groups that occur in training compounds. Checking groups one at a time isn't enough: it admits
  combinations that training never had.
- **Check that every atom is explained.** Pattern-based family assignment can miss a group entirely. Here an
  N-nitroso compound matched no pattern and passed as an alkene, until a rule required every N and O atom to lie in a
  recognised group.
- **Set the similarity threshold from coverage by similarity bin,** not by intuition.
- **Look at coverage by multiplicity, not only by group.** On held-out folds, alcohols with one OH group were covered
  0.975 of the time, but those with two only 0.736, so the gate now declines compounds with more than one OH group,
  and also those with more than two C–C multiple bonds.
- **Fix the failure criteria before testing** on an external set. Here the gate counted as insufficient if the upper
  Wilson bound for its coverage was below 0.80, or if its MAE was more than twice the familiar MAE. If you tighten the
  gate after seeing that set, report both versions, and treat the tightened one's figures on that set as descriptive
  only.

## 3. Provenance

- Decide a **precedence rule** for measured values: which source wins and when a disagreement is reported. Choose
  the disagreement threshold from data, e.g. the spread between independent sources.
- **Look values up by structure, never by name.** Names collide, and one name can cover several isomers.
- **Treat "not found" and "request failed" as different results.** A failed request must be retried, not recorded as
  a miss. Also check how the search reports several matches. Here a NIST search by InChI that matched several entries
  returned a result list, which the code first misread as "not found".

## 4. Evaluation

1. **Tool level, no language model.** Rebuild the deployed pipeline once per cross-validation fold, each time without
   that fold, and hide the fold's labels from the lookup index. Then score:
   - lookups against the precedence rule;
   - error, interval coverage and width on the held-out compounds;
   - calibration of any probability (Brier skill and reliability bins);
   - ranking tools against simple baselines.
2. **End to end with a language model.** Write questions, each with its expected behaviour and the tool call a
   correct client would make. Run those reference calls through the tools, so no expectation is typed from memory.
   Score each answer deterministically:
   - the right tool was called;
   - every number is supported by a tool result (count only numbers with a unit or a decimal point, and ignore
     locants, SMILES and numbers from the question);
   - the source is stated;
   - a clarifying question is asked when it should be.

   Compute 95% intervals by bootstrapping over questions, since repeated runs of one question aren't independent.
   Record the language model's responses so CI replays the evaluation offline at no cost.
3. **Claim only what was tested:** "works with the client tested", for compounds inside the gate.
