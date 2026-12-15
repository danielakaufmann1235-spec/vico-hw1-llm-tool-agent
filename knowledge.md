# Homework 1 — Python script for an LLM API (`Domaci ukol c. 1`)

**Assignment (Czech, unit 12; full text in `assignment.md` next to this file):** "Napiš Python skript, který zavolá LLM API, použije nástroj (např. výpočetní funkci) a vrátí odpověď zpět LLM." — a Python script that calls an LLM API, lets the model use a tool (a calculation function), and returns the tool result back to the LLM.

## What it is

`llm_tool_agent.py` sends a question to Claude (Anthropic Messages API, official `anthropic` Python SDK) with one tool, `calculator`. When the model answers with `stop_reason == "tool_use"`, the script runs the calculator, sends the results back as `tool_result` blocks, and calls the API again until the model finishes with `stop_reason == "end_turn"` and a final text answer.

## Files

| File | Purpose |
|---|---|
| `llm_tool_agent.py` | CLI and agent loop (`run_agent`): request → tool_use → tool_result → repeat |
| `calculator.py` | Safe arithmetic evaluator (AST whitelist, no `eval`) and the tool schema |
| `test_agent.py` | 19 unit tests; no API key or network needed (client is faked) |
| `requirements.txt` | `anthropic>=0.40` |
| `assignment.md` | the homework prompt, Czech (copy for the GitHub repository) |

## How the loop works

1. Send `messages=[user question]` + `tools=[calculator]`.
2. `stop_reason == "tool_use"` → run **every** `tool_use` block in that turn, return all results in one `user` message.
3. A failing call (bad expression, division by zero, unknown tool) is returned as a `tool_result` with `is_error: true`, so the model can recover instead of the script crashing.
4. `stop_reason == "end_turn"` → print the text. A loop cap (`--max-iterations`, default 8), `refusal` and `max_tokens` stop the run with an error instead of hanging.

Default model: `claude-opus-5-5` (override with `--model` or the `MODEL` env var). By default every model is called through the plain (non-beta) Messages endpoint, `client.messages.create`. The `server-side-fallback-2026-07-01` beta with `fallbacks` (so a safety-classifier refusal is retried server-side for the current Opus/Sonnet models) is **opt-in**: set `ANTHROPIC_REFUSAL_FALLBACK=1` (or `true`/`yes`) or pass `--refusal-fallback`.

## How to run

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...        # required, never stored in the repo
python3 llm_tool_agent.py "What is (1234 * 5678) + 90?"
python3 llm_tool_agent.py --verbose "What is 17% of 2,340 divided by sqrt(9)?"
```

(With `ant auth login` the SDK can also pick up that profile; the script checks `ANTHROPIC_API_KEY` only.)

## Example run

```
$ python3 llm_tool_agent.py --verbose "What is (1234 * 5678) + 90?"
[turn 1] stop_reason=tool_use
[tool] calculator({"expression": "(1234 * 5678) + 90"}) -> 7006742
[turn 2] stop_reason=end_turn
(1234 * 5678) + 90 = 7006742.
```

The tool line is the real output of `calculator.calculate("(1234 * 5678) + 90")` (verified by the unit tests). The two `[turn]` lines and the final sentence above are **illustrative** — no live API call was made when this project was written (no key on the authoring machine); run the command yourself to see the real answer text.

## Tests

```bash
python3 -m unittest -v test_agent     # 19 tests, OK, ~1 ms, no API key needed
```

They cover: arithmetic and precedence, float formatting, functions/constants, rejection of code execution (`__import__`, `lambda`, unknown names), math errors, the full tool round trip, several tool calls in one turn, `is_error` results, the iteration cap, and model/fallback selection.

## Safety notes

- The calculator parses with `ast` and evaluates only whitelisted nodes; it never calls `eval`.
- Limits: expression length 500 chars, exponent magnitude 1000, huge integers rejected.
- No API key is hardcoded; the script exits with a clear message if `ANTHROPIC_API_KEY` is unset.
