#!/usr/bin/env python3
"""Ask Claude a question and let it call the `calculator` tool.

Flow (agent loop):
  1. Send the user's question to the Messages API with the calculator tool.
  2. If the model answers with `stop_reason == "tool_use"`, run every
     requested tool call, send the results back as a `user` message with
     `tool_result` blocks, and call the API again.
  3. Repeat until `stop_reason == "end_turn"` (or the iteration cap is hit).

Usage:
    export ANTHROPIC_API_KEY=...
    python3 llm_tool_agent.py "What is (1234 * 5678) + 90?"
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Callable

from calculator import CALCULATOR_TOOL, CalculatorError, calculate

DEFAULT_MODEL = "claude-opus-5-5"  # current Claude Opus id; override with --model or MODEL
DEFAULT_MAX_TOKENS = 16000
DEFAULT_MAX_ITERATIONS = 8
FALLBACK_BETA = "server-side-fallback-2026-07-01"  # lets the API retry a declined request
FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}
FALLBACK_DEFAULT_MODELS = {"claude-opus-5-5", "claude-opus-5"}  # "default" routing is for these

SYSTEM_PROMPT = (
    "You are a helpful assistant. For any arithmetic, always call the "
    "calculator tool rather than computing in your head. Give a short final "
    "answer that states the result."
)

ToolFn = Callable[[dict[str, Any]], str]
Dispatcher = Callable[[str, dict[str, Any]], str]


def run_calculator_tool(tool_input: dict[str, Any]) -> str:
    """Execute the calculator tool; raises CalculatorError on bad input."""
    expression = tool_input.get("expression")
    if not isinstance(expression, str):
        raise CalculatorError("missing required string argument 'expression'")
    return calculate(expression)


TOOLS: dict[str, ToolFn] = {"calculator": run_calculator_tool}


def dispatch_tool(name: str, tool_input: dict[str, Any]) -> str:
    """Run a tool by name, raising LookupError for an unknown tool."""
    if name not in TOOLS:
        raise LookupError(f"unknown tool: {name}")
    return TOOLS[name](tool_input)


def _execute_tool_use(block: Any, dispatch: Dispatcher) -> dict[str, Any]:
    """Execute one tool_use block and build its tool_result block."""
    tool_use_id = block.id
    name = block.name
    tool_input = block.input if isinstance(block.input, dict) else {}
    try:
        output = dispatch(name, tool_input)
    except Exception as exc:  # tool errors go back to the model, never crash the loop
        return {
            "type": "tool_result",
            "tool_use_id": tool_use_id,
            "content": f"Error: {exc}",
            "is_error": True,
        }
    return {
        "type": "tool_result",
        "tool_use_id": tool_use_id,
        "content": output,
    }


REFUSAL_FALLBACK_ENV = "ANTHROPIC_REFUSAL_FALLBACK"
_TRUTHY = {"1", "true", "yes"}


def _refusal_fallback_enabled(refusal_fallback: bool | None) -> bool:
    """True/False forces the setting; None reads ANTHROPIC_REFUSAL_FALLBACK."""
    if refusal_fallback is not None:
        return refusal_fallback
    return os.environ.get(REFUSAL_FALLBACK_ENV, "").strip().lower() in _TRUTHY


def _call_model(client: Any, *, refusal_fallback: bool = False, **params: Any) -> Any:
    """One Messages request.

    The default is the plain (non-beta) `client.messages.create` endpoint: it
    works with any model and any plain API key, and the refusal-fallback beta
    only matters when a safety classifier declines a request (never for a plain
    calculator question). The `server-side-fallback-2026-07-01` beta is opt-in
    via ANTHROPIC_REFUSAL_FALLBACK=1 or --refusal-fallback; then the listed
    Opus/Sonnet models get `fallbacks` so a refusal is retried server-side.
    Unlisted models always use the plain endpoint."""
    if refusal_fallback and params["model"] in FALLBACK_DEFAULT_MODELS:
        return client.beta.messages.create(
            betas=[FALLBACK_BETA], fallbacks="default", **params
        )
    if refusal_fallback and params["model"] in FALLBACK_MODELS:
        return client.beta.messages.create(
            betas=[FALLBACK_BETA], fallbacks=[{"model": "claude-sonnet-5"}], **params
        )
    return client.messages.create(**params)


def extract_text(message: Any) -> str:
    return "".join(
        block.text for block in message.content if getattr(block, "type", None) == "text"
    ).strip()


def run_agent(
    question: str,
    *,
    client: Any,
    model: str = DEFAULT_MODEL,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    dispatch: Dispatcher = dispatch_tool,
    tools: list[dict[str, Any]] | None = None,
    trace: Callable[[str], None] | None = None,
    refusal_fallback: bool | None = None,
) -> str:
    """Run the tool-use loop and return the model's final text answer.

    `client` is an `anthropic.Anthropic` instance or any object with the same
    `messages.create(...)` interface (tests pass a fake).
    `refusal_fallback`: None reads ANTHROPIC_REFUSAL_FALLBACK (off by default;
    the plain endpoint is the default); True/False forces the beta fallback on/off.
    """
    use_fallback = _refusal_fallback_enabled(refusal_fallback)
    messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
    tool_defs = tools if tools is not None else [CALCULATOR_TOOL]
    log = trace or (lambda _msg: None)

    for iteration in range(max_iterations):
        response = _call_model(
            client,
            refusal_fallback=use_fallback,
            model=model,
            max_tokens=max_tokens,
            system=SYSTEM_PROMPT,
            tools=tool_defs,
            messages=messages,
        )
        stop_reason = getattr(response, "stop_reason", None)
        log(f"[turn {iteration + 1}] stop_reason={stop_reason}")

        if stop_reason == "end_turn":
            return extract_text(response)

        if stop_reason == "refusal":
            raise RuntimeError("the model declined the request (stop_reason=refusal)")

        if stop_reason == "tool_use":
            tool_uses = [
                b for b in response.content if getattr(b, "type", None) == "tool_use"
            ]
            if not tool_uses:
                raise RuntimeError("stop_reason is tool_use but no tool_use block was returned")
            # Echo the assistant's turn (including its tool_use blocks) back to the API.
            messages.append({"role": "assistant", "content": response.content})
            results = []
            for block in tool_uses:
                result = _execute_tool_use(block, dispatch)
                log(f"[tool] {block.name}({json.dumps(block.input, ensure_ascii=False)}) -> "
                    f"{result['content']}" + (" [error]" if result.get("is_error") else ""))
                results.append(result)
            messages.append({"role": "user", "content": results})
            continue

        # history would end with an assistant turn without a tool_result; sending it
        # back unchanged would be rejected by the API, so stop here and report it.
        raise RuntimeError(
            f"unexpected stop_reason: {stop_reason!r} (no tool call to answer); "
            f"partial text: {extract_text(response)!r}"
        )

    raise RuntimeError(f"agent loop did not finish within {max_iterations} iterations")


def build_client() -> Any:
    """Create the real Anthropic client; reads ANTHROPIC_API_KEY from the env."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit(
            "ANTHROPIC_API_KEY is not set. Export it first, e.g.\n"
            "  export ANTHROPIC_API_KEY=sk-ant-...\n"
            "and make sure the anthropic package is installed: pip install -r requirements.txt"
        )
    try:
        import anthropic  # imported lazily so the tests run without the SDK installed
    except ImportError as exc:
        raise SystemExit(
            "The 'anthropic' package is not installed. Run: pip install -r requirements.txt"
        ) from exc
    return anthropic.Anthropic()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ask an LLM a question; the model may call a calculator tool."
    )
    parser.add_argument("question", help='e.g. "What is (1234 * 5678) + 90?"')
    parser.add_argument("--model", default=os.environ.get("MODEL", DEFAULT_MODEL))
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--max-iterations", type=int, default=DEFAULT_MAX_ITERATIONS)
    parser.add_argument("--verbose", action="store_true", help="print each turn and tool call to stderr")
    parser.add_argument(
        "--refusal-fallback",
        action="store_true",
        help="use the server-side refusal-fallback beta (same as ANTHROPIC_REFUSAL_FALLBACK=1)",
    )
    args = parser.parse_args(argv)

    client = build_client()
    trace = (lambda msg: print(msg, file=sys.stderr)) if args.verbose else None
    try:
        answer = run_agent(
            args.question,
            client=client,
            model=args.model,
            max_tokens=args.max_tokens,
            max_iterations=args.max_iterations,
            trace=trace,
            refusal_fallback=True if args.refusal_fallback else None,
        )
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
