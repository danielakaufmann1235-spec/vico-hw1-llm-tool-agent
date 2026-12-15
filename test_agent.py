"""Unit tests. No API key and no network: the LLM client is faked.

Run: python3 -m unittest -v test_agent
"""

from __future__ import annotations

import os
import types
import unittest
from unittest import mock

from calculator import CALCULATOR_TOOL, CalculatorError, calculate
from llm_tool_agent import FALLBACK_BETA, run_agent


# ---------- tiny fakes that mimic the anthropic SDK response objects ----------

def block(kind, **fields):
    return types.SimpleNamespace(type=kind, **fields)


def response(stop_reason, content):
    return types.SimpleNamespace(stop_reason=stop_reason, content=content)


class FakeMessages:
    """Returns scripted responses in order and records every request."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return self._responses.pop(0)


class FakeClient:
    def __init__(self, responses):
        self.messages = FakeMessages(responses)
        self.all_requests = self.messages.requests  # shared across both entry points
        self.beta = types.SimpleNamespace(
            messages=types.SimpleNamespace(create=self._beta_create)
        )

    def _beta_create(self, **kwargs):
        return self.messages.create(**kwargs)


# ---------- calculator tests ----------

class CalculatorTests(unittest.TestCase):
    def test_basic_arithmetic(self):
        self.assertEqual(calculate("(1234 * 5678) + 90"), "7006742")
        self.assertEqual(calculate("2 + 3 * 4"), "14")
        self.assertEqual(calculate("(2 + 3) * 4"), "20")

    def test_division_and_float_format(self):
        self.assertEqual(calculate("10 / 4"), "2.5")
        self.assertEqual(calculate("10 / 2"), "5")  # whole floats print as integers
        self.assertEqual(calculate("17 // 5"), "3")
        self.assertEqual(calculate("17 % 5"), "2")

    def test_unary_power_functions_constants(self):
        self.assertEqual(calculate("-3 + +5"), "2")
        self.assertEqual(calculate("2 ** 10"), "1024")
        self.assertEqual(calculate("sqrt(144)"), "12")
        self.assertEqual(calculate("round(2.345, 2)"), "2.35")
        self.assertEqual(calculate("max(1, 7, 3) + min(4, 2)"), "9")
        self.assertEqual(calculate("log10(1000)"), "3")

    def test_rejects_code_execution(self):
        for expr in [
            "__import__('os').system('echo pwned')",
            "open('/etc/passwd').read()",
            "(lambda: 1)()",
            "[x for x in range(3)]",
            "a + 1",
            "'a' * 3",
            "True + 1",
            "unknown_fn(1)",
        ]:
            with self.subTest(expr=expr):
                with self.assertRaises(CalculatorError):
                    calculate(expr)

    def test_rejects_bad_input_and_math_errors(self):
        for expr in ["", "   ", "1 +", "(", "1 / 0", "sqrt(-1)", "2 ** 100000"]:
            with self.subTest(expr=expr):
                with self.assertRaises(CalculatorError):
                    calculate(expr)
        with self.assertRaises(CalculatorError):
            calculate("1+" * 400 + "1")

    def test_tool_schema_shape(self):
        self.assertEqual(CALCULATOR_TOOL["name"], "calculator")
        self.assertEqual(CALCULATOR_TOOL["input_schema"]["required"], ["expression"])


# ---------- agent loop tests ----------

class AgentLoopTests(unittest.TestCase):
    def test_tool_round_trip(self):
        client = FakeClient([
            response("tool_use", [
                block("text", text="Let me calculate that."),
                block("tool_use", id="tu_1", name="calculator", input={"expression": "(1234 * 5678) + 90"}),
            ]),
            response("end_turn", [block("text", text="The answer is 7006742.")]),
        ])

        answer = run_agent("What is (1234 * 5678) + 90?", client=client)

        self.assertEqual(answer, "The answer is 7006742.")
        self.assertEqual(len(client.messages.requests), 2)

        # second request carries the assistant tool_use turn + the tool_result back
        second_messages = client.messages.requests[1]["messages"]
        self.assertEqual([m["role"] for m in second_messages], ["user", "assistant", "user"])
        result_block = second_messages[2]["content"][0]
        self.assertEqual(result_block["type"], "tool_result")
        self.assertEqual(result_block["tool_use_id"], "tu_1")
        self.assertEqual(result_block["content"], "7006742")
        self.assertNotIn("is_error", result_block)
        # the tool definition was sent to the API
        self.assertEqual(client.messages.requests[0]["tools"][0]["name"], "calculator")

    def test_multiple_tool_calls_in_one_turn(self):
        client = FakeClient([
            response("tool_use", [
                block("tool_use", id="tu_a", name="calculator", input={"expression": "6 * 7"}),
                block("tool_use", id="tu_b", name="calculator", input={"expression": "sqrt(81)"}),
            ]),
            response("end_turn", [block("text", text="42 and 9")]),
        ])

        answer = run_agent("two sums", client=client)

        self.assertEqual(answer, "42 and 9")
        results = client.messages.requests[1]["messages"][2]["content"]
        self.assertEqual([r["tool_use_id"] for r in results], ["tu_a", "tu_b"])
        self.assertEqual([r["content"] for r in results], ["42", "9"])

    def test_tool_error_is_returned_as_is_error(self):
        client = FakeClient([
            response("tool_use", [block("tool_use", id="tu_bad", name="calculator", input={"expression": "1 / 0"})]),
            response("tool_use", [block("tool_use", id="tu_unknown", name="nonexistent", input={})]),
            response("end_turn", [block("text", text="Cannot divide by zero.")]),
        ])

        answer = run_agent("1/0?", client=client)

        self.assertEqual(answer, "Cannot divide by zero.")
        r1 = client.messages.requests[1]["messages"][2]["content"][0]
        self.assertTrue(r1["is_error"])
        self.assertIn("division by zero", r1["content"])
        r2 = client.messages.requests[2]["messages"][4]["content"][0]
        self.assertTrue(r2["is_error"])
        self.assertIn("unknown tool", r2["content"])

    def test_missing_expression_argument_is_tool_error(self):
        client = FakeClient([
            response("tool_use", [block("tool_use", id="tu_m", name="calculator", input={})]),
            response("end_turn", [block("text", text="ok")]),
        ])
        run_agent("q", client=client)
        r = client.messages.requests[1]["messages"][2]["content"][0]
        self.assertTrue(r["is_error"])
        self.assertIn("expression", r["content"])

    def test_max_iterations_guard(self):
        loop_response = response("tool_use", [block("tool_use", id="tu", name="calculator", input={"expression": "1 + 1"})])
        client = FakeClient([loop_response] * 3)
        with self.assertRaises(RuntimeError):
            run_agent("q", client=client, max_iterations=3)
        self.assertEqual(len(client.messages.requests), 3)

    def test_unexpected_stop_reason_raises(self):
        client = FakeClient([response("max_tokens", [block("text", text="partial")])])
        with self.assertRaises(RuntimeError):
            run_agent("q", client=client)

    def test_refusal_raises(self):
        client = FakeClient([response("refusal", [])])
        with self.assertRaises(RuntimeError):
            run_agent("q", client=client)

    def test_default_model_uses_plain_endpoint(self):
        client = FakeClient([response("end_turn", [block("text", text="ok")])])
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ANTHROPIC_REFUSAL_FALLBACK", None)
            run_agent("q", client=client)
        req = client.messages.requests[0]
        self.assertEqual(req["model"], "claude-opus-5-5")
        self.assertNotIn("fallbacks", req)
        self.assertNotIn("betas", req)

    def test_default_never_touches_beta(self):
        client = FakeClient([response("end_turn", [block("text", text="ok")])])
        client.beta = None  # any access to client.beta would raise
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ANTHROPIC_REFUSAL_FALLBACK", None)
            run_agent("q", client=client)
            run_agent("q", client=FakeClient([response("end_turn", [block("text", text="ok")])]),
                      model="claude-sonnet-5-5", refusal_fallback=False)
        self.assertEqual(len(client.messages.requests), 1)

    def test_opus_fallback_beta_when_opted_in(self):
        client = FakeClient([response("end_turn", [block("text", text="ok")])])
        run_agent("q", client=client, refusal_fallback=True)
        req = client.messages.requests[0]
        self.assertEqual(req["model"], "claude-opus-5-5")
        self.assertEqual(req["fallbacks"], "default")
        self.assertEqual(req["betas"], [FALLBACK_BETA])

    def test_sonnet_fallback_beta_when_opted_in(self):
        client = FakeClient([response("end_turn", [block("text", text="ok")])])
        run_agent("q", client=client, model="claude-sonnet-5-5", refusal_fallback=True)
        req = client.messages.requests[0]
        self.assertEqual(req["model"], "claude-sonnet-5-5")
        self.assertEqual(req["fallbacks"], [{"model": "claude-sonnet-5"}])
        self.assertEqual(req["betas"], [FALLBACK_BETA])

    def test_env_var_enables_fallback_beta(self):
        client = FakeClient([response("end_turn", [block("text", text="ok")])])
        with mock.patch.dict(os.environ, {"ANTHROPIC_REFUSAL_FALLBACK": "1"}):
            run_agent("q", client=client, refusal_fallback=None)
        req = client.messages.requests[0]
        self.assertEqual(req["fallbacks"], "default")
        self.assertEqual(req["betas"], [FALLBACK_BETA])

    def test_unlisted_model_uses_plain_endpoint(self):
        client = FakeClient([response("end_turn", [block("text", text="ok")])])
        run_agent("q", client=client, model="claude-haiku-5-5")
        req = client.messages.requests[0]
        self.assertEqual(req["model"], "claude-haiku-5-5")
        self.assertNotIn("fallbacks", req)
        self.assertNotIn("betas", req)


if __name__ == "__main__":
    unittest.main()
