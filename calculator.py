"""Safe arithmetic calculator exposed to the LLM as a tool.

Expressions are parsed with the `ast` module and evaluated by walking a small
whitelist of AST nodes. Nothing is ever passed to `eval`/`exec`, so the model
cannot run arbitrary code. Supported: numbers, + - * / // % **, unary +/-,
and the functions sqrt, abs, round, min, max, log (natural), log10.
"""

from __future__ import annotations

import ast
import math
import operator
from typing import Callable, Union

Number = Union[int, float]

MAX_EXPRESSION_LENGTH = 500
MAX_EXPONENT = 1000
MAX_INT_DIGITS = 2000  # guards against e.g. 9**9**9 blowing up memory/time

_BINARY_OPS: dict[type, Callable[[Number, Number], Number]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type, Callable[[Number], Number]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_FUNCTIONS: dict[str, Callable[..., Number]] = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "log": math.log,
    "log10": math.log10,
}

_CONSTANTS: dict[str, Number] = {"pi": math.pi, "e": math.e}


class CalculatorError(ValueError):
    """Raised for any invalid or unsafe expression."""


def _eval_node(node: ast.AST) -> Number:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise CalculatorError(f"unsupported constant: {node.value!r}")
        return node.value

    if isinstance(node, ast.Name):
        if node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        raise CalculatorError(f"unknown name: {node.id!r}")

    if isinstance(node, ast.UnaryOp):
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise CalculatorError("unsupported unary operator")
        return op(_eval_node(node.operand))

    if isinstance(node, ast.BinOp):
        op = _BINARY_OPS.get(type(node.op))
        if op is None:
            raise CalculatorError("unsupported binary operator")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise CalculatorError(f"exponent too large (max {MAX_EXPONENT})")
        return op(left, right)

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS:
            raise CalculatorError("unsupported function call")
        if node.keywords:
            raise CalculatorError("keyword arguments are not supported")
        args = [_eval_node(arg) for arg in node.args]
        return _FUNCTIONS[node.func.id](*args)

    raise CalculatorError(f"unsupported expression element: {type(node).__name__}")


def calculate(expression: str) -> str:
    """Evaluate an arithmetic expression and return the result as a string.

    Raises CalculatorError on invalid input (the agent loop turns that into an
    `is_error` tool result that the model can react to).
    """
    if not isinstance(expression, str):
        raise CalculatorError("expression must be a string")
    expr = expression.strip()
    if not expr:
        raise CalculatorError("empty expression")
    if len(expr) > MAX_EXPRESSION_LENGTH:
        raise CalculatorError(f"expression too long (max {MAX_EXPRESSION_LENGTH} chars)")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise CalculatorError(f"syntax error: {exc.msg}") from exc
    try:
        result = _eval_node(tree)
    except CalculatorError:
        raise
    except ZeroDivisionError as exc:
        raise CalculatorError("division by zero") from exc
    except (OverflowError, ValueError, TypeError) as exc:
        raise CalculatorError(f"math error: {exc}") from exc

    if isinstance(result, int) and result.bit_length() > MAX_INT_DIGITS * 3:
        raise CalculatorError("result too large")
    if isinstance(result, float) and (math.isnan(result) or math.isinf(result)):
        raise CalculatorError("result is not a finite number")
    if isinstance(result, float) and result.is_integer() and abs(result) < 1e15:
        return str(int(result))
    return str(result)


# Tool definition in the format expected by the Messages API `tools` parameter.
CALCULATOR_TOOL: dict = {
    "name": "calculator",
    "description": (
        "Evaluate an arithmetic expression exactly. Use this for every "
        "calculation instead of doing arithmetic in your head. "
        "Supports + - * / // % **, parentheses, and functions "
        "sqrt, abs, round, min, max, log, log10; constants pi and e."
    ),
    "strict": True,  # API guarantees input validates against the schema
    "input_schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "expression": {
                "type": "string",
                "description": "Arithmetic expression, e.g. '(1234 * 5678) + 90'",
            }
        },
        "required": ["expression"],
    },
}
