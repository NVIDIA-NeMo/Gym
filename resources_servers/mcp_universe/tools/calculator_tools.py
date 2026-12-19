# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from mcp-server-calculator (mcp_server_calculator/calculator.py), the calculator MCP
# server MCP-Universe's financial_analysis tasks declare. `evaluate` is the upstream function
# unchanged; the FastMCP registration is replaced by the Gym resources-server route in app.py.

"""The calculator MCP server tool, exposed as a Gym resources-server route."""

from __future__ import annotations

import ast
import math
import operator


def evaluate(expression: str) -> str:
    allowed_operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
    }
    allowed_names = {k: getattr(math, k) for k in dir(math) if not k.startswith("__")}
    allowed_names.update({"pi": math.pi, "e": math.e})

    def eval_expr(node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in allowed_names:
                return allowed_names[node.id]
            raise ValueError(f"Unknown identifier: {node.id}")
        if isinstance(node, ast.BinOp):
            left = eval_expr(node.left)
            right = eval_expr(node.right)
            if type(node.op) in allowed_operators:
                return allowed_operators[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -eval_expr(node.operand)
        if isinstance(node, ast.Call):
            func = eval_expr(node.func)
            args = [eval_expr(arg) for arg in node.args]
            return func(*args)
        raise ValueError(f"Unsupported operation: {ast.dump(node)}")

    expression = expression.replace("^", "**").replace("×", "*").replace("÷", "/")
    parsed_expr = ast.parse(expression, mode="eval")
    result = eval_expr(parsed_expr.body)
    return str(result)


async def calculate(expression: str) -> str:
    """Evaluate an expression using arithmetic and Python math names."""
    return evaluate(expression)
