# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Bounded decimal calculator. Parse expressions without running user code."""

import ast
import operator
from decimal import Decimal, localcontext


OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def _round(value, digits=0):
    return value.quantize(Decimal(1).scaleb(-int(digits)))


def _mean(*values):
    return sum(values) / len(values)


FUNCTIONS = {"sum": lambda *x: sum(x, Decimal(0)), "mean": _mean, "round": _round, "min": min, "max": max, "abs": abs}


def calculate(expression: str) -> dict:
    """Return the same USDC-friendly decimal strings as the market tools."""

    def read(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if isinstance(node.value, int):
                return Decimal(node.value)
            return Decimal(ast.get_source_segment(expression, node))
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](read(node.left), read(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            val = read(node.operand)
            return val if isinstance(node.op, ast.UAdd) else val.copy_negate()
        if (
            isinstance(node, ast.Call)
            and not node.keywords
            and isinstance(node.func, ast.Name)
            and node.func.id in FUNCTIONS
        ):
            return FUNCTIONS[node.func.id](*(read(x) for x in node.args))
        raise ValueError("unsupported expression")

    try:
        if not isinstance(expression, str) or len(expression) > 32768:
            raise ValueError("unsupported expression")
        with localcontext() as ctx:
            ctx.prec = 50
            num = read(ast.parse(expression, mode="eval").body)
            if not num.is_finite() or abs(num.adjusted()) > 32768:
                raise ValueError("result out of range")
            return {"status": "ok", "value": format(num.normalize() if num == num.to_integral_value() else num, "f")}
    except (ValueError, TypeError, ArithmeticError, SyntaxError, RecursionError) as exc:
        return {"status": "error", "message": str(exc)}
