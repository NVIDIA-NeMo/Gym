# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Task-data schema for the code_gen server.

Rows use the legacy ``verifier_metadata`` bucket for ground truth (schemas are flat: core splices
its contents up before validating; ``legacy_location`` records today's wire placement). The wire
model ``CompCodingVerifyRequest`` (app.py:65) keeps ``verifier_metadata`` as
``Optional[Dict[str, Any]]``, so nothing here is wire-required — but note the sharp edge:
verify() hard-indexes ``verifier_metadata['unit_tests']`` after the empty-output early return, so
a row missing it CRASHES verify rather than scoring 0. ``UnitTests`` mirrors the app.py model of
the same name (LiveCodeBench format), which verify() applies via ``model_validate``.

Top-level ``hash_id``/``dataset``/``source`` are provenance columns undeclared on today's wire
request model (silently dropped in transit by pydantic's default extra='ignore').
"""

import ast
import dataclasses
import math
import operator
from dataclasses import dataclass
from typing import Any, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator


class UnitTests(BaseModel):
    """LiveCodeBench-format test bundle; mirrors ``UnitTests`` at app.py:55."""

    model_config = ConfigDict(extra="allow")

    type: Literal["unit-tests"] = Field(default="unit-tests", description="Test format; omitted means unit tests.")
    inputs: List[str] = Field(description="Stdin (or argument) payloads, one per test case.")
    outputs: List[str] = Field(description="Expected outputs, parallel to inputs.")
    fn_name: Optional[str] = Field(
        default=None,
        description=(
            "Function name for call-based grading; absent/None means stdin/stdout grading. "
            "Absent from all committed example rows."
        ),
    )


class InvalidAssertionTests(ValueError):
    """An assertion test the server cannot split into code for the sandbox and an expected value it keeps."""


@dataclass(frozen=True)
class AssertionCheck:
    """One assertion test, split: ``source`` runs in the sandbox, and the rest judges its value on the server.

    ``step`` says how the sandbox runs ``source``: ``exec`` a setup statement, ``eval`` the candidate's side of an
    ``assert`` and report its value, or ``none``, nothing. ``judge`` says how the server decides the test: ``ran``
    (the statement ran), ``constant`` (``expected`` is the verdict), ``compare`` (``op`` between the value and
    ``expected``, with ``expected`` on the left when ``expected_first``), ``truthy``, ``falsy``, ``isclose``
    (``math.isclose`` with ``rel_tol`` and ``abs_tol``), or ``within`` (``abs(value - expected)`` ``op``
    ``abs_tol``). ``negated`` inverts the verdict, for ``assert not <condition>``.
    """

    step: Literal["exec", "eval", "none"]
    source: str
    judge: Literal["ran", "constant", "compare", "truthy", "falsy", "isclose", "within"]
    op: str | None = None
    expected: Any = None
    expected_first: bool = False
    rel_tol: float = 1e-09
    abs_tol: float = 0.0
    negated: bool = False


# The public names `from math import *` binds, and those of them that are functions.
_MATH_NAMES = frozenset(name for name in dir(math) if not name.startswith("_"))
_MATH_FUNCTIONS = frozenset(name for name in _MATH_NAMES if callable(getattr(math, name)))
_TOO_DEEP = "it is nested too deeply for the server to split"
# Builtins an expected value may be built with, from constant arguments.
_CONSTRUCTORS = {"set": set, "frozenset": frozenset, "tuple": tuple, "list": list, "sorted": sorted, "float": float}
_SERVER_BUILTINS = frozenset(_CONSTRUCTORS) | {"abs"}
_COMPARISONS = {
    ast.Eq: "==",
    ast.NotEq: "!=",
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
    ast.In: "in",
    ast.NotIn: "not in",
    ast.Is: "is",
    ast.IsNot: "is not",
}
COMPARISON_OPERATORS = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "in": lambda left, right: left in right,
    "not in": lambda left, right: left not in right,
    "is": operator.is_,
    "is not": operator.is_not,
}


class _NotConstant(Exception):
    pass


def _is_number(value: object) -> bool:
    return type(value) in (int, float, complex)


def _check_builtin(name: str, shadowed: frozenset[str]) -> None:
    if name in shadowed:
        raise InvalidAssertionTests(f"the tests may have replaced the builtin `{name}` needed for this comparison")


def _constant(node: ast.AST, shadowed: frozenset[str]) -> Any:
    """The value of *node* if the server can build it without running task or candidate code: a literal, a number
    with ``+`` or ``-``, ``not``, a comparison of constants, or one of ``_CONSTRUCTORS`` applied to constants."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        items = [_constant(item, shadowed) for item in node.elts]
        return {ast.List: list, ast.Tuple: tuple, ast.Set: set}[type(node)](items)
    if isinstance(node, ast.Dict) and None not in node.keys:
        return {_constant(key, shadowed): _constant(value, shadowed) for key, value in zip(node.keys, node.values)}
    if isinstance(node, ast.UnaryOp):
        operand = _constant(node.operand, shadowed)
        if isinstance(node.op, ast.Not):
            return not operand
        if isinstance(node.op, (ast.USub, ast.UAdd)) and _is_number(operand):
            return -operand if isinstance(node.op, ast.USub) else +operand
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        left, right = _constant(node.left, shadowed), _constant(node.right, shadowed)
        if _is_number(left) and _is_number(right):
            return left + right if isinstance(node.op, ast.Add) else left - right
    if isinstance(node, ast.Compare) and all(type(op) in _COMPARISONS for op in node.ops):
        values = [_constant(item, shadowed) for item in (node.left, *node.comparators)]
        return all(
            COMPARISON_OPERATORS[_COMPARISONS[type(op)]](left, right)
            for op, left, right in zip(node.ops, values, values[1:])
        )
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _CONSTRUCTORS:
        if not node.keywords:
            # Resolve arguments first. A call such as sorted(f()) runs in the sandbox with its own bindings.
            args = [_constant(arg, shadowed) for arg in node.args]
            _check_builtin(node.func.id, shadowed)
            return _CONSTRUCTORS[node.func.id](*args)
    raise _NotConstant


def _is_constant(node: ast.AST) -> bool:
    try:
        # Only checks the shape of an argument. The sandbox resolves its names when it runs the call.
        _constant(node, frozenset())
    except _NotConstant:
        return False
    return True


def _constant_or_none(node: ast.AST, shadowed: frozenset[str]) -> Any:
    try:
        return _constant(node, shadowed)
    except _NotConstant:
        return None


def _is_candidate(node: ast.AST) -> bool:
    """Whether *node* reads the candidate's module through names, attributes, subscripts and calls, with arguments
    that are constants or such reads: code that carries a test's inputs, never an expected value."""
    if isinstance(node, ast.Name):
        return True
    if isinstance(node, ast.Attribute):
        return _is_candidate(node.value)
    if isinstance(node, ast.Subscript):
        return _is_candidate(node.value) and _is_argument(node.slice)
    if isinstance(node, ast.Call):
        return (
            _is_candidate(node.func)
            and all(_is_argument(arg.value if isinstance(arg, ast.Starred) else arg) for arg in node.args)
            and all(_is_argument(keyword.value) for keyword in node.keywords)
        )
    return False


def _is_argument(node: ast.AST) -> bool:
    if isinstance(node, ast.Slice):
        return all(part is None or _is_argument(part) for part in (node.lower, node.upper, node.step))
    return _is_candidate(node) or _is_constant(node)


def _evaluate(node: ast.expr, judge: str, **fields: Any) -> AssertionCheck:
    return AssertionCheck(step="eval", source=ast.unparse(node), judge=judge, **fields)


def _one_constant(first: ast.expr, second: ast.expr, shadowed: frozenset[str]) -> tuple[ast.expr, Any, bool] | None:
    """``(candidate side, expected value, whether the expected value came first)`` when one side is constant."""
    for candidate, expected, expected_first in ((first, second, False), (second, first, True)):
        if _is_candidate(candidate):
            try:
                return candidate, _constant(expected, shadowed), expected_first
            except _NotConstant:
                continue
    return None


def _split_condition(test: ast.expr, names: "MathNames") -> AssertionCheck:
    shadowed = names.shadowed_builtins
    try:
        return AssertionCheck(step="none", source="", judge="constant", expected=bool(_constant(test, shadowed)))
    except _NotConstant:
        pass
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        # The condition is split as it would be on its own, so its expected value stays here too.
        inner = _split_condition(test.operand, names)
        if inner.judge == "truthy" and not inner.negated:
            return dataclasses.replace(inner, judge="falsy")
        return dataclasses.replace(inner, negated=not inner.negated)
    if isinstance(test, ast.Compare) and len(test.ops) == 1:
        left, op, right = test.left, _COMPARISONS[type(test.ops[0])], test.comparators[0]
        if (
            op in ("<", "<=")
            and isinstance(left, ast.Call)
            and isinstance(left.func, ast.Name)
            and left.func.id == "abs"
            and len(left.args) == 1
            and not left.keywords
            and isinstance(left.args[0], ast.BinOp)
            and isinstance(left.args[0].op, ast.Sub)
            and _is_number(_constant_or_none(right, shadowed))
        ):
            _check_builtin("abs", shadowed)
            sides = _one_constant(left.args[0].left, left.args[0].right, shadowed)
            if sides is not None:
                return _evaluate(sides[0], "within", op=op, expected=sides[1], abs_tol=_constant(right, shadowed))
        if op in ("is", "is not"):
            for candidate, constant, expected_first in ((left, right, False), (right, left, True)):
                # By identity: 1 and 0 equal True and False, but are not them.
                singleton = isinstance(constant, ast.Constant) and any(
                    constant.value is v for v in (True, False, None)
                )
                if _is_candidate(candidate) and singleton:
                    return _evaluate(
                        candidate, "compare", op=op, expected=constant.value, expected_first=expected_first
                    )
            raise InvalidAssertionTests(
                "`is` and `is not` must compare the candidate's value with True, False or None"
            )
        sides = _one_constant(left, right, shadowed)
        if sides is not None:
            return _evaluate(sides[0], "compare", op=op, expected=sides[1], expected_first=sides[2])
        raise InvalidAssertionTests(
            "a comparison needs the candidate's expression on one side and a constant expected value on the other"
        )
    if isinstance(test, ast.Call) and _is_isclose(test.func, names.isclose):
        tolerances = {keyword.arg: _constant_or_none(keyword.value, shadowed) for keyword in test.keywords}
        sides = _one_constant(*test.args, shadowed=shadowed) if len(test.args) == 2 else None
        if (
            sides is None
            or not set(tolerances) <= {"rel_tol", "abs_tol"}
            or not all(map(_is_number, tolerances.values()))
        ):
            raise InvalidAssertionTests(
                "`isclose` needs the candidate's expression, a constant expected value, "
                "and constant rel_tol or abs_tol"
            )
        # The sandbox looks up the function the test names, so a name the candidate's module lacks fails as it would
        # have, but only the server calls it.
        lookup = ast.Subscript(ast.Tuple([test.func, sides[0]], ast.Load()), ast.Constant(1), ast.Load())
        return _evaluate(lookup, "isclose", expected=sides[1], **tolerances)
    if _is_candidate(test):
        return _evaluate(test, "truthy")
    raise InvalidAssertionTests(f"`assert {ast.unparse(test)}` is not a supported form")


def _is_isclose(func: ast.expr, isclose_names: frozenset[str]) -> bool:
    return _dotted(func) in isclose_names


def _dotted(node: ast.AST) -> str | None:
    """``a.b.c`` for a name with attributes, else None. A loop, so a long chain cannot exhaust the stack."""
    attributes = []
    while isinstance(node, ast.Attribute):
        attributes.append(node.attr)
        node = node.value
    return ".".join([node.id, *reversed(attributes)]) if isinstance(node, ast.Name) else None


def _from_math(statement: ast.stmt) -> bool:
    return isinstance(statement, ast.ImportFrom) and statement.module == "math" and statement.level == 0


@dataclass(frozen=True)
class MathNames:
    """How the tests name the ``math`` module and what they take from it where a test runs; ``AssertionTests``
    follows them from test to test.

    ``isclose`` are the names that are ``math.isclose``, such as ``near`` after ``from math import isclose as near``
    and ``m.isclose`` after ``import math as m``, which makes ``m`` a name of the module. ``functions`` are the other
    names of functions from math, such as ``sin`` after ``from math import sin``. ``unresolved`` are names that were
    ``math.isclose`` or the module until a star import from another module, which may have rebound any of them: the
    server cannot tell which, so a test that uses one fails validation. ``shadowed_builtins`` tracks names the
    server can no longer assume refer to the Python builtins used for constants and tolerance checks.
    """

    isclose: frozenset[str] = frozenset({"isclose", "math.isclose"})
    functions: frozenset[str] = frozenset()
    unresolved: frozenset[str] = frozenset()
    shadowed_builtins: frozenset[str] = frozenset()

    def _is_function(self, name: str) -> bool:
        module, _, attribute = name.rpartition(".")
        return name in self.functions or (
            attribute in _MATH_FUNCTIONS and f"{module}.isclose" in self.isclose | self.unresolved
        )

    def check_uses(self, statement: ast.stmt) -> None:
        """Fail unless *statement* uses ``math.isclose`` only where the server sees the call: as the whole condition
        of an assert, which the server judges, or in a rename it follows (``near = math.isclose``, ``m = math``).

        Anywhere else, such as in ``functools.partial(math.isclose, ...)``, ``getattr(math, "isclose")`` or
        ``math.isclose(...) == True``, it would be called in the sandbox, with its expected value. The module and its
        functions lead to it too, through ``math.__dict__`` or ``math.sqrt.__self__``, so the module may be used only
        through its public attributes, and its functions only called.
        """
        if _from_math(statement) and any(alias.name.startswith("_") for alias in statement.names):
            raise InvalidAssertionTests("a test may import only public names from math")
        # An assert's message is never evaluated, so only its condition is checked.
        nodes = list(ast.walk(statement.test if isinstance(statement, ast.Assert) else statement))
        direct: set[ast.AST] = set()
        if isinstance(statement, ast.Assert):
            condition = statement.test
            while isinstance(condition, ast.UnaryOp) and isinstance(condition.op, ast.Not):
                condition = condition.operand
            if isinstance(condition, ast.Call):
                direct.add(condition.func)
        elif (
            isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name)
        ):
            direct.add(statement.value)
        called = {node.func for node in nodes if isinstance(node, ast.Call)}
        by_attribute = {
            node.value
            for node in nodes
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and not node.attr.startswith("_")
        }
        for node in nodes:
            name = _dotted(node)
            if name is None or not isinstance(node.ctx, ast.Load):
                continue
            bare = isinstance(node, ast.Name) and node not in by_attribute
            if name in self.unresolved:
                raise InvalidAssertionTests(
                    f"`{name}` may no longer be math.isclose after a star import from another module; import it "
                    "again by name"
                )
            if bare and f"{name}.isclose" in self.unresolved:
                raise InvalidAssertionTests(
                    f"`{name}` may no longer be the math module after a star import from another module; import it "
                    "again"
                )
            if name in self.isclose:
                if node not in direct:
                    raise InvalidAssertionTests(
                        f"`{name}` names math.isclose, which a test may only call as the whole condition of an "
                        "assert or rename"
                    )
            elif bare and f"{name}.isclose" in self.isclose and node not in direct:
                raise InvalidAssertionTests(
                    f"`{name}` names the math module, which a test may only use through a public attribute, such as "
                    f"`{name}.pi`, or rename"
                )
            elif self._is_function(name) and node not in called and node not in direct:
                raise InvalidAssertionTests(f"`{name}` is a function from math, which a test may only call or rename")

    def after(self, statement: ast.stmt) -> "MathNames":
        """The names once *statement*, a setup step, has run.

        An import or an assignment binds each of its names to ``math`` (so ``m.isclose`` is a name), to
        ``math.isclose``, to another function from math, or to something else, which makes a call through that name
        an ordinary call.
        """
        from_math = _from_math(statement)
        from_builtins = (
            isinstance(statement, ast.ImportFrom) and statement.module == "builtins" and not statement.level
        )
        if isinstance(statement, ast.ImportFrom) and statement.names[0].name == "*" and not from_math:
            # Its names may or may not be functions from math, so those stay restricted to calls.
            return dataclasses.replace(
                self,
                isclose=frozenset(),
                unresolved=self.isclose | self.unresolved | {"isclose"},
                shadowed_builtins=frozenset() if from_builtins else _SERVER_BUILTINS,
            )
        bound: dict[str, str | None] = {}
        if isinstance(statement, ast.Import):
            for alias in statement.names:
                module = alias.name if alias.asname else alias.name.partition(".")[0]
                bound[alias.asname or module] = "math" if module == "math" else None
        elif isinstance(statement, ast.ImportFrom):
            for alias in statement.names:
                # math's star import binds each public name; another module's returned above.
                for name in _MATH_NAMES if alias.name == "*" else [alias.name]:
                    meaning = None
                    if from_builtins and alias.asname in (None, name):
                        meaning = "builtin"
                    elif from_math and name == "isclose":
                        meaning = "math.isclose"
                    elif from_math and name in _MATH_FUNCTIONS:
                        meaning = "function"
                    bound[name if alias.name == "*" else alias.asname or name] = meaning
        elif isinstance(statement, ast.Assign):
            # ``near = math.isclose``, ``m = math`` or ``s = math.sqrt`` gives it another name; any other value takes
            # the name away.
            source = _dotted(statement.value) or ""
            meaning = None
            if source in self.isclose:
                meaning = "math.isclose"
            elif f"{source}.isclose" in self.isclose:
                meaning = "math"
            elif source and self._is_function(source):
                meaning = "function"
            for target in _assigned_names(statement.targets[0]):
                bound[target.id] = meaning if target is statement.targets[0] else None

        def kept(names: frozenset[str]) -> set[str]:
            return {name for name in names if name.partition(".")[0] not in bound}

        isclose = kept(self.isclose)
        isclose.update(f"{name}.isclose" for name, meaning in bound.items() if meaning == "math")
        isclose.update(name for name, meaning in bound.items() if meaning == "math.isclose")
        functions = kept(self.functions)
        functions.update(name for name, meaning in bound.items() if meaning == "function")
        shadowed = kept(self.shadowed_builtins)
        shadowed.update(name for name in _SERVER_BUILTINS & bound.keys() if bound[name] != "builtin")
        return MathNames(
            isclose=frozenset(isclose),
            functions=frozenset(functions),
            unresolved=frozenset(kept(self.unresolved)),
            shadowed_builtins=frozenset(shadowed),
        )


def _assigned_names(target: ast.expr) -> list[ast.expr]:
    if isinstance(target, (ast.Tuple, ast.List)):
        return [name for item in target.elts for name in _assigned_names(item)]
    return [target]


def _parse_statement(source: str) -> ast.stmt:
    try:
        module = ast.parse(source, mode="exec")
    except (SyntaxError, ValueError) as error:
        raise InvalidAssertionTests(f"does not parse: {error}") from error
    except (RecursionError, MemoryError) as error:
        # How Python's parser gives up on deeply nested code ("Parser stack overflowed").
        raise InvalidAssertionTests(_TOO_DEEP) from error
    if len(module.body) != 1:
        raise InvalidAssertionTests("each test must be exactly one statement")
    return module.body[0]


def split_assertion_test(source: str, *, math_names: MathNames = MathNames()) -> AssertionCheck:
    """Split one assertion test into code for the sandbox and what the server judges its value with.

    Raises ``InvalidAssertionTests`` unless the test is one statement of a supported form: an ``assert`` whose
    expected value is a constant written in it, a setup assignment, a call, or an import (see the README).
    *math_names* say how the tests name the math module and what they take from it where the test runs
    (``MathNames``).
    """
    statement = _parse_statement(source)
    try:
        math_names.check_uses(statement)
        if isinstance(statement, ast.Assert):
            # The message is evaluated only when an assert fails; the server never runs task code.
            return _split_condition(statement.test, math_names)
        is_setup = (
            isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and all(isinstance(name, ast.Name) for name in _assigned_names(statement.targets[0]))
            and _is_argument(statement.value)
        )
        is_call = isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call)
        if (
            is_setup
            or (is_call and _is_candidate(statement.value))
            or isinstance(statement, (ast.Import, ast.ImportFrom))
        ):
            return AssertionCheck(step="exec", source=ast.unparse(statement), judge="ran")
    except InvalidAssertionTests:
        raise
    except (RecursionError, MemoryError) as error:
        raise InvalidAssertionTests(_TOO_DEEP) from error
    except (TypeError, ValueError, ArithmeticError) as error:
        # A constant that cannot be built, such as set([[1]]) or float("x").
        raise InvalidAssertionTests(f"its expected value cannot be built: {error!r}") from error
    raise InvalidAssertionTests("only asserts, setup assignments, calls and imports are supported")


class AssertionTests(BaseModel):
    """Assertions run after the candidate's code; app.py grades with this model too.

    Validation splits each test (``split_assertion_test``), so a test of an unsupported form fails validation: when
    the dataset loads, and at verify time before running candidate code.
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["assertions"] = Field(description="Test format.")
    tests: list[str] = Field(
        min_length=1,
        description=(
            "Python statements run in order in the candidate's module: asserts with constant expected values, and "
            "setup assignments, calls and imports. The code_gen README lists the supported forms."
        ),
    )
    _checks: tuple[AssertionCheck, ...] = PrivateAttr(default=())

    @model_validator(mode="after")
    def _split(self) -> "AssertionTests":
        checks = []
        math_names = MathNames()
        for index, test in enumerate(self.tests):
            try:
                check = split_assertion_test(test, math_names=math_names)
                if check.step == "exec":
                    # Unparsing can normalize a Unicode identifier to a keyword. Validate what the sandbox will run.
                    math_names = math_names.after(_parse_statement(check.source))
            except InvalidAssertionTests as error:
                raise InvalidAssertionTests(f"Invalid assertion test at index {index}: {error}") from error
            checks.append(check)
        self._checks = tuple(checks)
        return self

    @property
    def checks(self) -> tuple[AssertionCheck, ...]:
        """Each test, split: what the sandbox runs and how the server judges its value."""
        return self._checks


class ResourceLimits(BaseModel):
    """A task's own limits; app.py grades with this model too."""

    model_config = ConfigDict(extra="forbid")

    time_limit_s: float | None = Field(
        default=None, gt=0, allow_inf_nan=False, description="Per test case; omitted uses the server's timeout."
    )
    memory_limit_mb: int | None = Field(
        default=None, gt=0, description="Address space above the grading baseline; omitted keeps the 4 GB guard."
    )


class TaskData(BaseModel):
    model_config = ConfigDict(extra="allow")

    unit_tests: UnitTests | AssertionTests | None = Field(
        default=None,
        description=(
            "Test cases the extracted code must pass. Optional on the wire (verifier_metadata is "
            "Optional[Dict]), but verify() hard-indexes it once the response is non-empty — a row "
            "without it crashes verify instead of scoring 0."
        ),
        json_schema_extra={"consumed_by": ["verify"], "legacy_location": "verifier_metadata"},
    )
    resource_limits: ResourceLimits | None = Field(
        default=None,
        description="The task's own time and memory limits, applied independently instead of the server's.",
        json_schema_extra={"consumed_by": ["verify"], "legacy_location": "verifier_metadata"},
    )
    difficulty: Optional[str] = Field(
        default=None,
        description=(
            "Difficulty label read defensively ((verifier_metadata or {}).get('difficulty')) and "
            "echoed into the verify response for per-difficulty subset metrics. Absent from the "
            "committed example rows (the difficulty-bearing datasets are gitignored)."
        ),
        json_schema_extra={"consumed_by": ["verify", "metrics"], "legacy_location": "verifier_metadata"},
    )
    hash_id: Optional[str] = Field(
        default=None,
        description="Stable row hash. Never read by server code; dropped in transit (extra='ignore' wire).",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    task_id: Optional[str] = Field(
        default=None,
        description="Stable upstream task identifier, when the benchmark provides one.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    dataset: Optional[str] = Field(
        default=None,
        description="Source dataset label (e.g. 'taco'). Never read; dropped in transit.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
    source: Optional[str] = Field(
        default=None,
        description="Upstream problem source (e.g. 'codeforces'). Never read; dropped in transit.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
