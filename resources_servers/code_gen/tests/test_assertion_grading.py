# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Assertion tests are split on the server, run in the sandbox, and judged on the server as Python would."""

import math
import re
import sys
from collections import Counter, OrderedDict, namedtuple
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from plain_values import decode_value, encode_value
from pydantic import ValidationError
from sandbox_execution import check_assertions_in_sandbox
from task_data import AssertionCheck, AssertionTests, InvalidAssertionTests, TaskData, split_assertion_test

from nemo_gym.sandbox import AsyncSandbox, SandboxSpec
from nemo_gym.verification import SandboxVerificationConfig


_SOLUTION = (
    "class Solution:\n"
    "    def __init__(self):\n"
    "        self.calls = 0\n"
    "    def add(self, a, b=0):\n"
    "        self.calls += 1\n"
    "        return a + b\n"
)
_PRIME = "def is_prime(n):\n    return n > 1 and all(n % d for d in range(2, n))"
_FAILED = "Assertion Failed"
_RUNTIME = "Runtime Error"
_MASKED = "import math\nimport numpy as np\ndef f():\n    return np.ma.masked"
# A string array holding a code point past U+10FFFF, which Python cannot show.
_NO_REPR = "import numpy as np\ndef f():\n    return np.array([0x110000], dtype=np.uint32).view('U1')"


# Each expected result is what the harness that ran the tests as written in the candidate's process returned.
@pytest.mark.parametrize(
    "generation, tests, expected, message",
    [
        (_SOLUTION, ["s = Solution()", "assert s.add(1, b=2) == 3", "assert s.calls == 1"], [True] * 3, None),
        (_SOLUTION, ["s = Solution()", "s.add(1)", "assert s.calls == 1"], [True] * 3, None),
        ("def f(x):\n    return x + 1", ["assert f(1) == 2", "assert f(2) == 5"], [True, -2], _FAILED),
        ("x = 1", ["assert 0.1 + 0.2 == 0.3"], [-2], _FAILED),
        ("import sys\nsys.exit(0)", ["assert True"], [-4], _RUNTIME),
        ("import os\nos._exit(0)", ["assert True"], [-4], "Exited before its assertions completed"),
        ("while True:\n    pass", ["assert True"], [-3], "Time Limit Exceeded"),
        ("def f(:", ["assert True"], [-1], "Compilation Error"),
        ("x = 1 / 0", ["assert True"], [-4], _RUNTIME),
        ("answer = 42", ["table = [1, 2, 3]", "assert len(table) == 3", "assert answer == 42"], [True] * 3, None),
        (
            "def similar(a, b):\n    return tuple(set(a) & set(b))",
            ["assert set(similar((3, 4, 5, 6), (5, 7, 4, 10))) == set((4, 5))"],
            [True],
            None,
        ),
        (
            "import math\ndef vol(r):\n    return 4 / 3 * math.pi * r ** 3",
            ["assert math.isclose(vol(10), 4188.790204786391, rel_tol=0.001)"],
            [True],
            None,
        ),
        (
            "import math\ndef vol(r):\n    return 4 * math.pi * r ** 3",
            ["assert math.isclose(vol(10), 4188.790204786391, rel_tol=0.001)"],
            [-2],
            _FAILED,
        ),
        ("def f():\n    return 2.0", ["import math", "assert math.isclose(f(), 2.0)"], [True, True], None),
        (_PRIME, ["assert is_prime(7)", "assert not is_prime(4)", "assert is_prime(4) == False"], [True] * 3, None),
        ("def f(x):\n    return (x, x + 1)", ["assert f(1) == (1, 2)"], [True], None),
        ("def f(x):\n    return [x, x + 1]", ["assert f(1) == (1, 2)"], [-2], _FAILED),
        (
            "def rev(s):\n    return s[::-1]",
            ["assert rev('héllo') == 'olléh'", "assert rev('') == ''"],
            [True] * 2,
            None,
        ),
        (
            "def count(s):\n    from collections import Counter\n    return Counter(s)",
            ["assert count('aab') == {'a': 2, 'b': 1}"],
            [True],
            None,
        ),
        (
            "from collections import namedtuple\nP = namedtuple('P', 'x y')\ndef f():\n    return P(1, 2)",
            ["assert f() == (1, 2)"],
            [True],
            None,
        ),
        (
            "from enum import IntEnum\nclass C(IntEnum):\n    A = 3\ndef f():\n    return C.A",
            ["assert f() == 3"],
            [True],
            None,
        ),
        ("import numpy as np\ndef f():\n    return np.int64(3)", ["assert f() == 3"], [True], None),
        ("import numpy as np\ndef f():\n    return np.float64(0.5)", ["assert f() == 0.5"], [True], None),
        (
            "import numpy as np\ndef f():\n    return np.array([1, 2]).tolist()",
            ["assert f() == [1, 2]"],
            [True],
            None,
        ),
        ("def f():\n    pass", ["assert f() is None", "assert f() == None"], [True] * 2, None),
        ("def f():\n    return 1", ["assert f() is True"], [-2], _FAILED),
        ("def f():\n    return True", ["assert f() == 1"], [True], None),
        ("def f():\n    return 2", ["assert f() == 2.0"], [True], None),
        ("def f():\n    return float('nan')", ["assert f() == float('nan')"], [-2], _FAILED),
        ("def f():\n    return float('inf')", ["assert f() == float('inf')"], [True], None),
        ("def f():\n    return 7 ** 4000", [f"assert f() == {7**4000}"], [True], None),
        ("def f(b):\n    return b[::-1]", ["assert f(b'ab') == b'ba'"], [True], None),
        ("def f(b):\n    return bytearray(b)", ["assert f(b'ab') == b'ab'"], [True], None),
        ("def f():\n    return 1 + 2j", ["assert f() == 1+2j"], [True], None),
        (
            "def f():\n    return {'a': [(1, {2, 3})], 'b': None}",
            ["assert f() == {'a': [(1, {3, 2})], 'b': None}"],
            [True],
            None,
        ),
        ("def f():\n    return {(1, 2), (3, 4)}", ["assert f() == {(3, 4), (1, 2)}"], [True], None),
        ("def f():\n    return frozenset([1])", ["assert f() == {1}"], [True], None),
        (
            "from collections import defaultdict\n"
            "def f():\n    d = defaultdict(list)\n    d[1].append(2)\n    return d",
            ["assert f() == {1: [2]}"],
            [True],
            None,
        ),
        (
            "from enum import Enum\nclass C(str, Enum):\n    A = 'a'\ndef f():\n    return C.A",
            ["assert f() == 'a'"],
            [True],
            None,
        ),
        ("from decimal import Decimal\ndef f():\n    return Decimal('1.5')", ["assert f() == 1.5"], [True], None),
        ("from fractions import Fraction\ndef f():\n    return Fraction(1, 2)", ["assert f() == 0.5"], [True], None),
        ("def f():\n    return [3, 1, 2]", ["assert sorted(f()) == [1, 2, 3]"], [True], None),
        ("def f(n):\n    yield from range(n)", ["assert list(f(3)) == [0, 1, 2]"], [True], None),
        # A generator or map object is not the list it yields.
        ("def f(n):\n    yield from range(n)", ["assert f(3) == [0, 1, 2]"], [-2], _FAILED),
        ("def f():\n    return map(int, '12')", ["assert f() == [1, 2]"], [-2], _FAILED),
        ("def f():\n    return 2", ["assert f() in (1, 2)", "assert f() not in [3]"], [True] * 2, None),
        ("def f():\n    return 5", ["assert f() > 3", "assert f() <= 5"], [True] * 2, None),
        # The comparison raises, as it did in the candidate's process.
        ("def f():\n    return 'a'", ["assert f() > 3"], [-4], _RUNTIME),
        ("def f():\n    return 0.30000000000000004", ["assert abs(f() - 0.3) < 1e-9"], [True], None),
        ("def f():\n    return 0.31", ["assert abs(f() - 0.3) < 1e-9"], [-2], _FAILED),
        ("def f(x):\n    return 1 // x", ["assert f(1) == 1", "assert f(0) == 0"], [True, -4], _RUNTIME),
        ("def f():\n    while True:\n        pass", ["assert f() == 1"], [-3], "Time Limit Exceeded"),
        ("def f():\n    raise ValueError('x')", ["assert f() is None"], [-4], _RUNTIME),
        ("def f():\n    return [1, 2, 3]", ["assert f()[1:] == [2, 3]", "assert f()[0] == 1"], [True] * 2, None),
        ("class S:\n    def g(self, x):\n        return x * 2", ["assert S().g(4) == 8"], [True], None),
        (
            "def f(a, b):\n    return a + b",
            ["x = [1, 2]", "assert f(*x) == 3", "assert f(b=1, a=2) == 3"],
            [True] * 3,
            None,
        ),
        # The message is never evaluated on the server.
        ("def f():\n    return 1", ["assert f() == 2, 'expected 2'"], [-2], _FAILED),
        ("def f():\n    print('hi')\n    return 1", ["assert f() == 1"], [True], None),
        ("def f():\n    return input()", ["assert f() == ''"], [-4], _RUNTIME),
        (
            "import sys\nsys.setrecursionlimit(10000)\ndef f(n):\n    return 0 if n == 0 else 1 + f(n - 1)",
            ["assert f(3000) == 3000"],
            [True],
            None,
        ),
        # NumPy values compare as NumPy compares them, and are not the bool singletons.
        ("import numpy as np\ndef f():\n    return np.bool_(True)", ["assert f() is True"], [-2], _FAILED),
        ("import numpy as np\ndef f():\n    return np.bool_(False)", ["assert f() is False"], [-2], _FAILED),
        ("import numpy as np\ndef f():\n    return np.bool_(True)", ["assert f() == True"], [True], None),
        ("import numpy as np\ndef f():\n    return np.float32(0.1)", ["assert f() == 0.1"], [True], None),
        ("def f():\n    return True", ["assert True is f()", "assert None is not f()"], [True, True], None),
        ("import math\ndef f():\n    return 0.5", ["assert not math.isclose(f(), 1.0)"], [True], None),
        ("import math\ndef f():\n    return 1.0", ["assert not math.isclose(f(), 1.0)"], [-2], _FAILED),
        ("def f():\n    return 0.5", ["assert not f() == 1.0", "assert not abs(f() - 1) < 0.1"], [True] * 2, None),
        # The function an isclose test names must exist where the test runs.
        ("def f():\n    return 0.5", ["assert math.isclose(f(), 0.5)"], [-4], _RUNTIME),
        ("def f():\n    return 0.5", ["assert isclose(f(), 0.5)"], [-4], _RUNTIME),
        ("def f():\n    return 0.5", ["from math import isclose", "assert isclose(f(), 0.5)"], [True] * 2, None),
        # An array compares as NumPy compares it: its truth value exists only for one element.
        ("import numpy as np\ndef f():\n    return np.array([1])", ["assert f() == [1]"], [True], None),
        ("import numpy as np\ndef f():\n    return np.array([2])", ["assert f() == [1]"], [-2], _FAILED),
        ("import numpy as np\ndef f():\n    return np.array([1, 2])", ["assert f() == [1, 2]"], [-4], _RUNTIME),
        (
            "import numpy as np\ndef f(x):\n    return np.array([x])",
            ["assert f(1)", "assert not f(0)", "assert f(1) is not None", "assert f(1) in [[1]]", "assert f(1) < 2"],
            [True] * 5,
            None,
        ),
        (
            "import math\nimport numpy as np\ndef f():\n    return np.array([0.5])",
            ["assert math.isclose(f(), 0.5)", "assert abs(f() - 0.5) < 1e-9"],
            [True] * 2,
            None,
        ),
        ("import numpy as np\ndef f():\n    return np.array(['a'])", ["assert f() == ['a']"], [True], None),
        ("import numpy as np\ndef f():\n    return np.array([1, 2])", ["assert len(f()) == 2"], [True], None),
        # A masked value is missing, so it equals nothing, whatever number is stored under it.
        *(
            (_MASKED, [test], [-2], _FAILED)
            for test in [
                "assert f() == 0",
                "assert f()",
                "assert f() < 1",
                "assert f() in [0]",
                "assert math.isclose(f(), 0.0)",
                "assert abs(f() - 0.0) < 1e-9",
            ]
        ),
        (_MASKED, ["assert not f()", "assert f() is not None"], [True] * 2, None),
        (
            "import numpy as np\ndef f():\n    return np.ma.array([7], mask=[True])",
            ["assert f() == [7]"],
            [-2],
            _FAILED,
        ),
        (
            "import numpy as np\ndef f():\n    return np.ma.array([7], mask=[False])",
            ["assert f() == [7]"],
            [True],
            None,
        ),
        # A character array ignores trailing whitespace.
        ("import numpy as np\ndef f():\n    return np.char.array(['a '])", ["assert f() == ['a']"], [True], None),
        # A value that cannot be displayed still fails its test.
        (_NO_REPR, ["assert f() == ['a']"], [-2], _FAILED),
        (_NO_REPR, ["assert f() in [['a']]"], [-2], _FAILED),
        (_NO_REPR, ["assert f()"], [True], None),
        # isclose is judged on the server under the names the tests import it as.
        ("def f():\n    return 2", ["import math as m", "assert not m.isclose(f(), 4.5)"], [True] * 2, None),
        ("def f():\n    return 4.5", ["import math as m", "assert not m.isclose(f(), 4.5)"], [True, -2], _FAILED),
        ("def f():\n    return 4.5", ["from math import isclose as near", "assert near(f(), 4.5)"], [True] * 2, None),
        ("def f():\n    return 2", ["from math import isclose as near", "assert near(f(), 4.5)"], [True, -2], _FAILED),
        ("def f():\n    return 4.5", ["import math", "m = math", "assert m.isclose(f(), 4.5)"], [True] * 3, None),
        ("def f():\n    return 4.5", ["from math import *", "assert isclose(f(), 4.5)"], [True] * 2, None),
        # Another module's isclose, with its own tolerances, is an ordinary call.
        ("def f():\n    return 4.5", ["from numpy import isclose", "assert isclose(f(), 4.50004)"], [True] * 2, None),
        ("def f():\n    return 4.5", ["import numpy as math", "assert math.isclose(f(), 4.50004)"], [True] * 2, None),
        # An assert's message is never evaluated, however deep it is.
        ("def f():\n    return 4.5", ["assert f() == 4.5, f()" + ".real" * 400], [True], None),
        # Importing isclose again after a star import from another module makes it math's again.
        (
            "def f():\n    return 4.5",
            [
                "from math import isclose as near",
                "from numpy import *",
                "from math import isclose as near",
                "assert near(f(), 4.5)",
            ],
            [True] * 4,
            None,
        ),
    ],
)
async def test_honest_candidates_grade_as_before(tmp_path: Path, generation, tests, expected, message) -> None:
    async with AsyncSandbox({"local": {}}) as sandbox:
        await sandbox.start(SandboxSpec())
        result, metadata = await check_assertions_in_sandbox(
            generation,
            AssertionTests(type="assertions", tests=tests).checks,
            time_limit_s=1,
            memory_limit_mb=None,
            sandbox=sandbox,
            config=SandboxVerificationConfig(python=sys.executable),
            work_dir=str(tmp_path / "work"),
        )
    assert result == expected, metadata
    assert (metadata or {}).get("error_message") == message


@pytest.mark.parametrize(
    "test, check",
    [
        ("assert f(1) == 'kiwi'", AssertionCheck("eval", "f(1)", "compare", op="==", expected="kiwi")),
        (
            "assert 'kiwi' == f(1)",
            AssertionCheck("eval", "f(1)", "compare", op="==", expected="kiwi", expected_first=True),
        ),
        ("assert f(1) != -2", AssertionCheck("eval", "f(1)", "compare", op="!=", expected=-2)),
        ("assert f() in (1, 2)", AssertionCheck("eval", "f()", "compare", op="in", expected=(1, 2))),
        (
            "assert sorted(f()) == sorted([3, 1])",
            AssertionCheck("eval", "sorted(f())", "compare", op="==", expected=[1, 3]),
        ),
        ("assert f() == {'a': {1, 2}}", AssertionCheck("eval", "f()", "compare", op="==", expected={"a": {1, 2}})),
        ("assert f() == float('inf')", AssertionCheck("eval", "f()", "compare", op="==", expected=math.inf)),
        ("assert f() is None", AssertionCheck("eval", "f()", "compare", op="is", expected=None)),
        ("assert f() is not False", AssertionCheck("eval", "f()", "compare", op="is not", expected=False)),
        ("assert is_prime(7)", AssertionCheck("eval", "is_prime(7)", "truthy")),
        ("assert not is_prime(4)", AssertionCheck("eval", "is_prime(4)", "falsy")),
        ("assert s.calls == 1, 'one call'", AssertionCheck("eval", "s.calls", "compare", op="==", expected=1)),
        (
            "assert math.isclose(vol(10), 4188.79, rel_tol=0.001)",
            AssertionCheck("eval", "(math.isclose, vol(10))[1]", "isclose", expected=4188.79, rel_tol=0.001),
        ),
        (
            "assert not math.isclose(f(), 1.25)",
            AssertionCheck("eval", "(math.isclose, f())[1]", "isclose", expected=1.25, negated=True),
        ),
        ("assert not f() == 1.25", AssertionCheck("eval", "f()", "compare", op="==", expected=1.25, negated=True)),
        ("assert not not f()", AssertionCheck("eval", "f()", "falsy", negated=True)),
        ("assert True is f()", AssertionCheck("eval", "f()", "compare", op="is", expected=True, expected_first=True)),
        (
            "assert abs(f() - 0.3) <= 1e-9",
            AssertionCheck("eval", "f()", "within", op="<=", expected=0.3, abs_tol=1e-9),
        ),
        ("assert 0.1 + 0.2 == 0.3", AssertionCheck("none", "", "constant", expected=False)),
        ("s = Solution()", AssertionCheck("exec", "s = Solution()", "ran")),
        ("a, b = f(1)", AssertionCheck("exec", "a, b = f(1)", "ran")),
        ("s.add(1, b=2)", AssertionCheck("exec", "s.add(1, b=2)", "ran")),
        ("from math import isclose", AssertionCheck("exec", "from math import isclose", "ran")),
    ],
)
def test_supported_forms_keep_the_expected_value_on_the_server(test: str, check: AssertionCheck) -> None:
    assert split_assertion_test(test) == check


@pytest.mark.parametrize(
    "test",
    [
        "assert f() == 1.25",
        "assert 1.25 != f()",
        "assert not f() == 1.25",
        "assert math.isclose(f(), 1.25)",
        "assert not math.isclose(f(), 1.25)",
        "assert not math.isclose(1.25, f())",
        "assert not isclose(1.25, f(), abs_tol=0.5)",
        "assert abs(f() - 1.25) < 0.5",
        "assert not abs(1.25 - f()) <= 0.5",
        "assert f() in [1.25]",
    ],
)
def test_the_expected_value_never_reaches_the_sandbox(test: str) -> None:
    check = split_assertion_test(test)
    assert "1.25" not in check.source
    assert 1.25 in (check.expected if isinstance(check.expected, list) else [check.expected])


@pytest.mark.parametrize(
    "tests, check",
    [
        (
            ["import math as m", "assert not m.isclose(f(), 1.25)"],
            AssertionCheck("eval", "(m.isclose, f())[1]", "isclose", expected=1.25, negated=True),
        ),
        (
            ["from math import isclose as near", "assert near(f(), 1.25)"],
            AssertionCheck("eval", "(near, f())[1]", "isclose", expected=1.25),
        ),
        (
            ["import math", "m = math", "assert m.isclose(1.25, f())"],
            AssertionCheck("eval", "(m.isclose, f())[1]", "isclose", expected=1.25),
        ),
        (
            ["from math import isclose", "near = isclose", "assert near(f(), 1.25, abs_tol=0.5)"],
            AssertionCheck("eval", "(near, f())[1]", "isclose", expected=1.25, abs_tol=0.5),
        ),
        (
            ["from math import *", "assert isclose(f(), 1.25)"],
            AssertionCheck("eval", "(isclose, f())[1]", "isclose", expected=1.25),
        ),
        # Once the tests bind the name to something else, it is an ordinary call (see the README).
        (["from numpy import isclose", "assert isclose(f(), 1)"], AssertionCheck("eval", "isclose(f(), 1)", "truthy")),
        (
            ["import numpy as math", "assert math.isclose(f(), 1)"],
            AssertionCheck("eval", "math.isclose(f(), 1)", "truthy"),
        ),
        # math's star import binds every public name in math, so `e` is math.e afterwards.
        (
            ["from math import isclose as e", "from math import *", "assert e(f(), 1)"],
            AssertionCheck("eval", "e(f(), 1)", "truthy"),
        ),
        # An import after a star import from another module names math.isclose again.
        (
            [
                "from math import isclose as near",
                "from numpy import *",
                "from math import isclose as near",
                "assert not near(f(), 1.25)",
            ],
            AssertionCheck("eval", "(near, f())[1]", "isclose", expected=1.25, negated=True),
        ),
        (
            ["from numpy import *", "import math", "assert math.isclose(f(), 1.25)"],
            AssertionCheck("eval", "(math.isclose, f())[1]", "isclose", expected=1.25),
        ),
        # A function from math may be called or renamed, and a constant from math used anywhere.
        (
            ["from math import sin", "assert sin(f()) == 0"],
            AssertionCheck("eval", "sin(f())", "compare", op="==", expected=0),
        ),
        (
            ["import math", "s = math.sqrt", "assert s(f()) == 2"],
            AssertionCheck("eval", "s(f())", "compare", op="==", expected=2),
        ),
        (
            ["from math import pi", "assert f(pi) == 1"],
            AssertionCheck("eval", "f(pi)", "compare", op="==", expected=1),
        ),
        (
            ["from math import sin", "sin = Solution()", "assert sin.__dict__ == {}"],
            AssertionCheck("eval", "sin.__dict__", "compare", op="==", expected={}),
        ),
        # The math module's other attributes stay usable after a star import.
        (
            ["import math", "from numpy import *", "assert math.floor(f()) == 1"],
            AssertionCheck("eval", "math.floor(f())", "compare", op="==", expected=1),
        ),
        (
            ["import math as m", "m = Solution()", "assert m.isclose(f(), 1)"],
            AssertionCheck("eval", "m.isclose(f(), 1)", "truthy"),
        ),
    ],
)
def test_isclose_is_judged_on_the_server_under_the_names_the_tests_import(tests: list[str], check) -> None:
    assert AssertionTests(type="assertions", tests=tests).checks[-1] == check


_ANY_OTHER_USE = "names math.isclose, which a test may only call as the whole condition of an assert or rename"
_MODULE_USE = "names the math module, which a test may only use through a public attribute"
_AFTER_STAR = "after a star import from another module"
_FUNCTION_USE = "is a function from math, which a test may only call or rename"


@pytest.mark.parametrize(
    "tests, reason",
    [
        # Inside another expression, or handed to other code, its expected value would go to the sandbox.
        (["import math as m", "assert m.isclose(f(), 1.25) == True"], f"`m.isclose` {_ANY_OTHER_USE}"),
        (["from math import isclose", "assert f(isclose) == 1"], f"`isclose` {_ANY_OTHER_USE}"),
        (
            ["import math", "from functools import partial", "near = partial(math.isclose, abs_tol=0.01)"],
            f"`math.isclose` {_ANY_OTHER_USE}",
        ),
        (["import math", "near = getattr(math, 'isclose')"], f"`math` {_MODULE_USE}"),
        (["import math as m", "assert getattr(m, 'isclose')(f(), 4.5)"], f"`m` {_MODULE_USE}"),
        (["import math", "near = vars(math)['isclose']"], f"`math` {_MODULE_USE}"),
        (["import math", "near = math.__dict__['isclose']"], f"`math` {_MODULE_USE}"),
        # A function from math leads back to the module through its private attributes.
        (["from math import __dict__ as funcs"], "a test may import only public names from math"),
        (["import math", "near = math.sqrt.__self__.isclose"], f"`math.sqrt` {_FUNCTION_USE}"),
        (["from math import sin", "assert not sin.__self__.isclose(f(), 4.5)"], f"`sin` {_FUNCTION_USE}"),
        (["from math import sin", "near = getattr(sin, '__self__')"], f"`sin` {_FUNCTION_USE}"),
        (["import math", "x = math.sqrt", "y = x.__self__"], f"`x` {_FUNCTION_USE}"),
        (["from math import *", "y = floor.__self__"], f"`floor` {_FUNCTION_USE}"),
        (["import math", "assert f(math.sqrt) == 1"], f"`math.sqrt` {_FUNCTION_USE}"),
        # Another module's star import may rebind any of its names, and the server cannot tell which.
        (
            ["from math import isclose as equal", "from numpy import *", "assert equal(f(), 4.500000001)"],
            f"`equal` may no longer be math.isclose {_AFTER_STAR}",
        ),
        (
            ["from math import isclose as allclose", "from numpy import *", "assert allclose(f(), 4.50004)"],
            f"`allclose` may no longer be math.isclose {_AFTER_STAR}",
        ),
        (
            ["from math import isclose", "from collections import *", "assert isclose(f(), 4.5)"],
            f"`isclose` may no longer be math.isclose {_AFTER_STAR}",
        ),
        (
            ["from numpy import *", "assert isclose(f(), 4.50004)"],
            f"`isclose` may no longer be math.isclose {_AFTER_STAR}",
        ),
        (
            ["import math", "from numpy import *", "assert math.isclose(f(), 4.5)"],
            f"`math.isclose` may no longer be math.isclose {_AFTER_STAR}",
        ),
        (
            ["from math import isclose as near", "from typing import *", "other = near"],
            f"`near` may no longer be math.isclose {_AFTER_STAR}",
        ),
        (["import math", "from numpy import *", "m = math"], f"`math` may no longer be the math module {_AFTER_STAR}"),
    ],
)
def test_isclose_reached_any_other_way_is_rejected(tests: list[str], reason: str) -> None:
    with pytest.raises(
        ValidationError, match=f"Invalid assertion test at index {len(tests) - 1}: {re.escape(reason)}"
    ):
        AssertionTests(type="assertions", tests=tests)


@pytest.mark.parametrize(
    "tests",
    [
        ["import math", "abs = math.fabs", "assert not abs(3 - f()) <= 0.01"],
        ["import math", "float = math.sqrt", "assert math.isclose(f(), float(9))"],
        ["from math import sqrt as float", "assert math.isclose(f(), 0, abs_tol=float(9))"],
        ["from math import sqrt as float", "assert [float(9)] == f()"],
        ["from math import sqrt as float", "assert float(9) == 9"],
        ["from numpy import *", "assert abs(f() - 3) < 0.01"],
        ["a, list = f()", "assert g() == list((1, 2))"],
        ["from math import sqrt as sorted", "assert f() == sorted([2, 1])"],
        ["from builtins import int as float", "assert f() == float(2.5)"],
    ],
)
def test_rebound_builtins_cannot_change_the_server_comparison(tests: list[str]) -> None:
    with pytest.raises(ValidationError, match="builtin"):
        AssertionTests(type="assertions", tests=tests)


def test_unambiguous_calls_after_rebinding_a_builtin() -> None:
    tests = [
        "from math import sqrt as float",
        "assert float(f()) == 3",
        "from builtins import float",
        "assert f() == float(9)",
    ]
    checks = AssertionTests(type="assertions", tests=tests).checks
    assert checks[1] == AssertionCheck("eval", "float(f())", "compare", op="==", expected=3)
    assert checks[3] == AssertionCheck("eval", "f()", "compare", op="==", expected=9.0)


def test_a_star_import_does_not_disable_unrelated_comparisons() -> None:
    tests = [
        "from numpy import *",
        "assert sorted(f()) == [1]",
        "from builtins import abs",
        "assert abs(f() - 3) < 0.01",
    ]
    checks = AssertionTests(type="assertions", tests=tests).checks
    assert checks[1] == AssertionCheck("eval", "sorted(f())", "compare", op="==", expected=[1])
    assert checks[3] == AssertionCheck("eval", "f()", "within", op="<", expected=3, abs_tol=0.01)


def test_an_assert_message_is_not_checked() -> None:
    tests = ["assert f() == 4.5, f()" + ".real" * 400]
    assert AssertionTests(type="assertions", tests=tests).checks == (
        AssertionCheck("eval", "f()", "compare", op="==", expected=4.5),
    )


@pytest.mark.parametrize(
    "test",
    [
        "assert f()" + ".real" * 400 + " == 4.5",
        "assert " + "not " * 1000 + "math.isclose(f(), 4.5)",
        # Python's parser gives up on these before the server sees them.
        "assert f()" + ".real" * 10000 + " == 4.5",
        "assert " + "not " * 10000 + "f()",
    ],
)
def test_a_test_nested_too_deeply_fails_validation(test: str) -> None:
    with pytest.raises(InvalidAssertionTests, match="nested too deeply"):
        split_assertion_test(test)
    with pytest.raises(ValidationError, match="Invalid assertion test at index 0: .*nested too deeply"):
        TaskData.model_validate({"unit_tests": {"type": "assertions", "tests": [test]}})


@pytest.mark.parametrize(
    "test, reason",
    [
        # Both sides run in the candidate's process.
        ("assert f(1) == g(1)", "a comparison needs"),
        ("assert f() != f()", "a comparison needs"),
        ("assert f(1) == expected", "a comparison needs"),
        ("assert f(1) - 9 == 0", "a comparison needs"),
        ("assert f() % 1000 == 1", "a comparison needs"),
        ("assert [f(1)] == [5]", "a comparison needs"),
        ("assert 1 < f() < 3", "is not a supported form"),
        ("assert f(1) == 1 and f(2) == 2", "is not a supported form"),
        ("assert f() is 5", "`is` and `is not`"),
        # 1 and 0 equal True and False, but are not them.
        ("assert f() is 1", "`is` and `is not`"),
        ("assert 0 is not f()", "`is` and `is not`"),
        ("assert f() is 0.0", "`is` and `is not`"),
        ("assert f() is not 1.0", "`is` and `is not`"),
        # isclose is judged on the server only as the whole assert, so its expected value stays there.
        ("assert math.isclose(f(), 1.25) == True", "which a test may only call"),
        ("assert math.isclose(f(), 1.25) is True", "which a test may only call"),
        ("assert bool(math.isclose(f(), 1.25))", "which a test may only call"),
        ("assert not bool(isclose(f(), 1.25))", "which a test may only call"),
        ("ok = math.isclose(f(), 1.25)", "which a test may only call"),
        ("assert math.isclose(f(), g())", "`isclose` needs"),
        ("assert math.isclose(f(), 1.0, rel_tol=tol)", "`isclose` needs"),
        ("assert f(lambda x: x) == 1", "a comparison needs"),
        ("assert f() == [0] * 5", "a comparison needs"),
        ("assert f() == set([[1]])", "cannot be built"),
        ("x = 1 + y", "only asserts"),
        ("def g():\n    return 1", "only asserts"),
        ("for i in range(3):\n    assert f(i) == i", "only asserts"),
        ("assert f(1) == 1; assert f(2) == 2", "exactly one statement"),
        ("assert f(1) ==", "does not parse"),
    ],
)
def test_unsupported_forms_are_rejected(test: str, reason: str) -> None:
    with pytest.raises(InvalidAssertionTests, match=reason):
        split_assertion_test(test)


def test_a_row_with_an_unsupported_test_fails_to_load() -> None:
    row = {"unit_tests": {"type": "assertions", "tests": ["assert f(1) == 1", "assert f(2) == g(2)"]}}
    with pytest.raises(ValidationError, match="Invalid assertion test at index 1: a comparison needs"):
        TaskData.model_validate(row)


@pytest.mark.parametrize(
    "value",
    [
        None,
        True,
        -3,
        7**4000,
        0.5,
        math.inf,
        "héllo",
        b"\x00\xff",
        1 + 2j,
        Decimal("1.50"),
        Fraction(1, 3),
        [1, (2, 3)],
        {(1, 2), (3, 4)},
        frozenset({1}),
        {(1, 2): {"a": [None]}},
        {2: "x", 1: "y", "1": "z"},
        np.float32(0.1),
        np.int8(-3),
        np.uint64(2**64 - 1),
        np.bool_(True),
        np.complex64(1 + 2j),
        [np.float16(0.5), (np.int32(1),)],
    ],
)
def test_plain_values_arrive_as_themselves(value) -> None:
    decoded = decode_value(encode_value(value))
    assert decoded == value
    assert type(decoded) is type(value)


@pytest.mark.parametrize(
    "value",
    [
        np.array([1, 2]),
        np.array([[0.5], [np.nan]], dtype=np.float32),
        np.array(7, dtype=">i4"),
        np.array([], dtype=np.int64),
        np.array([True, False]),
        np.array([1 + 2j], dtype=np.complex64),
        np.array([np.uint64(2**64 - 1)]),
        np.array(["a", "bcd"], dtype="<U10"),
        np.array([b"a\xff"]),
        np.array(["2020-01-01"], dtype="datetime64[D]"),
        np.array([1], dtype="timedelta64[s]"),
        np.array([1], dtype=np.longdouble),
        np.longdouble(1) / 3,
        np.clongdouble(1 + 2j),
        np.datetime64("2020-01-01T00:00"),
        np.arange(6).reshape(2, 3)[:, ::2],
        np.array([1, "a", (2,), np.array([3])], dtype=object),
    ],
)
def test_numpy_values_arrive_with_their_dtype(value) -> None:
    decoded = decode_value(encode_value(value))
    # Where a long double is a double, NumPy names both "<f8", so its scalar comes back as a double of equal dtype.
    assert isinstance(decoded, np.ndarray) is isinstance(value, np.ndarray)
    assert decoded.dtype == value.dtype and decoded.shape == value.shape
    if value.dtype.kind == "O":
        assert [repr(item) for item in decoded.flat] == [repr(item) for item in value.flat]
    else:
        assert np.array_equal(decoded, value, equal_nan=value.dtype.kind in "fc")


@pytest.mark.parametrize(
    "value, plain",
    [
        (Counter("aab"), {"a": 2, "b": 1}),
        (OrderedDict(a=1), {"a": 1}),
        (namedtuple("P", "x y")(1, 2), (1, 2)),
        (bytearray(b"ab"), b"ab"),
        (np.str_("a"), "a"),
        (np.matrix([[1, 2]]), np.array([[1, 2]])),
    ],
)
def test_subclasses_arrive_as_their_base_type(value, plain) -> None:
    decoded = decode_value(encode_value(value))
    assert np.array_equal(decoded, plain) if isinstance(plain, np.ndarray) else decoded == plain
    assert type(decoded) is type(plain)


@pytest.mark.parametrize(
    "value",
    [
        np.ma.masked,
        np.ma.array([7, 8], mask=[True, False]),
        np.ma.array([[0.5]], mask=[[False]]),
        np.ma.array(["a", 1], dtype=object, mask=[True, False]),
        np.char.array(["a ", "b"]),
    ],
)
def test_arrays_that_compare_differently_keep_how_they_compare(value) -> None:
    decoded = decode_value(encode_value(value))
    for kind in (np.ma.MaskedArray, np.char.chararray):
        assert isinstance(decoded, kind) is isinstance(value, kind)
    assert np.array_equal(np.ma.getmaskarray(decoded), np.ma.getmaskarray(value))
    assert np.array_equal(np.ma.getdata(decoded), np.ma.getdata(value))


@pytest.mark.parametrize(
    "text",
    [
        '{"tuple": 1}',
        '{"pickle": "x"}',
        '{"a": 1, "b": 2}',
        "[1,",
        '{"fraction": [1, 0]}',
        '{"numpy": ["O", 1]}',
        '{"numpy": ["<u1", 300]}',
        '{"numpy": ["<i8", ""]}',
        '{"numpy": ["<f8", "not base64!"]}',
        '{"numpy": ["|O8", "AAAAAAAAAAA="]}',
        '{"ndarray": ["|V8", "AAAAAAAAAAA=", [1]]}',
        '{"ndarray": ["<i8", "AAAA", [1]]}',
        '{"ndarray": ["<i8", "AAAAAAAAAAA=", [2]]}',
        '{"ndarray": ["<i8", "AAAAAAAAAAA=", ["1"]]}',
        '{"ndarray": ["|O", [{"pickle": 1}], [1]]}',
        '{"masked": [1, true]}',
        '{"masked": [{"ndarray": ["<i8", "AAAAAAAAAAA=", [1]]}, {"ndarray": ["|b1", "AQ==", []]}]}',
        '{"masked": [{"ndarray": ["<i8", "AAAAAAAAAAA=", [1]]}, {"ndarray": ["|u1", "AQ==", [1]]}]}',
        '{"chararray": {"ndarray": ["<i8", "AAAAAAAAAAA=", [1]]}}',
        '{"dict": [[[1], 2]]}',
        "[" * 100_000 + "]" * 100_000,
    ],
)
def test_anything_else_is_not_a_value(text: str) -> None:
    with pytest.raises(ValueError):
        decode_value(text)
