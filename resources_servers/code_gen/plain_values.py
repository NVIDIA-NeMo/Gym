# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A candidate's value as JSON text that the server turns back into the same value.

The sandbox encodes what the candidate returned (``encode_value``), and the server decodes it (``decode_value``) and
compares it with the expected value, as the harness once did in the candidate's process. Only plain data crosses: the
JSON types, and tags for the rest (tuples, sets, dicts with any keys, bytes, complex, ``Decimal``, ``Fraction`` and
NumPy scalars with their dtype), so the comparison sees the types the candidate returned and never runs its code.
Uploaded with both harnesses; standard library only, importing NumPy only to decode a NumPy scalar.
"""

import json
import re
import sys


_SCALARS = frozenset({bool, int, float, str, type(None)})
# Containers and scalars whose values compare as their base type's: Counter and OrderedDict as dict, a namedtuple as
# tuple, IntEnum as int, a str enum as str.
_BASE_VALUES = (
    (int, int.__int__),
    (float, float.__float__),
    (complex, lambda value: complex(value.real, value.imag)),
    (str, str.__str__),
    ((bytes, bytearray), bytes),
    (list, list),
    (tuple, tuple),
    (set, set),
    (frozenset, frozenset),
    (dict, dict),
)
# NumPy's bool, integer, float and complex scalars: a byte order, a kind and an item size, such as "<f4".
_NUMPY_DTYPE = re.compile(r"[<>|=]?[biufc]\d{1,2}")


def _plain(value):
    kind = type(value)
    if kind in _SCALARS:
        return value
    if kind is list:
        # Most values are lists of scalars; checking the types in C keeps them fast.
        return value if set(map(type, value)) <= _SCALARS else [_plain(item) for item in value]
    if kind in (tuple, set, frozenset):
        return {kind.__name__: [_plain(item) for item in value]}
    if kind is dict:
        return {"dict": [[_plain(key), _plain(item)] for key, item in value.items()]}
    if kind is bytes:
        return {"bytes": value.decode("latin-1")}
    if kind is complex:
        return {"complex": [value.real, value.imag]}
    # Types from modules the candidate imported: a value of one cannot exist unless the module is loaded.
    numpy, decimal, fractions = (sys.modules.get(name) for name in ("numpy", "decimal", "fractions"))
    if numpy is not None and isinstance(value, numpy.generic) and value.dtype.kind in "biufc":
        item = value.item()
        if isinstance(item, numpy.generic):
            # A long double has no Python type to carry it.
            raise TypeError(f"{kind.__name__} is not plain data")
        return {"numpy": [value.dtype.str, _plain(item)]}
    if decimal is not None and kind is decimal.Decimal:
        return {"decimal": str(value)}
    if fractions is not None and kind is fractions.Fraction:
        return {"fraction": [value.numerator, value.denominator]}
    for base, convert in _BASE_VALUES:
        if isinstance(value, base):
            return _plain(convert(value))
    raise TypeError(f"{kind.__name__} is not plain data")


def encode_value(value: object) -> str:
    """*value* as JSON text with tags for the types JSON lacks.

    Raises ``TypeError`` for anything but plain data, and ``ValueError`` or ``RecursionError`` for a value JSON cannot
    carry.
    """
    digits = sys.get_int_max_str_digits()
    # The candidate's integers are encoded whatever their size; its own code keeps the limit it set.
    sys.set_int_max_str_digits(0)
    try:
        return json.dumps(_plain(value))
    finally:
        sys.set_int_max_str_digits(digits)


def _decoded(value):
    kind = type(value)
    if kind in _SCALARS:
        return value
    if kind is list:
        return value if set(map(type, value)) <= _SCALARS else [_decoded(item) for item in value]
    if kind is dict and len(value) == 1:
        ((tag, body),) = value.items()
        if tag in ("tuple", "set", "frozenset") and type(body) is list:
            return {"tuple": tuple, "set": set, "frozenset": frozenset}[tag](map(_decoded, body))
        if tag == "dict" and type(body) is list and all(type(pair) is list and len(pair) == 2 for pair in body):
            return {_decoded(key): _decoded(item) for key, item in body}
        if tag == "bytes" and type(body) is str:
            return body.encode("latin-1")
        if tag == "complex" and type(body) is list and len(body) == 2 and all(type(part) is float for part in body):
            return complex(*body)
        if tag == "decimal" and type(body) is str:
            from decimal import Decimal

            return Decimal(body)
        if tag == "fraction" and type(body) is list and len(body) == 2 and all(type(part) is int for part in body):
            from fractions import Fraction

            return Fraction(*body)
        if tag == "numpy" and type(body) is list and len(body) == 2 and type(body[0]) is str:
            if _NUMPY_DTYPE.fullmatch(body[0]):
                import numpy

                return numpy.dtype(body[0]).type(_decoded(body[1]))
    raise ValueError("not a tagged plain value")


def decode_value(text: str) -> object:
    """The value *text* encodes (``encode_value``); ``ValueError`` if it encodes none."""
    try:
        return _decoded(json.loads(text))
    except (TypeError, ValueError, ArithmeticError, RecursionError) as error:
        raise ValueError(f"not a plain value: {error}") from error
