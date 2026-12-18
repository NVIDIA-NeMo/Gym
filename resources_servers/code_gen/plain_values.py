# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A candidate's value as JSON text that the server turns back into the same value.

The sandbox encodes what the candidate returned (``encode_value``), and the server decodes it (``decode_value``) and
compares it with the expected value, as the harness once did in the candidate's process. Only plain data crosses: the
JSON types, and tags for the rest (tuples, sets, dicts with any keys, bytes, complex, ``Decimal``, ``Fraction``, and
NumPy scalars and arrays with their dtype, a masked array with its mask, and a character array), so the comparison
sees the types the candidate returned and never runs its code. Uploaded with both harnesses; standard library only,
importing NumPy only to decode a NumPy value.
"""

import base64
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
# NumPy values that are fixed-size bytes: bool, integer, float, complex, datetime and timedelta scalars, and arrays
# of those or of fixed-width strings or bytes.
_NUMPY_SCALAR_KINDS = "biufcMm"
_NUMPY_ARRAY_KINDS = "biufcMmUS"
# Such a dtype as NumPy names it: a byte order, then a kind with an item size or a time unit, such as "<f4", "<U3" or
# "<M8[ms]".
_NUMPY_DTYPE = re.compile(r"[<>|=]?(?:[biufcUS]\d{1,9}|[Mm]8(?:\[\d{0,9}[A-Za-z]{1,2}\])?)")


def _numpy_bytes(array) -> list:
    # The values' own bytes, so each comes back exactly, and decoding allocates no more than the text carries.
    return [array.dtype.str, base64.b64encode(array.tobytes()).decode("ascii")]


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
    if numpy is not None and isinstance(value, numpy.generic) and value.dtype.kind in _NUMPY_SCALAR_KINDS:
        return {"numpy": _numpy_bytes(numpy.asarray(value))}
    if numpy is not None and isinstance(value, numpy.ndarray):
        if type(value) is not numpy.ndarray:
            # Two subclasses compare differently from their base array: a masked array's missing values equal
            # nothing, whatever is stored under them, and a character array ignores trailing whitespace.
            if isinstance(value, numpy.ma.MaskedArray):
                return {"masked": [_plain(value.data), _plain(numpy.ma.getmaskarray(value))]}
            if isinstance(value, numpy.char.chararray):
                return {"chararray": _plain(numpy.asarray(value))}
        # Any other subclass, such as a matrix, as its base array.
        array = numpy.asarray(value)
        if array.dtype.kind in _NUMPY_ARRAY_KINDS:
            return {"ndarray": [*_numpy_bytes(array), list(array.shape)]}
        if array.dtype.kind == "O":
            return {"ndarray": ["|O", _plain(array.ravel().tolist()), list(array.shape)]}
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


def _numpy_values(dtype: str, data: str):
    if not _NUMPY_DTYPE.fullmatch(dtype):
        raise ValueError(f"not a plain NumPy dtype: {dtype!r}")
    import numpy

    return numpy.frombuffer(base64.b64decode(data, validate=True), dtype=numpy.dtype(dtype))


def _numpy_objects(items: list):
    import numpy

    # Filled one by one, so an item that is a list stays one object.
    array = numpy.empty(len(items), dtype=object)
    for index, item in enumerate(items):
        array[index] = item
    return array


def _masked(data, mask):
    import numpy

    if not (
        isinstance(data, numpy.ndarray)
        and isinstance(mask, numpy.ndarray)
        and mask.dtype == bool
        and mask.shape == data.shape
    ):
        raise ValueError("not a masked array")
    return numpy.ma.MaskedArray(data, mask=mask)


def _chararray(array):
    import numpy

    if not (isinstance(array, numpy.ndarray) and array.dtype.kind in "US"):
        raise ValueError("not a character array")
    return array.view(numpy.char.chararray)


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
        if tag == "numpy" and type(body) is list and len(body) == 2 and all(type(part) is str for part in body):
            (scalar,) = _numpy_values(*body)
            return scalar
        if tag == "ndarray" and type(body) is list and len(body) == 3 and type(body[0]) is str:
            dtype, data, shape = body
            if type(shape) is list and all(type(size) is int for size in shape):
                if dtype == "|O" and type(data) is list:
                    return _numpy_objects(_decoded(data)).reshape(shape)
                if type(data) is str:
                    return _numpy_values(dtype, data).reshape(shape)
        if tag == "masked" and type(body) is list and len(body) == 2:
            return _masked(*map(_decoded, body))
        if tag == "chararray":
            return _chararray(_decoded(body))
    raise ValueError("not a tagged plain value")


def decode_value(text: str) -> object:
    """The value *text* encodes (``encode_value``); ``ValueError`` if it encodes none."""
    try:
        return _decoded(json.loads(text))
    except (TypeError, ValueError, ArithmeticError, RecursionError) as error:
        raise ValueError(f"not a plain value: {error}") from error
