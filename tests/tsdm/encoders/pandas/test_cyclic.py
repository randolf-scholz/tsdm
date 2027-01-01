"""Regression tests for the integer-domain cyclic encoder.

Run alongside cyclic_pandas.py with pytest. For use inside tsdm, adjust
the import below to the module containing CyclicEncoder and _mulmod.
"""

from fractions import Fraction
from math import lcm
from random import Random

import pandas as pd
import pytest
from pandas import Series
from pandas.testing import assert_series_equal

from tsdm.encoders.pandas.cyclic import CyclicEncoder, _mul_mod

INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1


def _int64_values(rng: Random, n: int) -> list[int]:
    return [
        INT64_MIN,
        INT64_MIN + 1,
        -(1 << 32),
        -1,
        0,
        1,
        (1 << 32) - 1,
        1 << 32,
        INT64_MAX - 1,
        INT64_MAX,
        *(rng.randrange(INT64_MIN, INT64_MAX + 1) for _ in range(n)),
    ]


@pytest.mark.parametrize("dtype", ["int64", "Int64"])
def test_mulmod(dtype: str) -> None:
    rng = Random(42)
    moduli = [1, 2, 3, 257, 2**32 - 1, 2**32, 2**32 + 1, 2**48, 2**62, INT64_MAX]
    moduli += [rng.randrange(1, INT64_MAX + 1) for _ in range(90)]
    values = _int64_values(rng, 42)
    if dtype == "Int64":
        values = [*values, pd.NA]
    x = Series(values, dtype=dtype)
    for q in moduli:
        for p in (0, 1, q - 1, rng.randrange(-q, q + 1)):
            expected = Series(
                [pd.NA if v is pd.NA else (int(v) * p) % q for v in values],
                dtype="Int64",
            )
            assert_series_equal(_mul_mod(x, p, q), expected)


CONFIGS = [
    (Fraction(1, 2),),  # Nyquist, no sine feature
    (Fraction(1, 7), Fraction(2, 7), Fraction(3, 7)),
    (Fraction(1, 6), Fraction(1, 4), Fraction(1, 2)),
    (Fraction(2, 15), Fraction(2, 9)),  # non-unit fundamental numerator
    (Fraction(1, 2**48),),  # individual denominator limit
    (Fraction(2**47 - 1, 2**48),),
    (Fraction(3, 2**30), Fraction(3, 2**30 - 3)),
    (Fraction(1, 3_037_000_499), Fraction(1, 3_037_000_497)),  # near int64 limit
]


@pytest.mark.parametrize("frequencies", CONFIGS)
@pytest.mark.parametrize("dtype", ["int64", "Int64"])
@pytest.mark.parametrize("feature_dtype", ["float64", "Float64"])
def test_round_trip(frequencies, dtype: str, feature_dtype: str) -> None:
    q = lcm(*(f.denominator for f in frequencies))
    rng = Random(123)
    values = [
        *_int64_values(rng, 256),
        q - 1,
        q,
        -q,
        *(rng.randrange(q) for _ in range(256)),
    ]
    if dtype == "Int64":
        values = [*values, pd.NA]
    x = Series(
        values, dtype=dtype, name="x", index=[i // 2 for i in range(len(values))]
    )
    encoder = CyclicEncoder(frequencies=frequencies, integer_domain=True)
    encoder.fit(x)
    y = encoder.encode(x).astype(feature_dtype)
    expected = Series(
        [pd.NA if v is pd.NA else int(v) % q for v in values],
        index=x.index,
        dtype=dtype,
        name=x.name,
    )
    assert_series_equal(encoder.decode(y), expected)


@pytest.mark.parametrize("dtype", ["int8", "int16", "int32", "Int8", "Int16", "Int32"])
def test_narrow_dtype(dtype: str) -> None:
    values = list(range(12))
    if dtype.startswith("Int"):
        values = [*values, pd.NA]
    x = Series(values, dtype=dtype, name="x")
    encoder = CyclicEncoder(periods=[6, 4], integer_domain=True)
    encoder.fit(x)
    assert_series_equal(encoder.decode(encoder.encode(x)), x)
