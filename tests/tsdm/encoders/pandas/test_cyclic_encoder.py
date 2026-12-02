r"""Regression tests for the cyclic encoder."""

from fractions import Fraction
from math import inf, nextafter

import numpy as np
import pytest
from pandas import DataFrame, Index, Series
from pandas.testing import assert_frame_equal, assert_series_equal

from tsdm.encoders.pandas import CyclicEncoder


@pytest.mark.parametrize("k", [2, 3, 4, 7, 8])
def test_fourier_basis(k: int) -> None:
    r"""The features form an orthogonal basis with exactly k columns."""
    x = Series(range(k), name="x")
    encoder = CyclicEncoder.from_cardinality(k)
    encoder.fit(x)
    encoded = encoder.encode(x)
    expected_columns = ["x_cos_0"]
    for i in range(1, k // 2 + 1):
        expected_columns.append(f"x_cos_{i}")
        if 2 * i != k:
            expected_columns.append(f"x_sin_{i}")

    assert encoded.columns.tolist() == expected_columns
    assert encoded.shape == (k, k)
    squared_norms = {
        column: k if column in {"x_cos_0", f"x_cos_{k / 2:g}"} else k / 2
        for column in expected_columns
    }
    expected_gram = DataFrame(
        {
            column: [norm if row == column else 0.0 for row in expected_columns]
            for column, norm in squared_norms.items()
        },
        index=expected_columns,
    )
    gram = encoded.T @ encoded
    assert_frame_equal(gram, expected_gram, check_dtype=False, rtol=1e-7, atol=1e-14)
    assert_series_equal(encoder.decode(encoded), x)

    shifted = x - 5 * k
    assert_series_equal(encoder.decode(encoder.encode(shifted)), x)


def test_cardinality_one() -> None:
    r"""A constant alone cannot specify a cycle."""
    with pytest.raises(ValueError, match="at least 2"):
        CyclicEncoder.from_cardinality(1)


@pytest.mark.parametrize("dtype", ["int64", "uint64"])
def test_large_integer_timestamps(dtype: str) -> None:
    r"""Adjacent integers retain distinct phases above float64's exact range."""
    x = Series(range(7), dtype=dtype, name="t")
    offset = 7 * 10**17 if dtype == "int64" else 7 * 2 * 10**18
    shifted = x + np.uint64(offset) if dtype == "uint64" else x + offset
    encoder = CyclicEncoder.from_cardinality(7)
    encoder.fit(x)
    encoded = encoder.encode(shifted)
    np.testing.assert_array_equal(encoded, encoder.encode(x))
    assert_series_equal(encoder.decode(encoded), x)


@pytest.mark.parametrize("integer_domain", [False, True])
def test_joint_period(integer_domain: bool) -> None:
    r"""Periods 4 and 6 have a joint period of 12 and no fundamental feature."""
    encoder = CyclicEncoder(
        periods=iter([6, Fraction(4)]), integer_domain=integer_domain
    )
    assert encoder.periods == (6, 4)
    assert all(isinstance(p, int) for p in encoder.periods)
    assert encoder.frequencies == (Fraction(1, 6), Fraction(1, 4))
    assert encoder.fundamental_frequency == Fraction(1, 12)
    assert encoder.fundamental_period == 12
    dtype = "int64" if integer_domain else "float64"
    offset = 12 * 10**17 if integer_domain else 12
    x = Series(range(12), dtype=dtype)
    encoder.fit(x)
    decoded = encoder.decode(encoder.encode(x + offset))
    assert_series_equal(decoded, x, rtol=0, atol=1e-14)


def test_configuration_conversion_protocols() -> None:
    r"""Normalize via the integer and float protocols and preserve fractions."""

    class IndexOnly:
        def __index__(self) -> int:
            return 2

    class FloatOnly:
        def __float__(self) -> float:
            return 4.0

    fraction = Fraction(1, 2)
    encoder = CyclicEncoder(frequencies=(fraction, IndexOnly(), FloatOnly()))
    first, second, third = encoder.frequencies
    assert first is fraction
    assert isinstance(second, int)
    assert isinstance(third, float)
    assert encoder.periods == (2, Fraction(1, 2), 0.25)
    assert tuple(map(type, encoder.periods)) == (int, Fraction, float)


@pytest.mark.parametrize(
    "frequencies",
    [
        [Fraction(2, 5)],
        [Fraction(4, 15), Fraction(2, 5)],
    ],
)
def test_integer_modular_inverse(frequencies: list[Fraction]) -> None:
    r"""Reconstruct the integer residue when the fundamental numerator exceeds one."""
    encoder = CyclicEncoder(frequencies=frequencies, integer_domain=True)
    fundamental = encoder.fundamental_frequency
    assert fundamental is not None
    assert fundamental.numerator == 2
    q = fundamental.denominator
    x = Series(range(-q, q), dtype="int64", name="x")
    encoder.fit(x)
    assert_series_equal(encoder.decode(encoder.encode(x)), x % q)


def test_exact_arithmetic_beyond_int64_products() -> None:
    r"""The modular products in both directions may exceed the signed int64 range."""
    q = 10_000_000_019
    f = Fraction(4_000_000_007, q)
    encoder = CyclicEncoder(frequencies=[f], integer_domain=True)
    x = Series([q // 3, None, q - 1], dtype="Int64", name="tick")
    encoder.fit(x)
    shifted = x - q * 100_000_000
    encoded = encoder.encode(shifted)
    assert_frame_equal(encoded, encoder.encode(x))
    assert_series_equal(encoder.decode(encoded), x)


@pytest.mark.parametrize("dtype", ["Int64", "UInt64", "Float64"])
def test_nullable_and_empty_series(dtype: str) -> None:
    r"""Missing phases propagate and both empty and full inputs retain their schema."""
    x = Series(
        [2, None, 1], dtype=dtype, index=Index(["a", "c", "a"], name="row"), name=42
    )
    encoder = (
        CyclicEncoder(periods=[4], include_constant=True)
        if dtype == "Float64"
        else CyclicEncoder.from_cardinality(4)
    )
    assert "frequencies" in repr(encoder)
    encoder.fit(x)
    assert not encoder.requires_fit
    assert encoder.params["fundamental_frequency"] == Fraction(1, 4)

    encoded = encoder.encode(x)
    assert encoded["42_cos_0"].tolist() == [1.0, 1.0, 1.0]
    assert encoded.drop(columns="42_cos_0").iloc[1].isna().all()
    assert_series_equal(encoder.decode(encoded.drop(columns="42_cos_0")), x)
    with pytest.raises(KeyError, match="42_sin_1"):
        encoder.decode(encoded.drop(columns="42_sin_1"))
    empty = x.iloc[:0]
    assert_frame_equal(encoder.encode(empty), encoded.iloc[:0])
    assert_series_equal(encoder.decode(encoder.encode(empty)), empty)


@pytest.mark.parametrize("dtype", ["float64", "Float64", "object"])
def test_integer_domain_requires_integer_dtype(dtype: str) -> None:
    r"""Integer-domain fitting requires an integer dtype even for whole values."""
    encoder = CyclicEncoder.from_cardinality(2)
    x = Series([0, 1], dtype=dtype)
    with pytest.raises(ValueError, match="integer"):
        encoder.fit(x)


def test_fit_rejects_complex_dtype() -> None:
    r"""Fitting on the real domain rejects complex dtypes."""
    encoder = CyclicEncoder(periods=[7])
    x = Series([0, 1j], dtype="complex128")
    with pytest.raises(ValueError, match=r"dtype|real"):
        encoder.fit(x)


def test_refit_updates_representation_and_schema() -> None:
    r"""Refitting updates the decoded dtype and encoded column names."""
    encoder = CyclicEncoder(periods=[7, 4.1])
    ticks = Series([0.0, None, 6.0], dtype="Float32", name="tick")
    encoder.fit(ticks)
    features = encoder.encode(ticks)
    assert features.iloc[1].isna().all()
    assert_series_equal(encoder.decode(features), ticks, atol=1e-7)

    times = Series([0.25, None, 6.5], dtype="Float64", name="time")
    encoder.fit(times)
    features = encoder.encode(times)
    expected_features = ["time_cos_1", "time_sin_1", "time_cos_2", "time_sin_2"]
    assert features.columns.tolist() == expected_features
    assert_series_equal(encoder.decode(features), times)


@pytest.mark.parametrize("frequency", [Fraction(3, 5), 1])
def test_reject_aliased_frequencies(frequency: int | Fraction) -> None:
    r"""Integer-domain configurations are limited to the Nyquist frequency."""
    with pytest.raises(ValueError, match="at most"):
        CyclicEncoder(frequencies=[frequency], integer_domain=True)


@pytest.mark.parametrize(
    "frequencies",
    [
        (Fraction(1, 2**63),),
        (Fraction(1, 2**32 + 1), Fraction(1, 2**32)),
    ],
)
def test_integer_domain_frequencies_must_fit_int64(
    frequencies: tuple[Fraction, ...],
) -> None:
    r"""Reject oversized denominators in configured and fundamental frequencies."""
    with pytest.raises(ValueError, match="must fit in int64"):
        CyclicEncoder(frequencies=frequencies, integer_domain=True)


def test_continuous_periodic_boundaries() -> None:
    r"""Continuous round trips agree in circular distance, including near the cut."""
    period = 12.0
    x = Series([0.0, 1e-14, -1e-14, period - 2e-14, period + 2e-14, 25.25])
    encoder = CyclicEncoder(periods=[6, 4])
    encoder.fit(x)
    decoded = encoder.decode(encoder.encode(x))
    distance = ((decoded - x + period / 2) % period) - period / 2
    np.testing.assert_allclose(distance, 0, atol=8e-15)
    assert decoded.between(0, period, inclusive="left").all()
    assert decoded.iloc[3] > period - 1e-13


def test_progressive_approximate_configuration() -> None:
    r"""Float periods preserve their supplied values and use progressive decoding."""
    x = Series([0.0, 0.25, 4.125, 9.875, np.nan], dtype="float32", name="x")
    encoder = CyclicEncoder(periods=(10.0, 4.1))
    assert encoder.periods == (10.0, 4.1)
    assert all(isinstance(p, float) for p in encoder.periods)
    assert encoder.fundamental_period is None
    assert encoder.bezout_coefficients is None
    encoder.fit(x)
    assert_series_equal(encoder.decode(encoder.encode(x)), x)


@pytest.mark.parametrize(
    "frequencies",
    [
        [],
        [0],
        [-1],
        [float("inf")],
        [2, 1],
        [1, 1],
        [Fraction(1, 10**500)],
        [10**500],
    ],
)
def test_invalid_frequencies(frequencies: list[int | float | Fraction]) -> None:
    r"""Reject an empty, unordered, or unrepresentable configuration."""
    with pytest.raises(ValueError, match=r"nonempty|positive|increasing"):
        CyclicEncoder(frequencies=frequencies)


def test_nan_configuration() -> None:
    r"""Reject NaN even when the sequence contains a valid value."""
    nan = float("nan")
    with pytest.raises(ValueError, match="finite and positive"):
        CyclicEncoder(frequencies=[1.0, nan])
    with pytest.raises(ValueError, match="finite and positive"):
        CyclicEncoder(periods=[2.0, nan])


@pytest.mark.parametrize("periods", [(4, 6), (4, 4)])
def test_periods_must_decrease(periods: tuple[int, int]) -> None:
    r"""Explicit periods must be supplied in strictly decreasing order."""
    with pytest.raises(ValueError, match="periods must be strictly decreasing"):
        CyclicEncoder(periods=periods)


@pytest.mark.parametrize("period", [0, -1, inf, nextafter(0.0, 1.0)])
def test_unrepresentable_periods(period: float) -> None:
    r"""A period and its reciprocal must both be finite and positive."""
    with pytest.raises(ValueError, match="positive"):
        CyclicEncoder(periods=[period])


def test_rounded_reciprocals_must_be_distinct() -> None:
    r"""Distinct float inputs can round to the same reciprocal."""
    low, high = 1.9, nextafter(1.9, inf)
    with pytest.raises(ValueError, match="periods must be strictly decreasing"):
        CyclicEncoder(frequencies=(low, high))
    with pytest.raises(ValueError, match="frequencies must be strictly increasing"):
        CyclicEncoder(periods=(high, low))


@pytest.mark.parametrize("kwargs", [{}, {"frequencies": (1,), "periods": (1,)}])
def test_frequencies_and_periods_are_exclusive(
    kwargs: dict[str, tuple[int, ...]],
) -> None:
    r"""Exactly one of the two configuration inputs is required."""
    with pytest.raises(ValueError, match="exactly one"):
        CyclicEncoder(**kwargs)  # pyrefly: ignore[no-matching-overload]


def test_unrepresentable_fundamental_period() -> None:
    r"""Individually representable periods can have an unrepresentable joint period."""
    with pytest.raises(ValueError, match="fundamental period"):
        CyclicEncoder(periods=[10**200 + 1, 10**200])


@pytest.mark.parametrize("descending", [False, True])
def test_linear_spacing(descending: bool) -> None:
    r"""Rational endpoint and step schedules produce the same exact grid."""
    frequencies = (Fraction(1, 5), Fraction(3, 10), Fraction(2, 5))
    start, stop = frequencies[-1::-2] if descending else frequencies[::2]
    endpoint = CyclicEncoder.from_linear_spacing(start, stop=stop, num=3)
    step = CyclicEncoder.from_linear_spacing(start, step=(stop - start) / 2, num=3)
    for encoder in (endpoint, step):
        assert encoder.frequencies == frequencies
        assert encoder.fundamental_frequency == Fraction(1, 10)


def test_linear_spacing_requires_positive_frequencies() -> None:
    r"""The zero-frequency component is selected with include_constant."""
    with pytest.raises(ValueError, match="positive"):
        CyclicEncoder.from_linear_spacing(0, stop=1, num=3)


@pytest.mark.parametrize("descending", [False, True])
def test_geometric_spacing(descending: bool) -> None:
    r"""Explicit rational ratios stay exact and endpoint interpolation stays float."""
    start, stop = (2, 1) if descending else (1, 2)
    ratio = Fraction(1, 2) if descending else 2
    exact = CyclicEncoder.from_geometric_spacing(start, ratio=ratio, num=3)
    expected = (Fraction(1, 2), 1, 2) if descending else (1, 2, 4)
    assert exact.frequencies == expected
    assert tuple(map(type, exact.frequencies)) == tuple(map(type, expected))
    approximate = CyclicEncoder.from_geometric_spacing(start, stop=stop, num=3)
    np.testing.assert_allclose(
        np.asarray(approximate.frequencies, dtype=float), (1, np.sqrt(2), 2)
    )
    assert approximate.fundamental_frequency is None
