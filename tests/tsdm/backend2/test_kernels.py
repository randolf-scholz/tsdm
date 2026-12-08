__all__ = [
    "TestArrayEqual",
    "TestAsarray",
    "TestAstype",
    "TestBroadcastArrays",
    "TestBroadcastTo",
    "TestClip",
    "TestConcat",
    "TestDropMissing",
    "TestFullLike",
    "TestBetweenOutside",
    "TestItem",
    "TestLikeCreation",
    "TestMaskedReplace",
    "TestMissingPredicates",
    "TestNanReductions",
    "TestRemoveOutliers",
    "TestResultType",
    "TestSafeCast",
    "TestSplit",
    "TestToList",
    "TestWhere",
]

from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from datetime import UTC, date, datetime, timedelta
from enum import Flag, auto
from functools import partial
from itertools import product
from math import inf, nan
from typing import Any, NamedTuple
from warnings import catch_warnings, filterwarnings, simplefilter

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pytest
import torch

import tsdm.backend2 as B
from tests.test_utils import pytest_xfail
from tsdm.backend2 import (
    BroadcastError,
    DTypeError,
    ShapeError,
    UnsafeCastError,
    array_namespace,
)
from tsdm.backend2.protocols import ArrayAPI_Extension, PyScalar
from tsdm.types.aliases import Axis

from .fixtures import (
    ARRAY_FACTORIES,
    BACKENDS,
    BACKENDS_WITH_NULL,
    FLOAT_DATA,
    INT_FACTORIES,
    NULLABLE_DATA_TYPES,
    NULLABLE_FLOAT_DATA,
    NULLABLE_FLOAT_FACTORIES,
    NULLABLE_REDUCTION_DATA,
    PANDAS_NULLABLE_FLOAT_FACTORIES,
)

_DATETIME = np.array(["NaT", "2025-01-01"], dtype="datetime64[ns]")
_TIMEDELTA = np.array(["NaT", 1], dtype="timedelta64[ns]")
NUMPY_TEMPORAL_ARRAYS = {
    "numpy-datetime": _DATETIME,
    "numpy-timedelta": _TIMEDELTA,
}
TEMPORAL_ARRAYS = {
    **NUMPY_TEMPORAL_ARRAYS,
    "pandas-datetime": pd.Series(_DATETIME),
    "pandas-timedelta": pd.Series(_TIMEDELTA),
}


class TestBetweenOutside:
    BOUNDS = {
        "closed": ((0, 1), {}, [False, True, True, False, False]),
        "left-closed": ((0,), {"below": 1}, [False, True, False, False, False]),
        "right-closed": ((None, 1), {"above": 0}, [False, False, True, False, False]),
        "open": ((), {"above": 0, "below": 1}, [False, False, False, False, False]),
        "unbounded": ((), {}, [True, True, True, True, False]),
    }
    FRACTIONAL_BOUND_FACTORIES = {
        **ARRAY_FACTORIES,
        "pandas-arrow": partial(pd.Series, dtype="int64[pyarrow]"),
    }
    UINT8_FACTORIES = {
        "numpy": partial(np.array, dtype=np.uint8),
        "pandas-numpy": partial(pd.Series, dtype="uint8"),
        "pandas-arrow": partial(pd.Series, dtype="uint8[pyarrow]"),
        "torch": partial(torch.tensor, dtype=torch.uint8),
        "polars": partial(pl.Series, dtype=pl.UInt8),
        "pyarrow": partial(pa.array, type=pa.uint8()),
    }
    BOUND_VALUES = {
        "omitted": (None, None),
        "null": (None, None),
        "nan": (nan, nan),
        "finite": (0.0, 2.0),
    }
    BOUND_PAIRS = {
        f"{backend}-lower-{lower}-upper-{upper}": (backend, lower, upper)
        for backend, lower, upper in product(
            ("numpy", "torch", *NULLABLE_FLOAT_FACTORIES), BOUND_VALUES, BOUND_VALUES
        )
        if backend in NULLABLE_FLOAT_FACTORIES or "null" not in (lower, upper)
    }
    TEMPORAL_FACTORIES = {
        "pandas-numpy": lambda data: pd.Series(data.to_numpy(zero_copy_only=False)),
        "pandas-arrow": lambda data: pd.Series(data, dtype=pd.ArrowDtype(data.type)),
        "polars": pl.Series,
        "pyarrow": lambda data: data,
    }
    TEMPORAL_BOUNDS = {
        # Bound names, expected membership with null bounds, positions with NaT bounds.
        "unbounded": ({}, [True, True, True, True, True], ()),
        "closed": ({"min": "lower", "max": "upper"}, [False, True, True, True, False], ()),
        "open": ({"above": "lower", "below": "upper"}, [False, False, True, False, False], ()),
        "left-closed": ({"min": "lower", "below": "upper"}, [False, True, True, False, False], ()),
        "right-closed": ({"above": "lower", "max": "upper"}, [False, False, True, True, False], ()),
        "lower-only": ({"min": "lower"}, [False, True, True, True, True], ()),
        "upper-only": ({"below": "upper"}, [True, True, True, False, False], ()),
        "missing-min": ({"min": "missing", "max": "upper"}, [True, True, True, True, False], (0, 1, 2, 3, 4)),
        "missing-max": ({"min": "lower", "max": "missing"}, [False, True, True, True, True], (0, 1, 2, 3, 4)),
        "elementwise": ({"min": "min_array", "max": "max_array"}, [True, True, False, True, False], (0, 1, 2, 4)),
    }  # fmt: skip

    def _check_temporal_bounds(
        self, backend: str, case: str, *, dtype: pa.DataType
    ) -> None:
        factory = self.TEMPORAL_FACTORIES[backend]
        x = factory(pa.array([-1, 0, 1, 2, 3, None], type=dtype))
        limits = {
            "lower": x[1],
            "upper": x[3],
            "missing": x[-1:],
            "min_array": factory(pa.array([None, 0, None, 2, None, 0], type=dtype)),
            "max_array": factory(pa.array([2, None, 0, 2, 2, 2], type=dtype)),
        }
        names, membership, nat_positions = self.TEMPORAL_BOUNDS[case]
        bounds = {key: limits[name] for key, name in names.items()}
        native_nat = backend == "pandas-numpy"
        xp = array_namespace(x)

        if native_nat and "missing" in names.values():
            # Aligning the singleton bound requires inserting nulls at absent labels.
            for predicate in (xp.between, xp.outside):
                with pytest.raises(DTypeError, match="dtype does not support nulls"):
                    predicate(x, **bounds)
            return

        # Native NaT invalidates both masks. A stored null bound leaves its side unbounded.
        valid = [
            index not in nat_positions or not native_nat
            for index in range(len(membership))
        ]
        input_missing = False if native_nat else None
        expected_inside = [
            *[ok and match for ok, match in zip(valid, membership, strict=True)],
            input_missing,
        ]
        expected_outside = [
            *[ok and not match for ok, match in zip(valid, membership, strict=True)],
            input_missing,
        ]

        inside = pa.array(xp.between(x, **bounds)).to_pylist()
        outside = pa.array(xp.outside(x, **bounds)).to_pylist()
        assert (inside, outside) == (expected_inside, expected_outside)

    @pytest.mark.parametrize("case", TEMPORAL_BOUNDS)
    @pytest.mark.parametrize("backend", TEMPORAL_FACTORIES)
    def test_timedelta(self, backend: str, case: str) -> None:
        r"""Apply interval predicates to durations with native missing values."""
        self._check_temporal_bounds(backend, case, dtype=pa.duration("us"))

    @pytest.mark.parametrize("case", TEMPORAL_BOUNDS)
    @pytest.mark.parametrize("backend", TEMPORAL_FACTORIES)
    def test_datetime(self, backend: str, case: str) -> None:
        r"""Apply interval predicates to timestamps with native missing values."""
        self._check_temporal_bounds(backend, case, dtype=pa.timestamp("us"))

    @pytest.mark.parametrize("case", BOUNDS)
    @pytest.mark.parametrize("backend", ARRAY_FACTORIES)
    def test_endpoints(self, backend: str, case: str) -> None:
        x = ARRAY_FACTORIES[backend]([-1.0, 0.0, 1.0, 2.0, nan])
        xp = array_namespace(x)
        args, kwargs, expected = self.BOUNDS[case]
        inside = xp.between(x, *args, **kwargs)
        outside = xp.outside(x, *args, **kwargs)
        expected_outside = [*[not value for value in expected[:-1]], False]
        assert np.asarray(inside).tolist() == expected
        assert np.asarray(outside).tolist() == expected_outside

    @pytest.mark.parametrize("backend", FRACTIONAL_BOUND_FACTORIES)
    def test_fractional_bounds_on_integer_array(self, backend: str) -> None:
        x = self.FRACTIONAL_BOUND_FACTORIES[backend]([1, 2, 3])
        xp = array_namespace(x)
        inside = xp.between(x, min=1.5, below=2.5)
        outside = xp.outside(x, min=1.5, below=2.5)
        assert np.asarray(inside).tolist() == [False, True, False]
        assert np.asarray(outside).tolist() == [True, False, True]

        lower = xp.asarray([0.7, 2.5, 1.2], dtype=xp.data_types.float64)
        inside = xp.between(x, min=lower, below=4)
        outside = xp.outside(x, min=lower, below=4)
        assert np.asarray(inside).tolist() == [True, False, True]
        assert np.asarray(outside).tolist() == [False, True, False]

    @pytest.mark.parametrize("backend", UINT8_FACTORIES)
    def test_non_uint8_bounds_on_uint8_array(self, backend: str) -> None:
        r"""Compare uint8 values against negative, oversized, and fractional bounds."""
        x = self.UINT8_FACTORIES[backend]([0, 1, 2, 255])
        xp = array_namespace(x)

        inside = xp.between(x, -1, 1)
        outside = xp.outside(x, -1, 1)
        actual_inside = np.asarray(inside).tolist()
        actual_outside = np.asarray(outside).tolist()
        assert actual_inside == [True, True, False, False]
        assert actual_outside == [False, False, True, True]

        inside = xp.between(x, 254, 256)
        outside = xp.outside(x, 254, 256)
        actual_inside = np.asarray(inside).tolist()
        actual_outside = np.asarray(outside).tolist()
        assert actual_inside == [False, False, False, True]
        assert actual_outside == [True, True, True, False]

        inside = xp.between(x, 0.5, 254.5)
        outside = xp.outside(x, 0.5, 254.5)
        actual_inside = np.asarray(inside).tolist()
        actual_outside = np.asarray(outside).tolist()
        assert actual_inside == [False, True, True, False]
        assert actual_outside == [True, False, False, True]

    @pytest.mark.parametrize("backend", ARRAY_FACTORIES)
    def test_conflicting_bounds(self, backend: str) -> None:
        x = ARRAY_FACTORIES[backend]([0, 1, 2])
        xp = array_namespace(x)
        for predicate in (xp.between, xp.outside):
            with pytest.raises(ValueError, match="min and above"):
                predicate(x, 0, above=0)
            with pytest.raises(ValueError, match="max and below"):
                predicate(x, None, 1, below=1)

    @pytest.mark.parametrize("backend", ARRAY_FACTORIES)
    def test_broadcast_bounds(self, backend: str) -> None:
        factory = ARRAY_FACTORIES[backend]
        x = factory([1])
        xp = array_namespace(x)
        lower = factory([0, 1, 2])
        upper = factory([1])

        if backend == "pandas":
            # Aligning the singletons to labels 1 and 2 would require integer nulls.
            for predicate in (xp.between, xp.outside):
                with pytest.raises(DTypeError, match="dtype does not support nulls"):
                    predicate(x, lower, upper)
            return

        inside = xp.between(x, lower, upper)
        outside = xp.outside(x, lower, upper)
        assert np.asarray(inside).tolist() == [True, True, False]
        assert np.asarray(outside).tolist() == [False, False, True]

    @pytest.mark.parametrize("case", BOUND_PAIRS)
    def test_bound_pairs(self, case: str) -> None:
        r"""Check both interval masks and their XOR across all bound pairs."""
        backend, lower_kind, upper_kind = self.BOUND_PAIRS[case]
        lower = self.BOUND_VALUES[lower_kind][0]
        upper = self.BOUND_VALUES[upper_kind][1]
        x = np.array([-1.0, 0.0, 1.0, 2.0, 3.0, nan])

        if nullable := (backend in NULLABLE_FLOAT_FACTORIES):
            factory = NULLABLE_FLOAT_FACTORIES[backend]
            arg = factory(pa.array([*x, None], type=pa.float64()))
            null_bound = factory(pa.array([None], type=pa.float64()))
        else:
            arg = ARRAY_FACTORIES[backend](x)
            null_bound = None

        xp = array_namespace(arg)
        bounds = (
            null_bound if lower_kind == "null" else lower,
            null_bound if upper_kind == "null" else upper,
        )
        inside, outside = (
            pa.array(np.asarray(result), type=pa.bool_(), from_pandas=True)
            for result in (xp.between(arg, *bounds), xp.outside(arg, *bounds))
        )
        actual = {
            "between": inside.to_pylist(),
            "outside": outside.to_pylist(),
            "xor": pc.xor(inside[: len(x)], outside[: len(x)]).to_pylist(),
        }

        # assemble expected result
        min_value = -inf if lower is None else lower
        max_value = inf if upper is None else upper
        has_nan = np.isnan(x) | np.isnan(min_value) | np.isnan(max_value)
        expected_inside = (~has_nan & (min_value <= x) & (x <= max_value)).tolist()
        expected_outside = (~has_nan & ((x < min_value) | (max_value < x))).tolist()
        null_result = None if xp.supports_null(xp.data_types.bool) else False
        if nullable:
            expected_inside.append(null_result)
            expected_outside.append(null_result)
        expected = {
            "between": expected_inside,
            "outside": expected_outside,
            "xor": (~has_nan).tolist(),
        }
        assert actual == expected

    @pytest.mark.parametrize("backend", NULLABLE_FLOAT_FACTORIES)
    def test_missing_values_and_bounds(self, backend: str) -> None:
        factory = NULLABLE_FLOAT_FACTORIES[backend]
        x = factory(pa.array([1.0, 1.0, nan, None]))
        xp = array_namespace(x)
        upper = factory(pa.array([nan, None, 2.0, 2.0]))
        inside = pa.array(xp.between(x, max=upper)).to_pylist()
        outside = pa.array(xp.outside(x, max=upper)).to_pylist()
        actual = {"between": inside, "outside": outside}
        expected = {
            "between": [False, True, False, None],
            "outside": [False, False, False, None],
        }
        assert actual == expected

    def test_pandas_bounds_are_by_index(self) -> None:
        x = pd.Series({"a": 1, "b": 3}, name="values")
        expected_dtype = (x == x).dtype
        lower = pd.Series({"b": 2, "a": 2})
        expected = pd.Series({"a": False, "b": True}, dtype=expected_dtype)
        xp = array_namespace(x)
        inside = xp.between(x, min=lower)
        pd.testing.assert_series_equal(inside, expected)

    def test_arrow_unsigned_scalar_bound_preserves_precision(self) -> None:
        x = pa.array([0, 2**64 - 2, 2**64 - 1], type=pa.uint64())
        xp = array_namespace(x)
        lower = pa.scalar(0, type=x.type)
        upper = pa.scalar(2**64 - 1, type=x.type)
        inside = xp.between(x, lower, below=upper)
        assert inside.to_pylist() == [True, True, False]


class TestArrayEqual:
    NULLABLE_TEST_CASES = {
        "": ([None, nan], "float32", [nan, nan], "float32", False),
    }

    @pytest.mark.parametrize("case", ARRAY_FACTORIES)
    def test_array_equal_mismatch(self, case: str) -> None:
        r"""Reject differently shaped arrays and a NaN paired with a finite value."""
        array = ARRAY_FACTORIES[case](FLOAT_DATA)
        xp = array_namespace(array)
        finite = array[:1]
        missing = array[2:3]
        assert not xp.array_equal(array, finite)
        assert not xp.array_equal(finite, missing)
        assert not xp.array_equal(finite, missing, equal_nan=True)

    @pytest.mark.parametrize("case", PANDAS_NULLABLE_FLOAT_FACTORIES)
    def test_pandas_array_equal_with_nulls_and_nans(self, case: str) -> None:
        x = PANDAS_NULLABLE_FLOAT_FACTORIES[case](NULLABLE_FLOAT_DATA).set_axis(
            ["a", "a", "b"]
        )
        y = x.rename("values")
        swapped = x.iloc[[0, 2, 1]].set_axis(x.index)
        relabeled = x.set_axis(["a", "a", "c"])
        finite = x.iloc[:1]
        cast = finite.astype("float64")
        xp = array_namespace(x)

        assert not xp.array_equal(x, y)
        assert xp.array_equal(x, y, equal_nan=True)
        assert not xp.array_equal(x, swapped, equal_nan=True)
        assert not xp.array_equal(x, relabeled, equal_nan=True)
        assert not xp.array_equal(finite, cast)

    def test_polars_array_equal_nulls_and_nans(self) -> None:
        nan = float("nan")
        x = pl.Series("x", [1.0, None, nan], dtype=pl.Float32)
        y = pl.Series("y", [1.0, None, nan], dtype=pl.Float64)
        swapped = pl.Series("y", [1.0, nan, None], dtype=pl.Float64)
        different = pl.Series("y", [2.0, None, nan], dtype=pl.Float64)
        integers = pl.Series("ints", [1, None, 2])
        xp = array_namespace(x)

        assert xp.array_equal(x[:2], y[:2])
        assert xp.array_equal(x[:2], integers[:2])
        for a, b in ((x, y), (y, x)):
            assert not xp.array_equal(a, b)
            assert xp.array_equal(a, b, equal_nan=True)
        assert not xp.array_equal(x, swapped, equal_nan=True)
        assert not xp.array_equal(x, different, equal_nan=True)
        assert not xp.array_equal(x, integers, equal_nan=True)

    @pytest.mark.parametrize("case", NUMPY_TEMPORAL_ARRAYS)
    def test_array_equal_nat(self, case: str) -> None:
        array = NUMPY_TEMPORAL_ARRAYS[case]
        xp = array_namespace(array)
        copied = array.copy()
        assert not xp.array_equal(array, copied)
        assert xp.array_equal(array, copied, equal_nan=True)
        assert not xp.array_equal(array[:1], array[1:], equal_nan=True)

    def test_numpy_array_equal_across_dtypes(self) -> None:
        integers = np.array([1, 2, 3], dtype=np.int64)
        floats = np.array([1, 2, 3], dtype=np.float64)
        xp = array_namespace(integers)
        assert xp.array_equal(integers, floats)


class CastingOption(Flag):
    # switches
    UNSIGNED_OVERFLOW = auto()  # flags u16(1000) -> u8(232)
    UNSIGNED_UNDERFLOW = auto()  # flags i8(-1) -> u8(255)
    INTEGER_OVERFLOW = auto()  # flags i32(1000) -> i8(-24)
    INTEGER_UNDERFLOW = auto()  # flags i32(-1000) -> i8(24)
    FLOAT_TRUNCATION = auto()  # flags f32(1.4) -> i32(1)
    FLOAT_OVERFLOW = auto()  # flags f64(1e40) -> INF
    FLOAT_UNDERFLOW = auto()  # flags f64(1e-50) -> f32(0)
    FLOAT_ROUNDING = auto()  # flags f64(1.1) -> f32(1.1)
    COMPLEX_TRUNCATION = auto()  # flags c64(1.0j) -> f32(0.0)
    BOOL_NON_BINARY = auto()  # flags i8(2) -> b1(True)

    SAME_KIND = auto()  # flags x.dtype.kind != y.dtype.kind
    SAME_VALUE = auto()  # flags any(x != y) (up to null/NaN)

    NEVER = 0  # flags nothing

    def resolve(self) -> CastingOption:
        r"""Include the specific rejection rules implied by the generic checks.

        `SAME_KIND` includes losses that always cross dtype kinds. For
        losses that can also occur within one kind, the source and target
        dtypes determine whether that rule applies.
        """
        resolved = self
        if self.SAME_KIND in self:
            resolved = resolved | (
                self.UNSIGNED_UNDERFLOW
                | self.FLOAT_TRUNCATION
                | self.COMPLEX_TRUNCATION
                | self.BOOL_NON_BINARY
            )
        if self.SAME_VALUE in self:
            resolved = resolved | (
                self.UNSIGNED_UNDERFLOW
                | self.FLOAT_TRUNCATION
                | self.COMPLEX_TRUNCATION
                | self.BOOL_NON_BINARY
                | self.UNSIGNED_OVERFLOW
                | self.INTEGER_OVERFLOW
                | self.INTEGER_UNDERFLOW
                | self.FLOAT_OVERFLOW
                | self.FLOAT_UNDERFLOW
                | self.FLOAT_ROUNDING
            )
        return resolved


C = CastingOption

ASTYPE_OPTIONS = (
    C.UNSIGNED_OVERFLOW
    | C.UNSIGNED_UNDERFLOW
    | C.INTEGER_OVERFLOW
    | C.INTEGER_UNDERFLOW
    | C.FLOAT_TRUNCATION
    # | C.FLOAT_OVERFLOW
    # | C.FLOAT_UNDERFLOW
    # | C.FLOAT_ROUNDING
    | C.COMPLEX_TRUNCATION
    # | C.BOOL_NON_BINARY
).resolve()

ASARRAY_OPTIONS = ASTYPE_OPTIONS.resolve()


SAFE_CAST = ASTYPE_OPTIONS | C.FLOAT_OVERFLOW | C.FLOAT_UNDERFLOW
SAFE_CAST_SAME_VALUE = (ASTYPE_OPTIONS | C.SAME_VALUE).resolve()


class Case(NamedTuple):
    r"""Typed cast input and the single rule it exercises.

    `NEVER` marks a cast that violates none of the rules.
    """

    value: PyScalar | list[PyScalar]
    source_dtype: str
    target_type: str
    expected: CastingOption


CAST_CASES: dict[str, Case] = {
    "i32-to-u32-negative": Case(-1, "int32", "uint32", C.UNSIGNED_UNDERFLOW),
    "u16-to-u8-overflow": Case(1000, "uint16", "uint8", C.UNSIGNED_OVERFLOW),
    "i32-to-i8-overflow": Case(128, "int32", "int8", C.INTEGER_OVERFLOW),
    "i32-to-i8-underflow": Case(-129, "int32", "int8", C.INTEGER_UNDERFLOW),
    "u32-to-i32-overflow": Case(2**31, "uint32", "int32", C.INTEGER_OVERFLOW),
    "f64-to-f32-overflow": Case(1e40, "float64", "float32", C.FLOAT_OVERFLOW),
    "f64-to-f32-underflow": Case(1e-50, "float64", "float32", C.FLOAT_UNDERFLOW),
    "i64-to-f64-rounding": Case(2**53 + 1, "int64", "float64", C.FLOAT_ROUNDING),
    "f64-to-f32-rounding": Case(1.1, "float64", "float32", C.FLOAT_ROUNDING),
    "f32-to-i32-truncation": Case(1.5, "float32", "int32", C.FLOAT_TRUNCATION),
    "c64-to-f32-truncation": Case(1 + 2j, "complex64", "float32", C.COMPLEX_TRUNCATION),
    "i8-to-bool-nonbinary": Case(2, "int8", "bool", C.BOOL_NON_BINARY),
    "u8-to-bool-nonbinary": Case(2, "uint8", "bool", C.BOOL_NON_BINARY),
    "f32-to-bool-nonbinary": Case(-0.5, "float32", "bool", C.BOOL_NON_BINARY),
    "c64-to-bool-nonbinary": Case(2j, "complex64", "bool", C.BOOL_NON_BINARY),
    "i64-to-f64-exact": Case(2**53, "int64", "float64", C.SAME_KIND),
    "bool-to-i8": Case(True, "bool", "int8", C.SAME_KIND),  # ruff: ignore[FBT003]
    "bool-to-u8": Case(True, "bool", "uint8", C.SAME_KIND),  # ruff: ignore[FBT003]
    "bool-to-f32": Case(True, "bool", "float32", C.SAME_KIND),  # ruff: ignore[FBT003]
    "bool-to-c64": Case(True, "bool", "complex64", C.SAME_KIND),  # ruff: ignore[FBT003]
    "i8-to-i16-widening": Case(7, "int8", "int16", C.NEVER),
    "f32-to-f64-nan": Case(nan, "float32", "float64", C.NEVER),
    "f64-to-f32-nan": Case(nan, "float64", "float32", C.NEVER),
}


def _make_cast_reference(case: Case, /) -> pa.Array | np.ndarray:
    r"""Build a typed reference array, preserving Arrow nulls separately from NaNs."""
    values = case.value if isinstance(case.value, list) else [case.value]
    if case.source_dtype == "complex64":
        # Arrow has no native complex64 dtype.
        return np.array(values, dtype=np.complex64)
    return pa.array(
        values, type=pa.type_for_alias(case.source_dtype), from_pandas=False
    )


def _get_cast_dtype(backend: str, target_dtype: str, /) -> Any:
    r"""Resolve a dtype supported by the backend's native arrays."""
    if target_dtype == "complex64" and backend in {"polars", "pyarrow", "pandas-arrow"}:
        pytest.skip(f"{backend} has no native complex64 dtype")
    xp: ArrayAPI_Extension[Any] = BACKENDS[backend]
    return xp.get_dtype(target_dtype)


def _make_cast_array(
    backend: str, values: list[PyScalar], /, *, source_dtype: str
) -> Any:
    r"""Build a native input while keeping the source dtype from the cast case."""
    xp: ArrayAPI_Extension[Any] = BACKENDS[backend]
    dtype = _get_cast_dtype(backend, source_dtype)
    return xp.asarray(values, dtype=dtype)


@contextmanager
def _check_cast_rejection(raises: bool, /, *, backend: str) -> Generator[None]:
    r"""Check cast rejection and xfail if the cast only warns about data loss."""
    COMPLEX_CAST_WARNING = "Casting complex values to real discards the imaginary part"

    if not raises:
        yield
        return

    with ExitStack() as stack, catch_warnings(record=True) as caught:
        if backend == "torch":
            stack.callback(torch.set_warn_always, torch.is_warn_always_enabled())
            torch.set_warn_always(True)
        filterwarnings("always", message=COMPLEX_CAST_WARNING)
        try:
            yield
        except Warning:
            raise
        except Exception:
            return

    if any(str(warning.message).startswith(COMPLEX_CAST_WARNING) for warning in caught):
        pytest.xfail(COMPLEX_CAST_WARNING)
    pytest.fail("conversion returned without raising")


class TestAsarray:
    @pytest.mark.parametrize("input_form", ["scalar", "list", "array"])
    @pytest.mark.parametrize("case", CAST_CASES)
    @pytest.mark.parametrize("backend", BACKENDS)
    def test_asarray_cast_safety(
        self, backend: str, case: str, *, input_form: str
    ) -> None:
        r"""Check which conversions raise for scalars, lists, and native arrays."""
        cast_case = CAST_CASES[case]
        values = _make_cast_reference(cast_case).tolist()
        xp: ArrayAPI_Extension[Any] = BACKENDS[backend]
        dtype = _get_cast_dtype(backend, cast_case.target_type)

        match input_form:
            case "scalar":
                if len(values) != 1:
                    pytest.skip("Only singleton inputs have a scalar form")
                [obj] = values
            case "list":
                obj = values
            case "array":
                obj = _make_cast_array(
                    backend, values, source_dtype=cast_case.source_dtype
                )
            case _:
                raise AssertionError(f"Unsupported input form: {input_form}")

        raises = bool(cast_case.expected & ASARRAY_OPTIONS)
        with _check_cast_rejection(raises, backend=backend):
            xp.asarray(obj, dtype=dtype)

    @pytest.mark.parametrize("case", NULLABLE_FLOAT_FACTORIES)
    def test_tabular_asarray(self, case: str) -> None:
        r"""Convert native arrays, scalars, and sequences to native arrays."""
        factory = NULLABLE_FLOAT_FACTORIES[case]
        array = factory(NULLABLE_FLOAT_DATA)
        xp = array_namespace(array)

        result = xp.asarray(array)
        assert xp.array_equal(result, array, equal_nan=True)

        result = xp.asarray([0.0, None, nan], dtype=xp.float32)
        assert xp.get_dtype(result) == xp.float32
        assert list(map(bool, xp.is_null(result))) == [False, True, False]
        assert list(map(bool, xp.is_nan(result))) == [False, False, True]

        scalar = xp.asarray(3)
        assert list(map(int, scalar)) == [3]

    @pytest.mark.parametrize("conversion", ["item", "index", "list"])
    @pytest.mark.parametrize("case", NULLABLE_DATA_TYPES)
    def test_asarray_round_trip(self, case: str, *, conversion: str) -> None:
        r"""Rebuild a typed array from an extracted scalar or list."""
        backend, name, (first, second) = NULLABLE_DATA_TYPES[case]
        xp = BACKENDS_WITH_NULL[backend]
        dtype = xp.get_dtype(name)
        values = [first, second, None]

        match backend:
            case "pyarrow":
                series = pa.array(values, type=dtype)
            case "polars":
                series = pl.Series(values, dtype=dtype)
            case "pandas-numpy" | "pandas-arrow":
                series = pd.Series(values, dtype=dtype)
            case _:
                raise AssertionError(f"Unsupported backend: {backend}")

        match conversion:
            case "list":
                expected = series
                obj = xp.to_list(series)
            case "index":
                expected = series[:1]
                obj = series[0]
            case "item":
                expected = series[:1]
                obj = xp.item(expected)
            case _:
                raise AssertionError(f"Unsupported conversion: {conversion}")

        result = xp.asarray(obj, dtype=dtype)
        assert xp.get_dtype(result) == dtype
        assert xp.array_equal(result, expected, equal_nan=True)


class TestAstype:
    @pytest.mark.parametrize("case", CAST_CASES)
    @pytest.mark.parametrize("backend", BACKENDS)
    def test_astype_cast_safety(self, backend: str, case: str) -> None:
        r"""Check which conversions raise when casting a native array."""
        cast_case = CAST_CASES[case]
        values = _make_cast_reference(cast_case).tolist()
        xp: ArrayAPI_Extension[Any] = BACKENDS[backend]
        array = _make_cast_array(backend, values, source_dtype=cast_case.source_dtype)
        dtype = _get_cast_dtype(backend, cast_case.target_type)

        raises = bool(cast_case.expected & ASTYPE_OPTIONS)
        with _check_cast_rejection(raises, backend=backend):
            xp.astype(array, dtype)

    @pytest.mark.parametrize("case", NULLABLE_FLOAT_FACTORIES)
    def test_nullable_astype(self, case: str) -> None:
        r"""Require a copy and preserve nulls and NaNs when casting nullable floats."""
        array = NULLABLE_FLOAT_FACTORIES[case](NULLABLE_FLOAT_DATA)
        xp = array_namespace(array)
        original_dtype = xp.get_dtype(array)
        for dtype in (original_dtype, xp.float32):
            with pytest.raises(NotImplementedError):
                xp.astype(array, dtype, copy=False)
        with pytest.raises(NotImplementedError):
            xp.astype(array, xp.float32, device="cpu")

        copied = xp.astype(array, original_dtype)
        assert copied is not array
        assert xp.array_equal(copied, array, equal_nan=True)

        result = xp.astype(array, xp.float32, device=None)
        assert xp.get_dtype(result) == xp.float32
        assert list(map(bool, xp.is_null(result))) == [False, True, False]
        assert list(map(bool, xp.is_nan(result))) == [False, False, True]


class TestSafeCast:
    @pytest.mark.parametrize("case", CAST_CASES)
    @pytest.mark.parametrize("backend", BACKENDS)
    def test_safe_cast_same_value(self, backend: str, case: str) -> None:
        r"""Reject value changes and preserve the target dtype for exact casts."""
        cast_case = CAST_CASES[case]
        values = _make_cast_reference(cast_case).tolist()
        xp = BACKENDS[backend]
        array = _make_cast_array(backend, values, source_dtype=cast_case.source_dtype)
        dtype = _get_cast_dtype(backend, cast_case.target_type)

        if cast_case.expected & SAFE_CAST_SAME_VALUE:
            with pytest.raises(UnsafeCastError):
                xp.safe_cast(array, dtype, same_value=True)
        else:
            result = xp.safe_cast(array, dtype, same_value=True)
            assert xp.get_dtype(result) == dtype
            np.testing.assert_equal(xp.to_list(result), values)

    @pytest.mark.parametrize("case", CAST_CASES)
    @pytest.mark.parametrize("backend", BACKENDS)
    def test_safe_cast(self, backend: str, case: str) -> None:
        r"""Reject value changes and preserve the target dtype for exact casts."""
        cast_case = CAST_CASES[case]
        values = _make_cast_reference(cast_case).tolist()
        xp = BACKENDS[backend]
        array = _make_cast_array(backend, values, source_dtype=cast_case.source_dtype)
        dtype = _get_cast_dtype(backend, cast_case.target_type)

        if cast_case.expected & SAFE_CAST:
            with pytest.raises(UnsafeCastError):
                xp.safe_cast(array, dtype, same_value=False)
        else:
            result = xp.safe_cast(array, dtype, same_value=False)
            assert xp.get_dtype(result) == dtype
            if cast_case.target_type != "bool":
                np.testing.assert_allclose(xp.to_list(result), values)

    def test_polars_rejects_timestamp_precision_loss(self) -> None:
        r"""Reject a nanosecond timestamp that rounds down to zero microseconds."""
        array = pl.Series([1], dtype=pl.Datetime("ns"))
        xp = array_namespace(array)
        with pytest.raises(UnsafeCastError):
            xp.safe_cast(array, xp.data_types.timestamp_us)


class TestBroadcastArrays:
    @pytest.mark.parametrize("backend", BACKENDS_WITH_NULL)
    def test_no_arrays(self, backend: str) -> None:
        xp = BACKENDS_WITH_NULL[backend]
        assert xp.broadcast_arrays() == ()

    @pytest.mark.parametrize("size", [0, 1, 3])
    @pytest.mark.parametrize("backend", BACKENDS_WITH_NULL)
    def test_single_array(self, backend: str, size: int) -> None:
        xp = BACKENDS_WITH_NULL[backend]
        array = xp.asarray(range(size), dtype=xp.data_types.int16)

        (result,) = xp.broadcast_arrays(array)

        assert result is array

    @pytest.mark.parametrize("size", [0, 1, 3])
    @pytest.mark.parametrize("backend", ["polars", "pyarrow"])
    def test_asarray_scalars(self, backend: str, size: int) -> None:
        r"""Broadcast a native array, None, and a float after conversion."""
        xp = BACKENDS_WITH_NULL[backend]
        values = [1, 2, 3][:size]
        series = xp.asarray(values, dtype=xp.data_types.int16)
        arrays = tuple(map(xp.asarray, (series, None, 1.5)))

        result = xp.broadcast_arrays(*arrays)
        expected = [values, [None] * size, [1.5] * size]
        actual = [pa.array(a).to_pylist() for a in result]
        assert isinstance(result, tuple)
        assert actual == expected
        for array, expected in zip(result, arrays, strict=True):
            assert xp.get_dtype(array) == xp.get_dtype(expected)

    @pytest.mark.parametrize("size", [1, 3])
    @pytest.mark.parametrize("backend", ["pandas-numpy", "pandas-arrow"])
    def test_pandas_asarray_scalars(self, backend: str, size: int) -> None:
        r"""Align scalar conversions as singleton series with label zero."""
        xp = BACKENDS_WITH_NULL[backend]
        series = xp.asarray(range(1, size + 1), dtype=xp.data_types.int16)
        null = xp.asarray(None)
        scalar = xp.asarray(1.5, dtype=xp.data_types.float64)

        first, missing, aligned = xp.broadcast_arrays(series, null, scalar)

        index = pd.RangeIndex(size)
        expected_null = pd.Series(pd.NA, index=index, dtype=null.dtype)
        expected_scalar = pd.Series(
            [1.5, None, None][:size], index=index, dtype=scalar.dtype
        )
        assert first is series
        pd.testing.assert_series_equal(missing, expected_null)
        pd.testing.assert_series_equal(aligned, expected_scalar)

    @pytest.mark.parametrize("lengths", [(0, 0), (0, 1), (1, 0)])
    @pytest.mark.parametrize("backend", BACKENDS_WITH_NULL)
    def test_broadcast_to_empty(self, backend: str, lengths: tuple[int, int]) -> None:
        r"""Check whether broadcasting to length zero can drop a singleton."""
        xp = BACKENDS_WITH_NULL[backend]
        left_size, right_size = lengths
        left = xp.asarray(range(left_size), dtype=xp.data_types.int16)
        right = xp.asarray(range(right_size), dtype=xp.data_types.float64)

        match backend:
            case "pandas-numpy" | "pandas-arrow" if left_size != right_size:
                with pytest.raises(BroadcastError, match="missing indices"):
                    xp.broadcast_arrays(left, right)
            case _:
                first, second = xp.broadcast_arrays(left, right)

                assert xp.array_equal(first, left[:0])
                assert xp.array_equal(second, right[:0])

    @pytest.mark.parametrize("lengths", [(0, 2), (2, 0)])
    @pytest.mark.parametrize("backend", BACKENDS_WITH_NULL)
    def test_incompatible_empty(self, backend: str, lengths: tuple[int, int]) -> None:
        xp = BACKENDS_WITH_NULL[backend]
        arrays = tuple(xp.asarray(range(size)) for size in lengths)
        with pytest.raises(BroadcastError, match="Cannot broadcast"):
            xp.broadcast_arrays(*arrays)

    @pytest.mark.parametrize("backend", ["polars", "pyarrow"])
    def test_incompatible_lengths(self, backend: str) -> None:
        xp = BACKENDS_WITH_NULL[backend]
        left, right = xp.asarray([1, 2]), xp.asarray([1, 2, 3])
        with pytest.raises(
            BroadcastError, match=r"Cannot broadcast arrays with lengths \[2, 3\]"
        ):
            xp.broadcast_arrays(left, right)

    def test_pandas_broadcast_index_and_names(self) -> None:
        scalar = pd.Series({"a": "x"}, name="scalar")
        anchor = pd.Series({"b": 1, "a": 2, "c": 3}, name="anchor")
        other = pd.Series({"a": 4, "b": 5, "c": 6}, name="other")
        xp = array_namespace(anchor)

        expanded, first, aligned = xp.broadcast_arrays(scalar, anchor, other)
        expected = pd.Series({"b": None, "a": "x", "c": None}, name=scalar.name)
        pd.testing.assert_series_equal(expanded, expected)
        pd.testing.assert_series_equal(first, anchor)
        expected = pd.Series({"b": 5, "a": 4, "c": 6}, name=other.name)
        pd.testing.assert_series_equal(aligned, expected)

    @pytest.mark.parametrize(
        ("dtype", "value"),
        [
            ("Int64", 7),
            ("int64[pyarrow]", 7),
            ("UInt64", 2**63 + 5),
            ("Float64", 7),
            ("float64[pyarrow]", 7),
        ],
    )
    def test_pandas_index_subset(self, dtype: str, value: int) -> None:
        anchor = pd.Series({"a": 0, "b": 1, "c": 2, "d": 3, "e": 4})
        subset = pd.Series({"a": value, "c": value, "e": value}, dtype=dtype)
        expected = pd.Series(
            {"a": value, "b": None, "c": value, "d": None, "e": value},
            dtype=subset.dtype,
        )

        xp = array_namespace(anchor)
        first, aligned = xp.broadcast_arrays(anchor, subset)
        pd.testing.assert_series_equal(first, anchor)
        pd.testing.assert_series_equal(aligned, expected)
        assert aligned.dtype == subset.dtype
        assert xp.is_null(aligned).tolist() == [False, True, False, True, False]

    @pytest.mark.parametrize("dtype", ["int64", "uint64", "bool", "float64"])
    def test_pandas_index_subset_requires_nullable_dtype(self, dtype: str) -> None:
        anchor = pd.Series({"a": 0, "b": 1, "c": 2})
        subset = pd.Series({"a": 1, "c": 0}, dtype=dtype)
        xp = array_namespace(anchor)

        with pytest.raises(DTypeError, match="does not support nulls"):
            xp.broadcast_arrays(anchor, subset)

    @pytest.mark.parametrize("labels", [("z",), ("x", "y", "z"), ("a", "c", "z")])
    def test_pandas_rejects_labels_outside_shared_index(
        self, labels: tuple[str, ...]
    ) -> None:
        anchor = pd.Series({"a": 0, "b": 1, "c": 2, "d": 3, "e": 4})
        other = pd.Series(7, index=list(labels))
        xp = array_namespace(anchor)

        with pytest.raises(BroadcastError, match="missing indices"):
            xp.broadcast_arrays(anchor, other)

    def test_pyarrow_nested_to_empty(self) -> None:
        nested = pa.array([[1, 2]])
        empty = pa.array([], type=pa.int64())
        xp = array_namespace(nested)

        expanded, _ = xp.broadcast_arrays(nested, empty)

        assert expanded.equals(nested[:0])

    def test_pandas(self):
        xp = B.pandas.arrow
        # check if array holds only a subset of records
        target = pd.Index(["a", "b", "c"])
        array = pd.Series({"a": 1, "b": 2}, dtype="int8[pyarrow]")
        expected = array.reindex(target)
        expanded = xp.broadcast_to(array, target)
        assert xp.array_equal(expanded, expected)

        # check if array holds more records than target
        target = pd.Index(["a", "b", "c"])
        array = pd.Series({"a": 1, "b": 2, "c": 3, "d": 4}, dtype="int8[pyarrow]")
        xp = array_namespace(array)
        with pytest.raises(BroadcastError):
            # not allowed, as it would drop records
            xp.broadcast_to(array, target)

        # test ambiguous records
        target = pd.Index(["a", "b", "c"])
        array = pd.Series([1, 2], index=["a", "a"], dtype="int8[pyarrow]")
        xp = array_namespace(array)
        with pytest.raises(BroadcastError):
            xp.broadcast_to(array, target)
        msg = "cannot reindex on an axis with duplicate labels"
        with pytest.raises(ValueError, match=msg):
            array.reindex(target)


class TestBroadcastTo:
    @pytest.mark.parametrize("backend", BACKENDS_WITH_NULL)
    @pytest.mark.parametrize(
        ("values", "size", "expected"),
        [
            ((), 0, ()),
            ((2,), 0, ()),
            ((2,), 3, (2, 2, 2)),
            ((None,), 3, (None, None, None)),
            ((2, 4), 2, (2, 4)),
        ],
    )
    def test_shape(
        self,
        backend: str,
        *,
        values: tuple[int | None, ...],
        size: int,
        expected: tuple[int | None, ...],
    ) -> None:
        xp = BACKENDS_WITH_NULL[backend]
        dtype = xp.data_types.int16
        array = xp.asarray(list(values), dtype=dtype)
        expected_array = xp.asarray(list(expected), dtype=dtype)
        if isinstance(expected_array, pd.Series) and len(values) == 1:
            expected_array = expected_array.set_axis([0] * size)

        result = xp.broadcast_to(array, shape=(size,))

        assert xp.array_equal(result, expected_array)

    @pytest.mark.parametrize("backend", BACKENDS_WITH_NULL)
    @pytest.mark.parametrize(
        ("size", "shape"), [(1, ()), (1, (2, 3)), (1, (-1,)), (0, (2,)), (2, (3,))]
    )
    def test_incompatible_shape(
        self, backend: str, *, size: int, shape: tuple[int, ...]
    ) -> None:
        xp = BACKENDS_WITH_NULL[backend]
        array = xp.asarray(range(size))

        with pytest.raises(BroadcastError):
            xp.broadcast_to(array, shape)

    @pytest.mark.parametrize("backend", BACKENDS_WITH_NULL)
    def test_non_singleton_cannot_broadcast_to_empty(self, backend: str) -> None:
        xp = BACKENDS_WITH_NULL[backend]
        array = xp.asarray([1, 2])

        with pytest.raises(BroadcastError):
            xp.broadcast_to(array, (0,))

    def test_pandas_index(self) -> None:
        series = pd.Series({"a": 1, "c": 2}, name="values", dtype="Int64")
        index = pd.Index(["c", "b", "a"], name="labels")
        expected = pd.Series(
            {"c": 2, "b": None, "a": 1}, dtype=series.dtype, name=series.name
        ).rename_axis(index=index.name)

        xp = array_namespace(series)
        result = xp.broadcast_to(series, shape=index)
        pd.testing.assert_series_equal(result, expected)

    @pytest.mark.parametrize("dtype", ["Int16", "int16[pyarrow]"])
    def test_pandas_singleton_repeats_index(self, dtype: str) -> None:
        series = pd.Series({"a": 7}, name="value", dtype=dtype).rename_axis("row")
        xp = array_namespace(series)
        expected = pd.Series(
            [7, 7, 7],
            index=pd.Index(["a", "a", "a"], name="row"),
            name="value",
            dtype=dtype,
        )

        result = xp.broadcast_to(series, (3,))

        pd.testing.assert_series_equal(result, expected)


class TestClip:
    MISSING_CASES = (
        # x, lower, upper, expected
        (None, None, None, None),
        (None, 0.0, 2.0, None),
        (None, nan, nan, None),
        (nan, None, None, nan),
        (nan, 0.0, 2.0, nan),
        (nan, nan, None, nan),
        (nan, None, nan, nan),
        (1.0, nan, 2.0, nan),
        (1.0, 0.0, nan, nan),
        (1.0, nan, None, nan),
        (1.0, None, nan, nan),
        (1.0, nan, nan, nan),
        (-1.0, None, None, -1.0),
        (-1.0, None, 2.0, -1.0),
        (3.0, None, 2.0, 2.0),
        (-1.0, 0.0, None, 0.0),
        (3.0, 0.0, None, 3.0),
        (-1.0, 0.0, 2.0, 0.0),
        (1.0, 0.0, 2.0, 1.0),
        (3.0, 0.0, 2.0, 2.0),
    )

    @pytest.mark.parametrize("case", ARRAY_FACTORIES)
    def test_clip_bounds(self, case: str) -> None:
        r"""Clip with scalar bounds."""
        array = ARRAY_FACTORIES[case](FLOAT_DATA)[:3]
        xp = array_namespace(array)

        assert xp.array_equal(xp.clip(array), array)
        result = xp.clip(array, 1, max=3)
        assert list(map(float, result)) == [1, 2, 3]

    @pytest.mark.parametrize("case", ["numpy", "torch", "polars", "pyarrow"])
    def test_clip_broadcast_bounds(self, case: str) -> None:
        r"""Broadcast length-one arrays in either role."""
        array = ARRAY_FACTORIES[case](FLOAT_DATA)[:3]
        xp = array_namespace(array)
        expected = xp.clip(array, 1, max=3)
        upper = xp.full_like(array[:1], 3)
        assert xp.array_equal(xp.clip(array, 1, upper), expected)
        assert xp.array_equal(xp.clip(array[:1], min=array), array)
        result = xp.clip(array[:1], 1, max=array[1:])
        assert xp.array_equal(result, xp.full_like(array[1:], 1))
        assert xp.array_equal(xp.clip(array[:0], max=upper), array[:0])

    @pytest.mark.parametrize("case", NULLABLE_FLOAT_FACTORIES)
    def test_clip_missing_operands(self, case: str) -> None:
        r"""Retain input nulls, ignore null bounds, and propagate NaNs."""
        factory = NULLABLE_FLOAT_FACTORIES[case]
        array, lower, upper, expected = (
            factory(pa.array(values, type=pa.float64()))
            for values in zip(*self.MISSING_CASES, strict=True)
        )
        xp = array_namespace(array)
        result = xp.clip(array, lower, upper)
        assert xp.array_equal(result, expected, equal_nan=True)

    @pytest.mark.parametrize("case", NULLABLE_FLOAT_FACTORIES)
    def test_clip_none_bounds_equal_omitted_bounds(self, case: str) -> None:
        factory = NULLABLE_FLOAT_FACTORIES[case]
        array = factory(NULLABLE_FLOAT_DATA)
        xp = array_namespace(array)
        lower = xp.clip(array, None, 1.0)
        upper = xp.clip(array, -1.0, None)
        unbounded = xp.clip(array, None, None)
        assert xp.array_equal(lower, xp.clip(array, max=1.0), equal_nan=True)
        assert xp.array_equal(upper, xp.clip(array, min=-1.0), equal_nan=True)
        assert xp.array_equal(unbounded, xp.clip(array), equal_nan=True)

    @pytest.mark.parametrize("case", ARRAY_FACTORIES)
    def test_clip_propagates_nans(self, case: str) -> None:
        factory = ARRAY_FACTORIES[case]
        array = factory([nan, 0.0, 0.0, 3.0])
        lower = factory([0.0, nan, 0.0, 0.0])
        upper = factory([2.0, 2.0, nan, 2.0])
        xp = array_namespace(array)
        result = xp.clip(array, lower, upper)
        assert xp.array_equal(result, factory([nan, nan, nan, 2.0]), equal_nan=True)

    @pytest.mark.parametrize("dtype", ["float64", "Float64", "float64[pyarrow]"])
    def test_pandas_clip_ignores_null_scalar(self, dtype: str) -> None:
        array = pd.Series([0.0, nan, 3.0], dtype=dtype)
        xp = array_namespace(array)
        lower = xp.clip(array, pd.NA, 2.0)
        upper = xp.clip(array, 1.0, pd.NA)
        assert xp.array_equal(lower, xp.clip(array, max=2.0), equal_nan=True)
        assert xp.array_equal(upper, xp.clip(array, min=1.0), equal_nan=True)

    def test_pandas_clip_ignores_missing_string_bound(self) -> None:
        array = pd.Series(["a", "m", "z"], dtype="str")
        upper = pd.Series([None, "z", "m"], dtype="str")
        xp = array_namespace(array)
        result = xp.clip(array, max=upper)
        expected = pd.Series(["a", "m", "m"], dtype=array.dtype)
        pd.testing.assert_series_equal(result, expected)

    def test_clip_matches_bounds_by_index(self) -> None:
        r"""Match by index and preserve the index and name of the result."""
        s = pd.Series({"a": 1, "b": 9}, name="values", dtype="Int16")
        lower = pd.Series({"b": 3, "a": 5}, dtype="Int16")
        upper = 8
        xp = array_namespace(s)
        expected = pd.Series(
            {"a": 5, "b": 8}, index=s.index, name=s.name, dtype=s.dtype
        )
        actual = xp.clip(s, min=lower, max=upper)
        pd.testing.assert_series_equal(actual, expected)


class TestConcat:
    @pytest.mark.parametrize("case", NULLABLE_FLOAT_FACTORIES)
    def test_concat_preserves_nullable_values(self, case: str) -> None:
        r"""Preserve dtype, nulls, and NaNs when joining arrays in order."""
        array = NULLABLE_FLOAT_FACTORIES[case](NULLABLE_FLOAT_DATA)
        xp = array_namespace(array)
        parts = (array[:1], array[:0], array[1:])
        result = xp.concat(parts)
        assert xp.array_equal(result, array, equal_nan=True)

        for axis in (-1, 1, None):
            with pytest.raises(ValueError, match="axis=0"):
                xp.concat(parts, axis=axis)

    @pytest.mark.parametrize("case", INT_FACTORIES)
    def test_concat_promotes(self, case: str) -> None:
        r"""Promote mixed signed and unsigned integers to their common dtype."""
        array = INT_FACTORIES[case]([0, 1])
        xp = array_namespace(array)
        signed = xp.full_like(array[:1], -1, dtype=xp.int8)
        unsigned = xp.full_like(array[1:2], 255, dtype=xp.uint8)
        result = xp.concat([signed, unsigned], axis=0)
        assert xp.get_dtype(result) == xp.int16

    def test_concat_preserves_index_labels(self) -> None:
        r"""Append series without resetting or aligning their indexes."""
        left = pd.Series({"b": 1}, name="values", dtype="Int16")
        right = pd.Series({"b": 2, "a": pd.NA}, name="values", dtype="Int16")
        expected = pd.Series(
            [1, 2, pd.NA], index=["b", "b", "a"], name="values", dtype="Int16"
        )
        xp = array_namespace(left)

        pd.testing.assert_series_equal(xp.concat([left, right]), expected)


class TestDropMissing:
    STANDARD_ARRAYS = {
        "numpy": np.array([complex(float("nan"), 1), 2 + 3j, complex(1, float("nan"))]),
        "torch": torch.tensor(
            [complex(float("nan"), 1), 2 + 3j, complex(1, float("nan"))]
        ),
    }

    @pytest.mark.parametrize("case", ARRAY_FACTORIES)
    def test_drop_nan_preserves_non_nan_values(self, case: str) -> None:
        array = ARRAY_FACTORIES[case](FLOAT_DATA)
        xp = array_namespace(array)
        expected = xp.concat([array[:3], array[4:]])
        assert xp.array_equal(xp.drop_nan(array), expected)
        assert xp.array_equal(xp.drop_null(array), array, equal_nan=True)

    @pytest.mark.parametrize("case", NULLABLE_FLOAT_FACTORIES)
    def test_drop_distinguishes_nulls_and_nans(self, case: str) -> None:
        array = NULLABLE_FLOAT_FACTORIES[case](NULLABLE_FLOAT_DATA)
        xp = array_namespace(array)

        non_null = xp.drop_null(array)
        assert list(map(bool, xp.is_nan(non_null))) == [False, True]
        assert list(map(bool, xp.is_null(non_null))) == [False, False]

        non_nan = xp.drop_nan(array)
        assert list(map(bool, xp.is_null(non_nan))) == [False, True]
        assert list(map(bool, xp.is_nan(non_nan))) == [False, False]

    @pytest.mark.parametrize("case", STANDARD_ARRAYS)
    def test_drop_complex_nans(self, case: str) -> None:
        array = self.STANDARD_ARRAYS[case]
        xp = array_namespace(array)
        assert xp.array_equal(xp.drop_nan(array), array[1:2])
        assert xp.array_equal(xp.drop_null(array), array, equal_nan=True)

    @pytest.mark.parametrize("case", STANDARD_ARRAYS)
    def test_drop_requires_one_dimension(self, case: str) -> None:
        array = self.STANDARD_ARRAYS[case]
        xp = array_namespace(array)
        for invalid in (array.reshape(1, -1), array[:1].reshape(())):
            with pytest.raises(ValueError, match="one-dimensional"):
                xp.drop_nan(invalid)
            with pytest.raises(ValueError, match="one-dimensional"):
                xp.drop_null(invalid)

    @pytest.mark.parametrize("case", TEMPORAL_ARRAYS)
    def test_drop_nat(self, case: str) -> None:
        array = TEMPORAL_ARRAYS[case]
        xp = array_namespace(array)
        assert xp.array_equal(xp.drop_nan(array), array[1:])
        retained = xp.drop_null(array)
        assert len(retained) == len(array)
        # Native temporal equality considers NaT unequal to itself.
        assert list(map(bool, np.isnat(np.asarray(retained)))) == [True, False]

    def test_drop_nat_in_timezone_aware_series(self) -> None:
        series = pd.Series(
            [pd.NaT, pd.Timestamp("2025-01-01", tz="UTC")],
            dtype="datetime64[ns, UTC]",
        )
        xp = array_namespace(series)

        pd.testing.assert_series_equal(xp.drop_null(series), series)
        pd.testing.assert_series_equal(xp.drop_nan(series), series.iloc[1:])


class TestFullLike:
    INCOMPATIBLE_FILLS = {
        "numpy-integer-nan": ("int8", nan),
        "numpy-boolean-null": ("bool", None),
        "nullable-integer-fraction": ("Int8", 1.5),
        "arrow-integer-fraction": ("int8[pyarrow]", 1.5),
        "arrow-boolean-out-of-range": ("bool[pyarrow]", 2),
    }

    @pytest.mark.parametrize("case", ARRAY_FACTORIES)
    def test_full_like(self, case: str) -> None:
        r"""Fill a native array with a scalar and the requested dtype."""
        array = ARRAY_FACTORIES[case](FLOAT_DATA)
        xp = array_namespace(array)
        assert xp.data_types.int16 == xp.int16
        result = xp.full_like(array, 7, dtype=xp.data_types.int16)
        assert xp.get_dtype(result) == xp.int16
        assert list(map(int, result)) == [7] * len(array)

    @pytest.mark.parametrize("dtype", ["float64[pyarrow]", "Float64"])
    def test_pandas_full_like_nan(self, dtype: str) -> None:
        r"""Preserve an explicit NaN fill in nullable floating-point series."""
        series = pd.Series([1.0, 2.0], dtype=dtype)
        xp = array_namespace(series)
        result = xp.full_like(series, nan)
        assert result.dtype == series.dtype
        assert xp.is_nan(result).to_list() == [True, True]
        assert xp.is_null(result).to_list() == [False, False]

    def test_pandas_full_like_dtype_override(self) -> None:
        r"""Use the input dtype by default and honor an explicit dtype."""
        series = pd.Series({"a": 1, "b": 2}, name="values", dtype="int8")
        xp = array_namespace(series)

        assert xp.full_like(series, 2).dtype == series.dtype
        expected = pd.Series({"a": 1.5, "b": 1.5}, dtype="Float32")
        actual = xp.full_like(series, 1.5, dtype=pd.Float32Dtype())
        pd.testing.assert_series_equal(actual, expected)

    @pytest.mark.parametrize("case", INCOMPATIBLE_FILLS)
    def test_pandas_full_like_rejects_incompatible_fill(self, case: str) -> None:
        r"""Reject an incompatible scalar even when the result would be empty."""
        dtype, value = self.INCOMPATIBLE_FILLS[case]
        series = pd.Series([1], dtype=dtype)
        xp = array_namespace(series)

        with pytest.raises(
            (UnsafeCastError, ValueError, TypeError),
            match=r"(?i)cannot ((safely)? cast|convert|represent)",
        ):
            xp.full_like(series, value)


class TestItem:
    @pytest.mark.parametrize("case", NULLABLE_DATA_TYPES)
    def test_item_asarray_round_trip(self, case: str) -> None:
        r"""Rebuild a singleton array from its extracted scalar."""
        backend, name, (value, _) = NULLABLE_DATA_TYPES[case]
        xp = BACKENDS_WITH_NULL[backend]
        array = xp.asarray([value], dtype=xp.get_dtype(name))
        dtype = xp.get_dtype(array)

        result = xp.asarray(xp.item(array), dtype=dtype)

        assert xp.get_dtype(result) == dtype
        with pytest_xfail(
            "https://github.com/apache/arrow/issues/55996",
            condition=case == "pyarrow-null",
            raises=pa.ArrowNotImplementedError,
            strict=True,
        ):
            assert xp.array_equal(result, array)

    def test_arrow_date_item_asarray_round_trip(self) -> None:
        value = date(2025, 1, 1)
        array = pa.array([value], type=pa.date32())
        xp = array_namespace(array)

        result = xp.asarray(xp.item(array), dtype=array.type)

        assert result.equals(array)

    @pytest.mark.parametrize("case", ARRAY_FACTORIES)
    def test_item_requires_exactly_one_element(self, case: str) -> None:
        array = ARRAY_FACTORIES[case]([7, 8])
        xp = array_namespace(array)
        value = xp.item(array[:1])
        assert type(value) is int
        assert value == 7

        for invalid in (array[:0], array):
            with pytest.raises(ShapeError):
                xp.item(invalid)

    @pytest.mark.parametrize("case", ["numpy", "torch"])
    @pytest.mark.parametrize("data", [7, [[7]]], ids=("zero-dimensional", "matrix"))
    def test_item_accepts_any_rank(
        self, case: str, *, data: int | list[list[int]]
    ) -> None:
        array = np.array(data) if case == "numpy" else torch.tensor(data)
        xp = array_namespace(array)
        assert xp.item(array) == 7

    @pytest.mark.parametrize("case", NULLABLE_FLOAT_FACTORIES)
    def test_item_preserves_native_null(self, case: str) -> None:
        array = NULLABLE_FLOAT_FACTORIES[case](NULLABLE_FLOAT_DATA)[1:2]
        xp = array_namespace(array)
        expected = pd.NA if case in PANDAS_NULLABLE_FLOAT_FACTORIES else None
        assert xp.item(array) is expected


class TestToList:
    RANK_ONE_CASES = {
        "empty": ("int64", []),
        "singleton": ("int64", [7]),
        "signed-integers": ("int64", [7, -3, 0, 2**53 + 1, 7]),
        "floats": ("float64", [2.5, -1.25, 0.0]),
        "booleans": ("bool", [False, True, False]),
    }

    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.parametrize("case", RANK_ONE_CASES)
    def test_rank_one_matches_item(self, backend: str, case: str) -> None:
        r"""Convert rank-one arrays like extracting the item from each singleton."""
        xp = BACKENDS[backend]
        dtype, values = self.RANK_ONE_CASES[case]
        x = xp.asarray(values, dtype=xp.get_dtype(dtype))
        expected = [xp.item(x[i : i + 1]) for i in range(len(x))]

        assert xp.to_list(x) == expected


class TestLikeCreation:
    @pytest.mark.parametrize("case", ARRAY_FACTORIES)
    def test_boolean_creation(self, case: str) -> None:
        r"""Create boolean fills and distinguish input NaNs from nulls."""
        array = ARRAY_FACTORIES[case](FLOAT_DATA)
        xp = array_namespace(array)
        zeros = xp.zeros_like(array, dtype=xp.bool)
        ones = xp.ones_like(array, dtype=xp.bool)
        for result, value in ((zeros, False), (ones, True)):
            assert xp.get_dtype(result) == xp.bool
            assert list(map(bool, result)) == [value] * len(array)
        assert xp.array_equal(xp.is_null(array), zeros)


class TestMissingPredicates:
    _NAN_DATA = pa.array([0.0, float("nan")], type=pa.float64())
    NAN_DATA = {
        "pandas": pd.Series(_NAN_DATA, dtype="float64"),
        "pandas-numpy": PANDAS_NULLABLE_FLOAT_FACTORIES["pandas-numpy"](_NAN_DATA),
        "pandas-arrow": pd.Series(_NAN_DATA, dtype="float64[pyarrow]"),
        "polars": pl.Series(_NAN_DATA, dtype=pl.Float64),
        "pyarrow": pa.array(_NAN_DATA, type=pa.float64()),
        "torch": torch.tensor(_NAN_DATA, dtype=torch.float64),
        "numpy": np.array(_NAN_DATA, dtype=np.float64),
    }

    @pytest.mark.parametrize("case", NULLABLE_FLOAT_FACTORIES)
    def test_nullable_data(self, case: str) -> None:
        r"""Nulls and NaNs have separate equality rules."""
        array = NULLABLE_FLOAT_FACTORIES[case](NULLABLE_FLOAT_DATA)
        xp = array_namespace(array)
        assert list(map(bool, xp.is_null(array))) == [False, True, False]
        assert list(map(bool, xp.is_nan(array))) == [False, False, True]

    @pytest.mark.parametrize("case", NAN_DATA)
    def test_floating_nan(self, case: str) -> None:
        array = self.NAN_DATA[case]
        xp = array_namespace(array)
        assert list(map(bool, xp.is_null(array))) == [False, False]
        assert list(map(bool, xp.is_nan(array))) == [False, True]


class TestNanReductions:
    @pytest.mark.parametrize("case", ["numpy", "torch"])
    @pytest.mark.parametrize("axis", [None, (), 0, -1, (0,), (0, 2)])
    @pytest.mark.parametrize("keepdims", [False, True])
    def test_multidimensional_nan_reductions(
        self, case: str, *, axis: Axis, keepdims: bool
    ) -> None:
        data = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
        data[0] = np.nan
        data[1, 0, 0] = np.nan
        array = torch.from_numpy(data) if case == "torch" else data
        xp = array_namespace(array)
        for name in ("nanmax", "nanmin", "nanmean", "nanstd"):
            op = getattr(xp, name)
            ref = getattr(np, name)
            kwargs = {"correction": 0.5} if name == "nanstd" else {}
            with catch_warnings():
                simplefilter("ignore", RuntimeWarning)
                actual = op(array, axis=axis, keepdims=keepdims, **kwargs)
                expected = ref(data, axis=axis, keepdims=keepdims, **kwargs)
            assert actual.shape == np.shape(expected)
            np.testing.assert_allclose(np.asarray(actual), expected)

    @pytest.mark.parametrize("axis", [None, (), 0, (0,)])
    @pytest.mark.parametrize("case", NULLABLE_FLOAT_FACTORIES)
    def test_nan_reductions(self, case: str, *, axis: Axis) -> None:
        r"""Return native scalars for all supported tabular axes."""
        array = NULLABLE_FLOAT_FACTORIES[case](NULLABLE_REDUCTION_DATA)
        xp = array_namespace(array)
        kwargs = {"axis": axis, "keepdims": False}
        results = (
            (xp.nanmax(array, **kwargs), 8.0),
            (xp.nanmin(array, **kwargs), -6.0),
            (xp.nanmean(array, **kwargs), 1.0),
            (xp.nanstd(array, **kwargs), 5.0),
            (xp.nanstd(array, correction=1, **kwargs), (100 / (4 - 1)) ** 0.5),
            (xp.nanstd(array, correction=0.5, **kwargs), (100 / (4 - 0.5)) ** 0.5),
        )
        for result, expected in results:
            assert isinstance(result, (float, np.floating, pa.Scalar))
            assert float(result) == pytest.approx(expected)

    @pytest.mark.parametrize("case", NULLABLE_FLOAT_FACTORIES)
    def test_nan_reductions_reject_keepdims(self, case: str) -> None:
        array = NULLABLE_FLOAT_FACTORIES[case](NULLABLE_REDUCTION_DATA)
        xp = array_namespace(array)
        for reduce in (xp.nanmax, xp.nanmin, xp.nanmean, xp.nanstd):
            with pytest.raises(ValueError, match="keepdims=False"):
                reduce(array, keepdims=True)

    @pytest.mark.parametrize("axis", [1, -1, (0, 0), (1,), (-1,)])
    @pytest.mark.parametrize("case", NULLABLE_FLOAT_FACTORIES)
    def test_nan_reductions_reject_invalid_axes(self, case: str, *, axis: Axis) -> None:
        array = NULLABLE_FLOAT_FACTORIES[case](NULLABLE_REDUCTION_DATA)
        xp = array_namespace(array)
        for reduce in (xp.nanmax, xp.nanmin, xp.nanmean, xp.nanstd):
            with pytest.raises(ValueError, match="Expected axis"):
                reduce(array, axis=axis)

    @pytest.mark.parametrize("dtype", ["bool", "int64", "int64[pyarrow]"])
    def test_empty_extrema(self, dtype: str) -> None:
        series = pd.Series([], dtype=dtype, name="values")
        xp = array_namespace(series)
        for reduce in (xp.nanmin, xp.nanmax):
            result = reduce(series)
            assert pd.api.types.is_scalar(result)
            assert pd.isna(result)


class TestRemoveOutliers:
    ARRAYS = {
        "numpy": np.array([0.0, 1.0, 2.0, float("nan")], dtype=np.float32),
        "torch": torch.tensor([0.0, 1.0, 2.0, float("nan")], dtype=torch.float32),
    }

    FACTORIES = {
        "pandas": lambda data: pd.Series(data, dtype=pd.ArrowDtype(data.type)),
        "polars": pl.Series,
        "pyarrow": pa.array,
    }
    ORDERED_VALUES = {
        "timestamps": (
            pa.timestamp("ms", tz="UTC"),
            [datetime(2025, 1, day, tzinfo=UTC) for day in (1, 2, 3)],
        ),
        "durations": (pa.duration("ns"), [timedelta(seconds=n) for n in (1, 2, 3)]),
        "strings": (pa.string(), ["a", "m", "z"]),
    }

    @pytest.mark.parametrize("case", NULLABLE_FLOAT_FACTORIES)
    def test_remove_outliers_with_nullable_values(self, case: str) -> None:
        r"""Apply inclusive and exclusive bounds while preserving nulls and NaNs."""
        array = NULLABLE_FLOAT_FACTORIES[case](NULLABLE_REDUCTION_DATA)
        xp = array_namespace(array)
        expected = xp.concat([array[:1], array[3:4], array[5:]])
        expected_masked = xp.concat(
            [
                array[:1],
                xp.full_like(array[1:3], None),
                array[3:4],
                xp.full_like(array[4:5], None),
                array[5:],
            ]
        )

        result = xp.remove_outliers(
            array,
            lower_bound=0,
            upper_bound=2,
            lower_inclusive=True,
            upper_inclusive=False,
        )
        masked = xp.remove_outliers(
            array,
            drop=False,
            lower_bound=0,
            upper_bound=2,
            lower_inclusive=True,
            upper_inclusive=False,
        )
        assert xp.array_equal(result, expected, equal_nan=True)
        assert xp.array_equal(masked, expected_masked, equal_nan=True)

    @pytest.mark.parametrize("case", NULLABLE_FLOAT_FACTORIES)
    def test_remove_outliers_with_one_bound(self, case: str) -> None:
        array = NULLABLE_FLOAT_FACTORIES[case](NULLABLE_REDUCTION_DATA)
        xp = array_namespace(array)
        expected = xp.concat([array[1:4], array[5:]])
        result = xp.remove_outliers(
            array,
            lower_bound=0,
            upper_bound=None,
            lower_inclusive=False,
            upper_inclusive=None,
        )
        assert xp.array_equal(result, expected, equal_nan=True)

    @pytest.mark.parametrize("case", NULLABLE_FLOAT_FACTORIES)
    def test_remove_outliers_validates_bounds(self, case: str) -> None:
        array = NULLABLE_FLOAT_FACTORIES[case](NULLABLE_REDUCTION_DATA)
        xp = array_namespace(array)

        with pytest.raises(ValueError, match="greater than upper bound"):
            xp.remove_outliers(
                array,
                lower_bound=2,
                upper_bound=0,
                lower_inclusive=True,
                upper_inclusive=True,
            )
        with pytest.raises(ValueError, match="upper_inclusive"):
            xp.remove_outliers(
                array,
                lower_bound=None,
                upper_bound=0,
                lower_inclusive=None,
                upper_inclusive=None,
            )

    @pytest.mark.parametrize("case", ARRAYS)
    def test_remove_outliers(self, case: str) -> None:
        array = self.ARRAYS[case]
        xp = array_namespace(array)
        remove = partial(
            xp.remove_outliers,
            lower_bound=0,
            upper_bound=2,
            lower_inclusive=False,
            upper_inclusive=False,
        )
        expected = xp.concat([array[1:2], array[3:]])
        assert xp.array_equal(remove(array), expected, equal_nan=True)
        masked = remove(array, drop=False)
        expected = xp.concat(
            [
                xp.full_like(array[:1], float("nan")),
                array[1:2],
                xp.full_like(array[2:], float("nan")),
            ]
        )
        assert masked.dtype == array.dtype
        assert xp.array_equal(masked, expected, equal_nan=True)

    @pytest.mark.parametrize("case", ARRAYS)
    def test_remove_outliers_requires_one_dimension(self, case: str) -> None:
        array = self.ARRAYS[case]
        xp = array_namespace(array)
        for invalid in (array.reshape(2, 2), array[:1].reshape(())):
            for drop in (True, False):
                with pytest.raises(ValueError, match="one-dimensional"):
                    xp.remove_outliers(
                        invalid,
                        drop=drop,
                        lower_bound=0,
                        upper_bound=None,
                        lower_inclusive=True,
                        upper_inclusive=None,
                    )

    @pytest.mark.parametrize("backend", FACTORIES)
    @pytest.mark.parametrize("case", ORDERED_VALUES)
    def test_remove_outliers_orders_scalar_bounds(
        self, backend: str, case: str
    ) -> None:
        dtype, values = self.ORDERED_VALUES[case]
        factory = self.FACTORIES[backend]
        data = pa.array([*values, None], type=dtype)
        array = factory(data)
        xp = array_namespace(array)
        lower_bound = data[1] if backend == "pyarrow" else values[1]
        upper_bound = data[2] if backend == "pyarrow" else values[2]
        remove = partial(
            xp.remove_outliers,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            lower_inclusive=True,
            upper_inclusive=False,
        )

        assert xp.array_equal(remove(array), xp.concat([array[1:2], array[3:]]))
        expected = factory(pa.array([None, values[1], None, None], type=dtype))
        assert xp.array_equal(remove(array, drop=False), expected)

    def test_remove_outliers_preserves_large_integers_when_masking(self) -> None:
        series = pd.Series(
            {"keep": 2**64 - 1, "outlier": 0}, name="values", dtype="uint64"
        )
        expected = pd.Series(
            {"keep": 2**64 - 1, "outlier": pd.NA}, name=series.name, dtype="UInt64"
        )
        xp = array_namespace(series)

        result = xp.remove_outliers(
            series,
            drop=False,
            lower_bound=1,
            upper_bound=None,
            lower_inclusive=True,
            upper_inclusive=None,
        )
        pd.testing.assert_series_equal(result, expected)


class TestResultType:
    PROMOTION_CASES = {
        "same-dtype": (("int8", "int8"), "int8"),
        "signed-and-unsigned": (("int8", "uint8"), "int16"),
        "wider-integer": (("int8", "int32"), "int32"),
        "integer-and-float": (("int8", "float32"), "float32"),
        "wide-integer-and-float": (("int32", "float32"), "float64"),
        "wider-float": (("float32", "float64"), "float64"),
        "three-operands": (("int8", "uint8", "int32"), "int32"),
    }
    BACKEND_EXPECTATIONS = {("torch", "wide-integer-and-float"): "float32"}

    @pytest.mark.parametrize("case", PROMOTION_CASES)
    @pytest.mark.parametrize("backend", BACKENDS)
    def test_promotion(self, backend: str, case: str) -> None:
        r"""Promote array and dtype operands to the expected common dtype."""
        xp = BACKENDS[backend]
        names, default = self.PROMOTION_CASES[case]
        expected_name = self.BACKEND_EXPECTATIONS.get((backend, case), default)
        expected = getattr(xp.data_types, expected_name)
        dtypes = [getattr(xp.data_types, name) for name in names]
        arrays = [xp.asarray([1], dtype=dtype) for dtype in dtypes]

        assert xp.result_type(*dtypes) == expected
        assert xp.result_type(*arrays) == expected
        assert xp.result_type(arrays[0], *dtypes[1:]) == expected


class TestSplit:
    @pytest.mark.parametrize("case", NULLABLE_FLOAT_FACTORIES)
    def test_split_rejects_other_axes(self, case: str) -> None:
        array = NULLABLE_FLOAT_FACTORIES[case](NULLABLE_FLOAT_DATA)
        xp = array_namespace(array)

        for axis in (-1, 1, None):
            with pytest.raises(ValueError, match="axis=0"):
                xp.split(array, [1], axis=axis)


class TestMaskedReplace:
    @pytest.mark.parametrize("backend", BACKENDS_WITH_NULL)
    def test_null_behavior(self, backend: str) -> None:
        r"""Check every combination of mask, input, and replacement states."""
        xp = BACKENDS[backend]
        dtype = xp.data_types.float64
        nullable = xp.supports_null(dtype)
        conditions = [True, False, None] if nullable else [True, False]
        data = [1.0, nan, None] if nullable else [1.0, nan]
        replacements = [2.0, nan, None] if nullable else [2.0, nan]

        cases = list(product(conditions, data, replacements))
        flags, inputs, fills = zip(*cases, strict=True)
        mask = xp.asarray(flags, dtype=xp.data_types.bool)
        x = xp.asarray(inputs, dtype=dtype)
        values = xp.asarray(fills, dtype=dtype)
        expected = xp.asarray(
            [fill if flag else original for flag, original, fill in cases], dtype=dtype
        )

        result = xp.masked_replace(x, mask, values)
        assert xp.array_equal(result, expected, equal_nan=True)
        expected = xp.asarray(
            [None if flag else original for flag, original, _ in cases], dtype=dtype
        )
        result = xp.masked_replace(x, mask, None)
        assert xp.array_equal(result, expected, equal_nan=True)

    @pytest.mark.parametrize("dtype_name", ["uint8", "uint32", "int64", "float32"])
    @pytest.mark.parametrize("backend", BACKENDS)
    def test_dtype_preservation(self, backend: str, dtype_name: str) -> None:
        r"""Preserve dtype when broadcasting a scalar, a singleton array, or a mask."""
        xp = BACKENDS[backend]
        # Exercise plain NumPy-backed Series alongside the nullable pandas dtypes.
        dtype = (
            np.dtype(dtype_name)
            if backend == "pandas-numpy"
            else xp.get_dtype(dtype_name)
        )
        x = xp.asarray([1, 2, 3], dtype=dtype)
        first = None if backend in BACKENDS_WITH_NULL else False
        mask = xp.asarray([first, True, False], dtype=xp.data_types.bool)
        expected = xp.asarray([1, 9, 3], dtype=dtype)

        try:
            # Backends may reject float argument when x is integer
            result = xp.masked_replace(x, mask, 9.0)
        except TypeError:
            pass
        else:
            assert xp.array_equal(result, expected)
            assert xp.get_dtype(result) == dtype

        # test singleton
        singleton = xp.asarray([9.0], dtype=xp.data_types.float64)
        try:
            # Backends may reject float argument when x is integer
            result = xp.masked_replace(x, mask, singleton)
        except TypeError:
            pass
        else:
            expected = (
                expected
                if backend not in {"pandas-numpy", "pandas-arrow"}
                # The selected row has label 1, which is missing from the singleton.
                else pd.Series([1, pd.NA, 3], index=[0, 1, 2], dtype=dtype)
            )
            assert xp.array_equal(result, expected)
            assert xp.get_dtype(result) == dtype

        mask = xp.asarray([True], dtype=xp.data_types.bool)
        values = xp.asarray([7, 8, 9], dtype=xp.data_types.int64)
        result = xp.masked_replace(x, mask, values)
        expected = xp.asarray([7, 8, 9], dtype=dtype)
        assert xp.array_equal(result, expected)
        assert xp.get_dtype(result) == dtype

        if dtype_name == "uint64":
            result = xp.masked_replace(x, mask, 2**64 - 1)
            expected = xp.asarray([2**64 - 1] * 3, dtype=dtype)
            assert xp.array_equal(result, expected)

    LOSSY_CASTS = {
        "fractional-to-int": ("float64", 1.5, "int32"),
        "negative-to-unsigned": ("int64", -1, "uint64"),
        "unsigned-to-signed": ("uint64", 2**64 - 1, "int64"),
        "integer-overflow": ("int64", 256, "uint8"),
        "nonfinite-to-int": ("float64", -inf, "int64"),
        # "rounded-float": ("float64", 1.1, "float32"),  OK
        # "rounded-integer": ("int64", 2**53 + 1, "float64"),
        # "rounded-complex-component": ("complex128", complex(nan, 1.1), "complex64"),
        "nonbinary-to-bool": ("int64", 2, "bool"),
    }
    XFAIL_CASTS = {
        ("torch", "scalar"): {"fractional-to-int", "nonbinary-to-bool"},
        ("torch", "array"): {
            "fractional-to-int",
            "negative-to-unsigned",
            "unsigned-to-signed",
            "integer-overflow",
            "nonfinite-to-int",
            "nonbinary-to-bool",
        },
        ("pandas-numpy", "array"): {
            "fractional-to-int",
            "negative-to-unsigned",
            "unsigned-to-signed",
            "integer-overflow",
            "nonfinite-to-int",
            "nonbinary-to-bool",
        },
        ("pandas-arrow", "scalar"): {"fractional-to-int", "nonbinary-to-bool"},
        ("pandas-arrow", "array"): {"nonbinary-to-bool"},
        # https://github.com/apache/arrow/issues/36202 tracks scalar truncation.
        ("pyarrow", "scalar"): {"fractional-to-int"},
        ("pyarrow", "array"): {"nonbinary-to-bool"},
    }

    @pytest.mark.parametrize("replacement_form", ["scalar", "array"])
    @pytest.mark.parametrize("case", LOSSY_CASTS)
    @pytest.mark.parametrize("backend", BACKENDS)
    def test_rejects_lossy_casts(
        self, backend: str, case: str, *, replacement_form: str
    ) -> None:
        r"""Reject replacements that would wrap, overflow, round, or truncate."""
        xp: ArrayAPI_Extension[Any] = BACKENDS[backend]
        source, value, target = self.LOSSY_CASTS[case]
        x = xp.asarray(
            [False, False] if target == "bool" else [0, 0],
            dtype=xp.get_dtype(target),
        )
        mask = xp.asarray([True, False], dtype=xp.data_types.bool)
        replacement = (
            xp.asarray([value, value], dtype=xp.get_dtype(source))
            if replacement_form == "array"
            else value
        )
        with (
            pytest_xfail(
                f"{backend} accepts this lossy {replacement_form} replacement",
                condition=case in self.XFAIL_CASTS.get((backend, replacement_form), ()),
                raises=pytest.fail.Exception,
            ),
            pytest.raises(
                (
                    TypeError,
                    RuntimeError,
                    ValueError,
                    OverflowError,
                    pl.exceptions.InvalidOperationError,
                )
            ),
        ):
            xp.masked_replace(x, mask, replacement)


class TestWhere:
    WHERE_ARRAY_FACTORIES = {
        "pandas-numpy-nullable": (
            partial(pd.Series, dtype="boolean"),
            partial(pd.Series, dtype="Float64"),
        ),
        "pandas-arrow-nullable": (
            partial(pd.Series, dtype="bool[pyarrow]"),
            partial(pd.Series, dtype="float64[pyarrow]"),
        ),
        "polars": (
            partial(pl.Series, dtype=pl.Boolean),
            partial(pl.Series, dtype=pl.Float64),
        ),
        "pyarrow": (
            partial(pa.array, type=pa.bool_()),
            partial(pa.array, type=pa.float64()),
        ),
    }

    @pytest.mark.parametrize("case", WHERE_ARRAY_FACTORIES)
    def test_conformance(self, case: str) -> None:
        r"""Select values elementwise and propagate null conditions."""
        make_condition, make_data = self.WHERE_ARRAY_FACTORIES[case]
        condition = make_condition([True, False, None])
        x = make_data([1.0, None, 3.0])
        y = make_data([4.0, 5.0, 6.0])
        xp = array_namespace(condition)

        assert xp.array_equal(xp.where(condition, x, y), make_data([1.0, 5.0, None]))
        assert xp.array_equal(xp.where(condition, y, x), make_data([4.0, None, None]))
        assert xp.array_equal(xp.where(condition, 0.0, y), make_data([0.0, 5.0, None]))
        assert xp.array_equal(xp.where(condition, x, 0.0), make_data([1.0, 0.0, None]))

    @pytest.mark.xfail(reason="convert_dtypes converts float to int", strict=False)
    @pytest.mark.parametrize("case", WHERE_ARRAY_FACTORIES)
    def test_scalar_branches(self, case: str) -> None:
        r"""Broadcast both scalar branches to the condition and propagate its null."""
        make_condition, make_data = self.WHERE_ARRAY_FACTORIES[case]
        cond = make_condition([True, False, None])
        if isinstance(cond, pd.Series):
            cond = cond.set_axis(["a", "b", "c"]).rename("condition")

        xp = array_namespace(cond)
        result = xp.where(cond, 1.0, 2.0)

        if isinstance(cond, pd.Series):
            expected = pd.Series({"a": 1.0, "b": 2.0, "c": np.nan})
            pd.testing.assert_series_equal(result, expected)
        else:
            expected = make_data([1.0, 2.0, None])
            assert xp.array_equal(result, expected)

    def test_pandas_aligns_to_series_branch(self) -> None:
        r"""Propagate missing conditions after alignment and retain branch metadata."""
        cond = pd.Series({"c": True, "d": False, "a": pd.NA}, dtype="boolean")
        yes = pd.Series({"a": 1, "c": 3}, name="value", dtype="Int16")
        no = 7
        expected = pd.Series(
            {"c": 3, "d": 7, "a": pd.NA}, name=yes.name, dtype=yes.dtype
        )
        xp = array_namespace(cond)
        pd.testing.assert_series_equal(xp.where(cond, yes, no), expected)

    def test_pandas_looks_up_singleton_series_by_label(self) -> None:
        cond = pd.Series([True, False, True, False], index=["c", "b", "a", "a"])
        yes = pd.Series({"a": 2**64 - 1}, dtype="uint64")
        no = pd.Series({"b": 5}, dtype="uint64")
        expected = pd.Series(
            [pd.NA, 5, 2**64 - 1, pd.NA], index=cond.index, dtype="uint64[pyarrow]"
        )
        xp = array_namespace(cond)

        result = xp.where(cond, yes, no)

        pd.testing.assert_series_equal(result, expected)

    @pytest.mark.parametrize(
        ("yes_name", "no_name", "out_name"),
        [("value", "value", "value"), ("yes", "no", None), ("yes", None, None)],
    )
    def test_pandas_series_branch_names(
        self, *, yes_name: str, no_name: str | None, out_name: str | None
    ) -> None:
        cond = pd.Series([True, False])
        yes = pd.Series([1, 2], name=yes_name, dtype="int64")
        no = pd.Series([3, 4], name=no_name, dtype="int64")
        xp = array_namespace(cond)

        result = xp.where(cond, yes, no)
        expected = pd.Series([1, 4], name=out_name, dtype="int64[pyarrow]")

        pd.testing.assert_series_equal(result, expected)

    @pytest.mark.parametrize("null", [None, pd.NA])
    def test_pandas_null_scalar_branches(
        self, null: pd.api.typing.NAType | None
    ) -> None:
        cond = pd.Series([True, False, pd.NA], dtype="boolean")
        series = pd.Series([1, 2**64 - 1, 3], name="value", dtype="uint64")
        xp = array_namespace(cond)

        scalar_result = xp.where(cond, null, 7)
        series_result = xp.where(cond, null, series)

        expected_scalar = pd.Series([pd.NA, 7, pd.NA], dtype="int64[pyarrow]")
        expected_series = pd.Series(
            [pd.NA, 2**64 - 1, pd.NA], name="value", dtype="uint64[pyarrow]"
        )
        pd.testing.assert_series_equal(scalar_result, expected_scalar)
        pd.testing.assert_series_equal(series_result, expected_series)

    def test_pandas_preserves_large_integers(self) -> None:
        r"""Represent a null condition without rounding large integer values."""
        condition = pd.Series([True, pd.NA], dtype="bool[pyarrow]")
        x = pd.Series([2**64 - 1, 1], dtype="uint64")
        expected = pd.Series([2**64 - 1, pd.NA], dtype="uint64[pyarrow]")
        xp = array_namespace(x)

        pd.testing.assert_series_equal(xp.where(condition, x, 0), expected)
