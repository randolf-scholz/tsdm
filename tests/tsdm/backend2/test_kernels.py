__all__ = [
    "TestAggregation",
    "TestArrayEqual",
    "TestAsarray",
    "TestAstype",
    "TestBetweenOutside",
    "TestBroadcastArrays",
    "TestBroadcastTo",
    "TestClip",
    "TestCloseness",
    "TestConcat",
    "TestDropMissing",
    "TestEqual",
    "TestExtrema",
    "TestItem",
    "TestMaskedReplace",
    "TestNanReductions",
    "TestNewLikeMethods",
    "TestPredicates",
    "TestResultType",
    "TestSafeCast",
    "TestSplit",
    "TestToList",
    "TestWhere",
]

from datetime import date, datetime, timedelta
from functools import partial
from itertools import compress, product
from math import inf, nan
from operator import not_
from typing import Literal
from warnings import catch_warnings, simplefilter

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pytest
import torch
from pytest_xfail import skipif, xfail

import tsdm.backend2 as B
from tsdm.backend2 import (
    BroadcastError,
    ShapeError,
    UnsafeCastError,
    array_namespace,
)
from tsdm.backend2.dtypes import DTypeError, Kind
from tsdm.types.aliases import Axis

from .fixtures import (
    NULLABLE_FLOAT_SAMPLES,
    SAMPLE_DATA,
    SAMPLES_WITH_NAT,
    Array,
    Backend,
    Dtype,
    DtypeName,
    DTypes,
    get_dtype,
    get_sample,
)
from .fixtures.casting import (
    CAST_FIXTURES_TRUE_NEGATIVES,
    CAST_FIXTURES_TRUE_POSITIVES,
    Casting,
    CastingCase,
)
from .fixtures.reference import (
    make_array,
    py_array_equal,
    py_is_finite,
    py_is_inf,
    py_is_nan,
    py_is_null,
    to_list,
)

CAST_REJECTION_ERRORS = (
    TypeError,
    ValueError,
    OverflowError,
    RuntimeError,
    pl.exceptions.InvalidOperationError,
)


def _numpy_bool_comparison_lossy(
    *_: object, backend: Backend, case: CastingCase, **__: object
) -> bool:
    r"""Check for lossy comparisons between bool and other NumPy-backed pandas dtypes."""
    dtypes = {case.source_dtype, case.target_dtype}
    return backend == Backend.numpy and len(dtypes) == 2 and "bool" in dtypes


def _torch_uint_promotion_unsupported(
    *_: object, backend: Backend, case: CastingCase, **__: object
) -> bool:
    r"""Check whether a cast requires unsupported unsigned promotion in PyTorch."""
    dtypes = {case.source_dtype, case.target_dtype}
    return (
        backend == Backend.torch
        and len(dtypes) == 2
        and bool(dtypes & {"u16", "u32", "u64"})  # u8 OK
        and dtypes.isdisjoint(DTypes.FLOATS)
    )


def _pandas_arrow_bool_cast_unsupported(
    *_: object, backend: Backend, case: CastingCase, **__: object
) -> bool:
    r"""Check for unsupported casts between bool and other Arrow-backed pandas dtypes."""
    dtypes = {case.source_dtype, case.target_dtype}
    return (
        backend == Backend.pandas_pyarrow
        and len(dtypes) == 2
        and "bool" in dtypes
        and "null" not in dtypes
    )


def _arrow_bool_comparison_unsupported(
    *_: object, backend: Backend, case: CastingCase, **__: object
) -> bool:
    r"""Check for unsupported comparisons between bool and other Arrow-backed pandas dtypes."""
    dtypes = {case.source_dtype, case.target_dtype}
    return (
        backend == Backend.pyarrow
        and len(dtypes) == 2
        and "bool" in dtypes
        and "null" not in dtypes
    )


def _arrow_null_comparison_unsupported(
    *_: object, backend: Backend, case: CastingCase, **__: object
) -> bool:
    r"""Check for unsupported comparisons between bool and other Arrow-backed pandas dtypes."""
    dtypes = {case.source_dtype, case.target_dtype}
    return backend == Backend.pyarrow and dtypes == {"null"}


class TestPredicates:
    PREDICATES = ["isfinite", "isinf", "isnan", "isnull"]
    SIGN_DTYPES = [
        (backend, dtype)
        for backend, dtype in SAMPLE_DATA
        if dtype in DTypes.INTEGRAL | DTypes.FLOATING
    ]

    @skipif(lambda *_, dtype, **__: dtype == "string")
    @xfail(
        lambda *_, backend, dtype, predicate, **__: (
            backend in Backend.pandas_pyarrow
            and dtype == "null"
            and predicate in ("isnan", "isnull")
        ),
        reason="https://github.com/pandas-dev/pandas/issues/73094",
    )
    @pytest.mark.parametrize(("backend", "dtype"), SAMPLE_DATA)
    @pytest.mark.parametrize("predicate", PREDICATES)
    def test_samples(self, backend: Backend, dtype: str, predicate: str) -> None:
        r"""Match the Python predicate and return the namespace's boolean dtype."""
        xp = backend.namespace
        values = get_sample(backend, dtype)
        array = make_array(values, backend, dtype=dtype)

        match predicate:
            case "isfinite":
                result = xp.isfinite(array)
                actual = to_list(backend, result)
                expected = py_is_finite(values)
            case "isinf":
                result = xp.isinf(array)
                actual = to_list(backend, result)
                expected = py_is_inf(values)
            case "isnan":
                result = xp.isnan(array)
                actual = to_list(backend, result)
                expected = py_is_nan(values)
            case "isnull":
                result = xp.isnull(array)
                actual = to_list(backend, result)
                expected = py_is_null(values)
            case _:
                raise AssertionError(f"Unknown predicate {predicate!r}.")

        assert actual == expected
        assert xp.get_dtype(result) == xp.bool

    @xfail(
        lambda *_, backend, dtype, **__: (
            backend == Backend.torch and dtype in {"u16", "u32", "u64"}
        ),
        raises=NotImplementedError,
        match="sign_cpu",
        reason="The upstream PyTorch sign kernel lacks these unsigned dtypes.",
    )
    @pytest.mark.parametrize(("backend", "dtype"), SIGN_DTYPES)
    def test_sign(self, backend: Backend, dtype: DtypeName) -> None:
        r"""Check signs, special values, and dtype preservation."""
        xp = backend.namespace
        values: list[int | float | complex | None]
        expected: list[int | float | complex]
        if dtype in DTypes.COMPLEX:
            values = [
                3 + 4j,
                -2j,
                0j,
                complex(-0.0, 0.0),
                complex(0.0, -0.0),
                complex(-0.0, -0.0),
                complex(nan, 1),
                complex(1, nan),
            ]
            complex_nan = complex(nan, nan)
            expected = [0.6 + 0.8j, -1j, 0j, 0j, 0j, 0j, complex_nan, complex_nan]
        elif dtype in DTypes.FLOATS:
            values = [-inf, -2.5, -0.0, 0.0, 2.5, inf, nan]
            expected = [-1, -1, 0, 0, 1, 1, nan]
        elif dtype in DTypes.UINTS:
            values = [0, 2]
            expected = [0, 1]
        else:
            values = [-2, 0, 2]
            expected = [-1, 0, 1]

        if backend in Backend.NULLABLE:
            values.append(None)
        array = make_array(values, backend, dtype=dtype)
        if isinstance(array, pd.Series):
            array.index = pd.Index(range(1, len(array) + 1))
            array.name = "values"

        result = xp.sign(array)

        assert xp.get_dtype(result) == xp.get_dtype(array)
        assert xp.shape(result) == xp.shape(array)
        if isinstance(array, pd.Series):
            assert result.index.equals(array.index)
            assert result.name == array.name
        actual = to_list(backend, result)
        if backend in Backend.NULLABLE:
            *actual, null = actual
            assert null is None
        actual_values = np.asarray(actual)
        expected_values = np.asarray(expected)
        np.testing.assert_allclose(actual_values.real, expected_values.real)
        np.testing.assert_allclose(actual_values.imag, expected_values.imag)

    @pytest.mark.parametrize(("backend", "dtype"), SAMPLES_WITH_NAT)
    def test_temporal_with_nat(self, backend: Backend, dtype: DtypeName) -> None:
        r"""Classify native NaT in datetime and timedelta arrays."""
        values = SAMPLES_WITH_NAT[backend, dtype]
        array = make_array(values, backend, dtype=dtype)
        xp = array_namespace(array)
        result = xp.isnan(array)
        infinite = xp.isinf(array)

        assert xp.to_list(result) == [True, False]
        assert xp.to_list(infinite) == [False, False]
        assert xp.get_dtype(result) == xp.bool

    SCALARS = {"nan": nan, "finite": 2.3, "infinite": inf}

    @pytest.mark.parametrize("case", SCALARS)
    @pytest.mark.parametrize("backend", Backend.IMPORTED)
    @pytest.mark.parametrize("predicate", PREDICATES)
    def test_zero_dimensional_array(
        self, backend: Backend, predicate: str, case: str
    ) -> None:
        r"""Preserve the shape and boolean dtype of a zero-dimensional array."""
        xp = backend.namespace
        value = self.SCALARS[case]
        arg = xp.asarray(value)

        match predicate:
            case "isfinite":
                result = xp.isfinite(arg)
                [expected] = py_is_finite([value])
            case "isinf":
                result = xp.isinf(arg)
                [expected] = py_is_inf([value])
            case "isnan":
                result = xp.isnan(arg)
                [expected] = py_is_nan([value])
            case "isnull":
                result = xp.isnull(arg)
                [expected] = py_is_null([value])
            case _:
                raise AssertionError(f"Unknown predicate {predicate!r}.")

        assert xp.shape(result) == ()
        assert xp.get_dtype(result) == xp.bool
        assert xp.item(result) is expected


class TestCloseness:
    NUMERIC_DTYPES = [
        (backend, dtype)
        for backend, dtype in SAMPLE_DATA
        if dtype in DTypes.NUMERIC
        and (backend != Backend.torch or dtype not in DTypes.UINTS)
    ]
    FLOATING_DTYPES = [
        (backend, dtype) for backend, dtype in SAMPLE_DATA if dtype in DTypes.FLOATING
    ]
    MIXED_WIDE_VALUES = {
        "signed-above-float": ("i64", 2**53 + 1, "f64", float(2**53)),
        "signed-near-minimum": ("i64", -(2**63) + 1, "f64", -float(2**63)),
        "unsigned-below-float": ("u64", 2**64 - 1, "f64", float(2**64)),
        "unsigned-and-signed": ("u64", 2**63, "i64", 2**63 - 1),
    }

    @xfail(
        lambda *_, backend, dtype, **__: backend == Backend.torch and dtype == "bool",
        raises=NotImplementedError,
        match="Subtraction, the `-` operator, with two bool tensors",
    )
    @pytest.mark.parametrize(("backend", "dtype"), NUMERIC_DTYPES)
    def test_isclose(self, backend: Backend, dtype: DtypeName) -> None:
        r"""Use the larger tolerance, with the right operand as the reference."""
        xp = backend.namespace
        if dtype == "bool":
            x = make_array([True, False, True], backend, dtype=dtype)
            y = make_array([True, True, False], backend, dtype=dtype)
            expected = [True, False, False]
            result = xp.isclose(x, y, rtol=0.5, atol=0)
        else:
            x = make_array([2, 4, 8, 7], backend, dtype=dtype)
            y = make_array([0, 8, 4, 4], backend, dtype=dtype)
            expected = [True, True, False, False]
            result = xp.isclose(x, y, rtol=0.5, atol=2)

        assert to_list(backend, result) == expected
        assert xp.get_dtype(result) == xp.bool

    @xfail(
        lambda *_, backend, dtype, **__: backend == Backend.torch and dtype == "bool",
        raises=NotImplementedError,
        match="Subtraction, the `-` operator, with two bool tensors",
    )
    @pytest.mark.parametrize(("backend", "dtype"), NUMERIC_DTYPES)
    def test_allclose(self, backend: Backend, dtype: DtypeName) -> None:
        r"""Reduce a boolean mask to a Python bool, including empty inputs."""
        xp = backend.namespace
        if dtype == "bool":
            x = make_array([True, False], backend, dtype=dtype)
            y = make_array([True, True], backend, dtype=dtype)
            atol = 0
        else:
            x = make_array([4, 8], backend, dtype=dtype)
            y = make_array([5, 6], backend, dtype=dtype)
            atol = 1
        empty = make_array([], backend, dtype=dtype)

        assert xp.allclose(x, y, rtol=0, atol=atol) is False
        assert xp.allclose(x, y, rtol=0, atol=atol + 1) is True
        assert xp.allclose(empty, empty, rtol=0, atol=0) is True

    @pytest.mark.parametrize("dtype", sorted(DTypes.UINTS))
    @pytest.mark.parametrize("kernel", ["isclose", "allclose"])
    def test_torch_rejects_unsigned(self, dtype: DtypeName, kernel: str) -> None:
        r"""Reject an unsigned tensor in either operand, even with a float partner."""
        xp = Backend.torch.namespace
        compare = getattr(xp, kernel)
        unsigned = make_array([0], Backend.torch, dtype=dtype)
        floating = torch.tensor([0.0])

        with pytest.raises(DTypeError, match="does not support unsigned integers"):
            compare(unsigned, floating, rtol=0, atol=0)
        with pytest.raises(DTypeError, match="does not support unsigned integers"):
            compare(floating, unsigned, rtol=0, atol=0)
        with pytest.raises(DTypeError, match="does not support unsigned integers"):
            compare(unsigned, unsigned, rtol=0, atol=0)

    @pytest.mark.parametrize(("backend", "dtype"), FLOATING_DTYPES)
    @pytest.mark.parametrize("equal_nan", [False, True])
    def test_nonfinite(
        self, backend: Backend, dtype: DtypeName, *, equal_nan: bool
    ) -> None:
        r"""Compare infinities and NaNs, and propagate stored nulls in `isclose`."""
        xp = backend.namespace
        x_values: list[float | None] = [inf, -inf, inf, nan, 1, nan]
        y_values: list[float | None] = [inf, -inf, -inf, nan, nan, inf]
        expected: list[bool | None] = [True, True, False, equal_nan, False, False]
        if backend in Backend.NULLABLE:
            x_values += [None, None, nan, None, 1]
            y_values += [None, nan, None, 1, None]
            expected += [None, None, None, None, None]
        x = make_array(x_values, backend, dtype=dtype)
        y = make_array(y_values, backend, dtype=dtype)
        result = xp.isclose(x, y, rtol=2, atol=10, equal_nan=equal_nan)
        assert to_list(backend, result) == expected

        matches = make_array([inf, -inf, nan], backend, dtype=dtype)
        actual = xp.allclose(matches, matches, rtol=0, atol=0, equal_nan=equal_nan)
        assert actual is equal_nan

    @pytest.mark.parametrize(
        "backend", [backend for backend in Backend if backend != Backend.torch]
    )
    def test_wide_integer_precision(self, backend: Backend) -> None:
        r"""Keep adjacent integers distinct near the unsigned 64-bit limit."""
        xp = backend.namespace
        x = make_array([2**64 - 2, 2**64 - 4], backend, dtype="u64")
        y = make_array([2**64 - 1, 2**64 - 1], backend, dtype="u64")

        result = xp.isclose(x, y, rtol=0, atol=1)
        assert to_list(backend, result) == [True, False]
        assert xp.allclose(x, y, rtol=0, atol=0) is False
        assert xp.allclose(x, y, rtol=0, atol=3) is True

    @pytest.mark.parametrize("dtype", [pl.Int128, pl.UInt128])
    def test_polars_wide_integer_precision(self, dtype: pl.DataType) -> None:
        r"""Preserve adjacent 128-bit integers even when nulls are present."""
        x = pl.Series([None, 2**100, 2**100 + 1], dtype=dtype)
        y = pl.Series([None, 2**100, 2**100], dtype=dtype)
        xp = Backend.polars.namespace

        result = xp.isclose(x, y, rtol=0, atol=0)
        assert to_list(Backend.polars, result) == [True, True, False]
        assert xp.allclose(x, y, rtol=0, atol=1) is True

    @pytest.mark.parametrize(
        ("backend", "case"),
        [
            (backend, case)
            for case, (x_dtype, _, y_dtype, _) in MIXED_WIDE_VALUES.items()
            for backend in Backend
            if backend != Backend.torch
            or (x_dtype not in DTypes.UINTS and y_dtype not in DTypes.UINTS)
        ],
    )
    def test_mixed_dtypes(self, backend: Backend, case: str) -> None:
        r"""Compare neighboring wide values of different dtypes."""
        xp = backend.namespace
        x_dtype, value, y_dtype, reference = self.MIXED_WIDE_VALUES[case]
        x = make_array([value], backend, dtype=x_dtype)
        y = make_array([reference], backend, dtype=y_dtype)

        result = xp.isclose(x, y, rtol=0, atol=0)
        # PyTorch's native integer-to-float promotion rounds away the difference.
        expected = [backend == Backend.torch]
        assert to_list(backend, result) == expected
        assert xp.allclose(x, y, rtol=0, atol=1) is True
        assert xp.allclose(y, x, rtol=0, atol=1) is True

    @pytest.mark.parametrize("backend", Backend)
    def test_overflow(self, backend: Backend) -> None:
        r"""Compare finite values even when subtraction exceeds float64 range."""
        xp = backend.namespace
        x = make_array([1.5e308, 1.5e308], backend, dtype="f64")
        y = make_array([-1e308, -1.5e308], backend, dtype="f64")

        result = xp.isclose(x, y, rtol=2, atol=0)
        assert to_list(backend, result) == [False, True]
        assert xp.allclose(x, y, rtol=2.5, atol=0) is True

    @pytest.mark.parametrize("backend", Backend)
    def test_broadcast(self, backend: Backend) -> None:
        r"""Use positional singleton broadcasting or pandas label alignment."""
        x = make_array([4, 7], backend, dtype="i16")
        y = make_array([4], backend, dtype="i16")
        xp = array_namespace(x)

        if backend == Backend.pandas_numpy:
            with pytest.raises(DTypeError, match="dtype does not support nulls"):
                xp.isclose(x, y, rtol=0, atol=3)
            return

        result = xp.isclose(x, y, rtol=0, atol=3)

        if backend in Backend.PANDAS:
            assert result.index.equals(x.index)
            assert to_list(backend, result) == [True, None]
            assert xp.allclose(x, y, rtol=0, atol=3) is False
        else:
            assert to_list(backend, result) == [True, True]
            assert xp.allclose(x, y, rtol=0, atol=3) is True

    def test_plain_pandas_float(self) -> None:
        r"""Treat missing values in a plain float series as NaNs."""
        x = pd.Series([nan, 1.0], dtype="float64")
        xp = array_namespace(x)
        result = xp.isclose(x, x, rtol=0, atol=0)

        assert result.to_list() == [False, True]
        assert xp.allclose(x, x, rtol=0, atol=0, equal_nan=True) is True

    def test_torch_isclose_on_meta_device(self) -> None:
        r"""Broadcast wide tensors even when their storage cannot be read."""
        x = torch.empty((2, 1), dtype=torch.int64, device="meta")
        y = torch.empty((1, 3), dtype=torch.float64, device="meta")
        xp = array_namespace(x)
        result = xp.isclose(x, y, rtol=0.1, atol=2)

        assert result.device == x.device
        assert result.shape == (2, 3)
        assert result.dtype == torch.bool

    @pytest.mark.parametrize("backend", Backend.IMPORTED)
    def test_complex_magnitude(self, backend: Backend) -> None:
        r"""Use complex magnitudes for the distance and relative tolerance."""
        xp = backend.namespace
        x = xp.asarray([[0j], [3j]], dtype=xp.c128)
        y = xp.asarray([3 + 4j, 0j], dtype=xp.c128)
        result = xp.isclose(x, y, rtol=1, atol=2)

        assert xp.to_list(result) == [[True, True], [True, False]]
        assert xp.allclose(x, y, rtol=1, atol=2) is False
        assert xp.allclose(x, y, rtol=1, atol=3) is True


class TestResultType:
    PROMOTION_CASES = {
        "same-dtype": (("i8", "i8"), "i8"),
        "signed-and-unsigned": (("i8", "u8"), "i16"),
        "wider-integer": (("i8", "i32"), "i32"),
        "integer-and-float": (("i8", "f32"), "f32"),
        "wide-integer-and-float": (("i32", "f32"), "f64"),
        "wider-float": (("f32", "f64"), "f64"),
        "three-operands": (("i8", "u8", "i32"), "i32"),
    }
    BACKEND_EXPECTATIONS = {(Backend.torch, "wide-integer-and-float"): "f32"}
    ARROW_BOOLEAN_CASES = {
        "boolean-and-null": ((pa.bool_(), pa.null()), pa.bool_()),
        "boolean-and-signed": ((pa.bool_(), pa.int8()), pa.int8()),
        "unsigned-and-boolean": ((pa.uint8(), pa.bool_()), pa.uint8()),
        "boolean-and-float": ((pa.bool_(), pa.float32()), pa.float32()),
        "boolean-and-mixed-integers": (
            (pa.bool_(), pa.int8(), pa.uint8(), pa.null()),
            pa.int16(),
        ),
    }
    PANDAS_BOOLEAN_CASES = {
        "nullable-signed": (("boolean", "Int8"), "Int8"),
        "numpy-complex": (("boolean", "complex64"), "complex64"),
        "nullable-unsigned": (("UInt8", "boolean"), "UInt8"),
        "arrow-unsigned": (("bool[pyarrow]", "uint8[pyarrow]"), "uint8[pyarrow]"),
        "arrow-float": (("bool[pyarrow]", "float32[pyarrow]"), "float32[pyarrow]"),
        "arrow-mixed-integers": (
            ("bool[pyarrow]", "int8[pyarrow]", "uint8[pyarrow]", "null[pyarrow]"),
            "int16[pyarrow]",
        ),
        "arrow-boolean-and-null": (("bool[pyarrow]", "null[pyarrow]"), "bool[pyarrow]"),
    }

    @pytest.mark.parametrize("case", PROMOTION_CASES)
    @pytest.mark.parametrize("backend", Backend)
    def test_promotion(self, backend: Backend, case: str) -> None:
        r"""Promote array and dtype operands to the expected common dtype."""
        xp = backend.namespace
        names, default = self.PROMOTION_CASES[case]
        expected_name = self.BACKEND_EXPECTATIONS.get((backend, case), default)
        expected = xp.DataTypes[expected_name]
        dtypes = [xp.DataTypes[name] for name in names]
        samples = [get_sample(backend, name) for name in names]
        arrays = [
            make_array(values, backend, dtype=name)
            for name, values in zip(names, samples, strict=True)
        ]

        assert xp.result_type is xp.DataTypes.result_type
        assert xp.result_type(*dtypes) == expected
        assert xp.result_type(*arrays) == expected
        assert xp.result_type(arrays[0], *dtypes[1:]) == expected

    @pytest.mark.parametrize("case", ARROW_BOOLEAN_CASES)
    def test_arrow_boolean_promotion(self, case: str) -> None:
        r"""Preserve the common numeric dtype when Arrow booleans are present."""
        xp = Backend.pyarrow.namespace
        dtypes, expected = self.ARROW_BOOLEAN_CASES[case]
        assert xp.result_type(*dtypes) == expected

    @pytest.mark.parametrize("case", PANDAS_BOOLEAN_CASES)
    def test_pandas_boolean_promotion(self, case: str) -> None:
        r"""Promote booleans while preserving the common numeric dtype and nullability."""
        xp = Backend.pandas_numpy_nullable.namespace
        names, expected_name = self.PANDAS_BOOLEAN_CASES[case]
        dtypes = [pd.api.types.pandas_dtype(name) for name in names]
        expected = pd.api.types.pandas_dtype(expected_name)
        array = pd.Series(dtype=dtypes[0])

        assert xp.result_type(*dtypes) == expected
        assert xp.result_type(array, *dtypes[1:]) == expected

    def test_pandas_rejects_mixed_dtype_catalogs(self) -> None:
        r"""Reject mixes of NumPy-backed and Arrow-backed pandas operands."""
        numpy = Backend.pandas_numpy_nullable.namespace
        arrow = Backend.pandas_pyarrow.namespace
        array = pd.Series([1], dtype=arrow.DataTypes.int8)

        with pytest.raises(DTypeError, match="Cannot mix pandas dtype catalogs"):
            numpy.result_type(numpy.DataTypes.int8, array)
        with pytest.raises(DTypeError, match="Cannot mix pandas dtype catalogs"):
            arrow.result_type(array, arrow.DataTypes.uint8, numpy.DataTypes.bool)


class TestAstype:
    @pytest.mark.parametrize("source_dtype", ["float64[pyarrow]", "Float64"])
    @pytest.mark.parametrize(
        ("reference_dtype", "expected_dtype"),
        [("float64[pyarrow]", "float32[pyarrow]"), ("Float64", "Float32")],
    )
    def test_pandas_astype_alias(
        self, source_dtype: str, reference_dtype: str, expected_dtype: str
    ) -> None:
        r"""Resolve the alias in the namespace selected by the reference Series."""
        reference = pd.Series(dtype=reference_dtype)
        source = pd.Series([1.25, None], dtype=source_dtype, index=["a", "b"], name="x")
        xp = array_namespace(reference)

        result = xp.astype(source, "f32")

        expected = pd.Series(
            [1.25, None], dtype=expected_dtype, index=source.index, name="x"
        )
        pd.testing.assert_series_equal(result, expected)

    @pytest.mark.parametrize(("backend", "case"), CAST_FIXTURES_TRUE_POSITIVES, ids=str)
    def test_astype_unsafe_cases(self, backend: Backend, case: CastingCase) -> None:
        r"""Check which conversions raise when casting a native array."""
        xp = backend.namespace
        array = make_array(case.source_values, backend, dtype=case.source_dtype)
        target_dtype = get_dtype(backend, case.target_dtype)

        if case.rule in Casting.ASARRAY_OPTIONS:
            with pytest.raises(CAST_REJECTION_ERRORS):
                xp.astype(array, target_dtype)
        else:
            result = xp.astype(array, target_dtype)
            assert xp.get_dtype(result) == target_dtype

    @pytest.mark.parametrize(("backend", "case"), CAST_FIXTURES_TRUE_NEGATIVES, ids=str)
    def test_astype_cast_true_negatives(
        self, backend: Backend, case: CastingCase
    ) -> None:
        r"""Check which conversions raise when casting a native array."""
        xp = backend.namespace
        array = make_array(case.source_values, backend, dtype=case.source_dtype)
        target_dtype = get_dtype(backend, case.target_dtype)

        result = xp.astype(array, target_dtype)
        assert xp.get_dtype(result) == target_dtype

    def test_arrow_cast_preserves_series_metadata(self) -> None:
        r"""Apply Arrow overflow behavior to a Series built from multiple chunks."""
        values = pa.chunked_array([[128, None], [256]], type=pa.int32())
        index = pd.Index(["b", "a", "c"], name="row")
        series = pd.Series(
            values, dtype=pd.ArrowDtype(pa.int32()), index=index, name="x"
        )
        series.attrs["units"] = ["count"]
        series.flags.allows_duplicate_labels = False
        xp = array_namespace(series)
        target = pd.ArrowDtype(pa.int8())

        result = xp.astype(series, target)

        expected = pd.Series([-128, pd.NA, 0], dtype=target, index=index, name="x")
        expected.flags.allows_duplicate_labels = False
        pd.testing.assert_series_equal(result, expected)
        assert result.attrs == series.attrs
        assert result.attrs["units"] is not series.attrs["units"]

    @pytest.mark.parametrize("backend", Backend.NULLABLE)
    def test_nullable_astype(self, backend: Backend) -> None:
        r"""Require a copy and preserve nulls and NaNs when casting nullable floats."""
        values = get_sample(backend, "f64")
        array = make_array(values, backend, dtype="f64")
        xp = array_namespace(array)
        original_dtype = xp.get_dtype(array)
        for dtype in (original_dtype, xp.get_dtype("f32")):
            with pytest.raises(NotImplementedError):
                xp.astype(array, dtype, copy=False)
        with pytest.raises(NotImplementedError):
            xp.astype(array, xp.get_dtype("f32"), device="cpu")

        copied = xp.astype(array, original_dtype)
        assert copied is not array
        assert xp.array_equal(copied, array, equal_nan=True)

        result = xp.astype(array, xp.get_dtype("f32"), device=None)
        assert xp.get_dtype(result) == xp.get_dtype("f32")
        expected_null = py_is_null(values)
        expected_nan = py_is_nan(values)
        assert list(map(bool, xp.isnull(result))) == expected_null
        assert to_list(backend, xp.isnan(result)) == expected_nan


class TestSafeCast:
    @xfail(
        _numpy_bool_comparison_lossy,
        raises=pytest.fail.Exception,
        reason="https://github.com/numpy/numpy/issues/33608",
    )
    @xfail(
        _torch_uint_promotion_unsupported,
        raises=RuntimeError,
        match="Promotion for uint16, uint32, uint64 types is not supported",
    )
    @xfail(
        _arrow_bool_comparison_unsupported,
        raises=NotImplementedError,
        reason="https://github.com/apache/arrow/issues/56160",
    )
    @pytest.mark.parametrize(("backend", "case"), CAST_FIXTURES_TRUE_POSITIVES, ids=str)
    def test_rejects_value_changes(self, backend: Backend, case: CastingCase) -> None:
        r"""Reject casts that change values."""
        assert case.rule in Casting.SAFE_CAST_OPTIONS

        xp = backend.namespace
        array = make_array(case.source_values, backend, dtype=case.source_dtype)
        dtype = get_dtype(backend, case.target_dtype)

        with pytest.raises(UnsafeCastError):
            xp.safe_cast(array, dtype)

    @xfail(
        _torch_uint_promotion_unsupported,
        raises=RuntimeError,
        match="Promotion for uint16, uint32, uint64 types is not supported",
    )
    @xfail(
        _pandas_arrow_bool_cast_unsupported,
        raises=UnsafeCastError,
        reason="https://github.com/pandas-dev/pandas/issues/72964",
    )
    @xfail(
        _arrow_bool_comparison_unsupported,
        raises=NotImplementedError,
        reason="https://github.com/apache/arrow/issues/56160",
    )
    @xfail(
        _arrow_null_comparison_unsupported,
        raises=NotImplementedError,
        reason="https://github.com/apache/arrow/issues/55996",
    )
    @pytest.mark.parametrize(("backend", "case"), CAST_FIXTURES_TRUE_NEGATIVES, ids=str)
    def test_preserves_values(self, backend: Backend, case: CastingCase) -> None:
        r"""Preserve values and return the requested dtype for exact casts."""
        assert case.rule is None
        xp = backend.namespace
        array = make_array(case.source_values, backend, dtype=case.source_dtype)
        target_dtype = get_dtype(backend, case.target_dtype)
        expected = make_array(case.expected_values, backend, dtype=case.target_dtype)

        result = xp.safe_cast(array, target_dtype)
        assert xp.get_dtype(result) == target_dtype
        assert py_array_equal(to_list(backend, result), to_list(backend, expected))

    def test_polars_rejects_timestamp_precision_loss(self) -> None:
        r"""Reject a nanosecond timestamp that rounds down to zero microseconds."""
        array = pl.Series([1], dtype=pl.Datetime("ns"))
        xp = array_namespace(array)
        with pytest.raises(UnsafeCastError):
            xp.safe_cast(array, xp.timestamp_us)

    def test_polars_rejects_round_trip_overflow(self) -> None:
        r"""Reject an Int64 value that rounds outside the Int64 range in Float64."""
        array = pl.Series([2**63 - 1], dtype=pl.Int64)
        xp = array_namespace(array)
        with pytest.raises(UnsafeCastError):
            xp.safe_cast(array, xp.get_dtype("f64"))


class TestArrayEqual:
    FLOAT_PAIRS = [
        (None, None, True),
        (None, inf, False),
        (None, nan, False),
        (None, 1.0, False),
        (nan, nan, "equal_nan"),
        (nan, inf, False),
        (nan, 1.0, False),
        (inf, inf, True),
        (inf, -inf, False),
        (inf, 1.0, False),
        (1.0, 1.0, True),
        (1.0, 2.0, False),
    ]
    LOSSY_PAIRS = {
        "int-to-float-rounding": (2**53 + 1, float(2**53 + 1)),
        "float-to-int-truncation": (2, 2.5),
    }

    @pytest.mark.parametrize("equal_nan", [False, True], ids=lambda x: f"equal_nan={x}")
    @pytest.mark.parametrize(("x", "y", "expected"), FLOAT_PAIRS, ids=str)
    @pytest.mark.parametrize("backend", Backend)
    def test_value_pairs(
        self,
        backend: Backend,
        *,
        x: float | None,
        y: float | None,
        expected: bool | Literal["equal_nan"],
        equal_nan: bool,
    ) -> None:
        nullable = backend in Backend.NULLABLE
        if not nullable and (x is None or y is None):
            pytest.skip(f"{backend} does not support nulls.")

        xp = backend.namespace
        left = make_array([0.0, x], backend, dtype="f64")
        right = make_array([0.0, y], backend, dtype="f64")

        expected_result = equal_nan if expected == "equal_nan" else expected
        assert xp.array_equal(left, right, equal_nan=equal_nan) is expected_result
        assert xp.array_equal(right, left, equal_nan=equal_nan) is expected_result

    @pytest.mark.parametrize("backend", Backend)
    def test_different_shapes(self, backend: Backend) -> None:
        xp = backend.namespace
        # Both signed zeros compare equal if the singleton is broadcast.
        array = make_array([0.0, -0.0], backend, dtype="f64")
        assert not xp.array_equal(array, array[:1])

    @pytest.mark.parametrize("backend", Backend)
    def test_equal_values_across_dtypes(self, backend: Backend) -> None:
        xp = backend.namespace
        integers = make_array([2], backend, dtype="i64")
        floats = make_array([2.0], backend, dtype="f64")
        assert xp.array_equal(integers, floats)
        assert xp.array_equal(floats, integers)

    @pytest.mark.parametrize("backend", Backend)
    def test_equal_signed_and_unsigned_integers_beyond_float_precision(
        self, backend: Backend
    ) -> None:
        r"""Compare equal integers that a float64 common dtype would round."""
        xp = backend.namespace
        value = 2**53 + 1
        unsigned = make_array([value], backend, dtype="u64")
        signed = make_array([value], backend, dtype="i64")

        assert xp.array_equal(unsigned, signed)

    @xfail(
        _torch_uint_promotion_unsupported,
        raises=RuntimeError,
        match="Promotion for uint16, uint32, uint64 types is not supported",
    )
    @xfail(
        _arrow_bool_comparison_unsupported,
        raises=NotImplementedError,
        reason="https://github.com/apache/arrow/issues/56160",
    )
    @pytest.mark.parametrize(("backend", "case"), CAST_FIXTURES_TRUE_POSITIVES, ids=str)
    def test_array_equal_with_unsafe_conversion(
        self, backend: Backend, case: CastingCase
    ) -> None:
        r"""Compare values in both dtypes of an exact conversion."""
        xp = backend.namespace

        source = make_array(case.source_values, backend, dtype=case.source_dtype)
        target = make_array(case.expected_values, backend, dtype=case.target_dtype)

        assert not xp.array_equal(source, target, equal_nan=True)
        assert not xp.array_equal(target, source, equal_nan=True)

    @xfail(
        _torch_uint_promotion_unsupported,
        raises=RuntimeError,
        match="Promotion for uint16, uint32, uint64 types is not supported",
    )
    @xfail(
        _pandas_arrow_bool_cast_unsupported,
        raises=AssertionError,
        reason="https://github.com/pandas-dev/pandas/issues/72964",
    )
    @xfail(
        _arrow_bool_comparison_unsupported,
        raises=NotImplementedError,
        reason="https://github.com/apache/arrow/issues/56160",
    )
    @xfail(
        _arrow_null_comparison_unsupported,
        raises=NotImplementedError,
        reason="https://github.com/apache/arrow/issues/5599",
    )
    @pytest.mark.parametrize(("backend", "case"), CAST_FIXTURES_TRUE_NEGATIVES, ids=str)
    def test_array_equal_with_safe_conversion(
        self, backend: Backend, case: CastingCase
    ) -> None:
        r"""Compare values in both dtypes of an exact conversion."""
        xp = backend.namespace

        source = make_array(case.source_values, backend, dtype=case.source_dtype)
        target = make_array(case.expected_values, backend, dtype=case.target_dtype)

        assert xp.array_equal(source, target, equal_nan=True)
        assert xp.array_equal(target, source, equal_nan=True)

    @pytest.mark.parametrize("case", LOSSY_PAIRS)
    @pytest.mark.parametrize("backend", Backend)
    def test_unequal_values_across_dtypes(self, backend: Backend, case: str) -> None:
        integer, floating = self.LOSSY_PAIRS[case]
        xp = backend.namespace
        integers = make_array([integer], backend, dtype="i64")
        floats = make_array([floating], backend, dtype="f64")
        assert not xp.array_equal(integers, floats)
        assert not xp.array_equal(floats, integers)

    @pytest.mark.parametrize("backend", Backend.PANDAS)
    def test_pandas_index_labels(self, backend: Backend) -> None:
        xp = backend.namespace
        array = make_array([0.0, 1.0], backend, dtype="f64").set_axis(["a", "a"])
        renamed = array.rename("values")
        relabeled = array.set_axis(["a", "b"])
        assert xp.array_equal(array, renamed)
        assert not xp.array_equal(array, relabeled)

    @pytest.mark.parametrize(("backend", "dtype"), SAMPLES_WITH_NAT)
    def test_array_equal_nat(self, backend: Backend, dtype: DtypeName) -> None:
        values = SAMPLES_WITH_NAT[backend, dtype]
        array = make_array(values, backend, dtype=dtype)
        xp = array_namespace(array)
        copied = array.copy()
        assert not xp.array_equal(array, copied)
        assert xp.array_equal(array, copied, equal_nan=True)
        assert not xp.array_equal(array[:1], array[1:], equal_nan=True)


class TestEqual:
    r"""Test the element-wise kernels `equal` and `not_equal`."""

    X = [1.0, 1.0, inf, inf, nan, nan]
    Y = [1.0, 2.0, inf, -inf, nan, 1.0]
    NUMERIC_DTYPES = [
        (backend, dtype) for backend, dtype in SAMPLE_DATA if dtype in DTypes.NUMERIC
    ]
    FLOATING_DTYPES = [
        (backend, dtype) for backend, dtype in SAMPLE_DATA if dtype in DTypes.FLOATING
    ]

    @pytest.mark.parametrize(("backend", "dtype"), NUMERIC_DTYPES)
    def test_regular_values(self, backend: Backend, dtype: DtypeName) -> None:
        r"""Return boolean masks for every numeric dtype."""
        xp = backend.namespace
        kind = bool if dtype == "bool" else int
        x = make_array([kind(0), kind(1), kind(1)], backend, dtype=dtype)
        y = make_array([kind(0), kind(1), kind(0)], backend, dtype=dtype)

        equal, not_equal = xp.equal(x, y), xp.not_equal(x, y)

        assert to_list(backend, equal) == [True, True, False]
        assert to_list(backend, not_equal) == [False, False, True]
        assert xp.get_dtype(equal) == xp.bool
        assert xp.get_dtype(not_equal) == xp.bool

    @pytest.mark.parametrize("equal_nan", [False, True])
    @pytest.mark.parametrize(("backend", "dtype"), FLOATING_DTYPES)
    def test_nans(self, backend: Backend, dtype: DtypeName, *, equal_nan: bool) -> None:
        r"""Match NaNs only on request, independently of operand order."""
        xp = backend.namespace
        left = make_array(self.X, backend, dtype=dtype)
        right = make_array(self.Y, backend, dtype=dtype)
        expected = [True, False, True, False, equal_nan, False]

        for x, y in ((left, right), (right, left)):
            equal = xp.equal(x, y, equal_nan=equal_nan)
            not_equal = xp.not_equal(x, y, equal_nan=equal_nan)
            assert to_list(backend, equal) == expected
            assert to_list(backend, not_equal) == [not value for value in expected]

    @pytest.mark.parametrize("equal_nan", [False, True])
    @pytest.mark.parametrize("backend", Backend.NULLABLE)
    def test_nulls(self, backend: Backend, *, equal_nan: bool) -> None:
        r"""Return null if either operand is null, including pairs with NaN."""
        xp = backend.namespace
        left = make_array([None, None, None, 1.0], backend, dtype="f64")
        right = make_array([None, nan, 1.0, 1.0], backend, dtype="f64")

        for x, y in ((left, right), (right, left)):
            equal = xp.equal(x, y, equal_nan=equal_nan)
            not_equal = xp.not_equal(x, y, equal_nan=equal_nan)
            assert to_list(backend, equal) == [None, None, None, True]
            assert to_list(backend, not_equal) == [None, None, None, False]

    @pytest.mark.parametrize("equal_nan", [False, True])
    @pytest.mark.parametrize("backend", Backend.IMPORTED | {Backend.pandas_numpy})
    def test_complex(self, backend: Backend, *, equal_nan: bool) -> None:
        r"""Compare the real and imaginary components separately."""
        xp = backend.namespace
        x_values = [1 + 2j, 1 + 2j, complex(nan, 1), complex(nan, 1), complex(1, nan)]
        y_values = [1 + 2j, 1 + 3j, complex(nan, 1), complex(nan, 2), complex(nan, 1)]
        x = make_array(x_values, backend, dtype="c64")
        y = make_array(y_values, backend, dtype="c64")

        result = xp.equal(x, y, equal_nan=equal_nan)
        assert to_list(backend, result) == [True, False, equal_nan, False, False]

    @pytest.mark.parametrize("equal_nan", [False, True])
    @pytest.mark.parametrize("backend", Backend)
    def test_scalar(self, backend: Backend, *, equal_nan: bool) -> None:
        r"""Accept a Python scalar as either operand."""
        xp = backend.namespace
        array = make_array([1.0, 2.0, nan], backend, dtype="f64")

        for x, y in ((array, 1.0), (1.0, array)):
            result = xp.equal(x, y, equal_nan=equal_nan)
            assert to_list(backend, result) == [True, False, False]
        for x, y in ((array, nan), (nan, array)):
            result = xp.equal(x, y, equal_nan=equal_nan)
            assert to_list(backend, result) == [False, False, equal_nan]

    @pytest.mark.parametrize(
        "backend", sorted(Backend.IMPORTED | {Backend.polars, Backend.pyarrow})
    )
    def test_positional_singleton_broadcast(self, backend: Backend) -> None:
        r"""Repeat a length-one operand, including to length zero."""
        xp = backend.namespace
        array = make_array([1.0, nan], backend, dtype="f64")
        singleton = make_array([nan], backend, dtype="f64")

        for x, y in ((array, singleton), (singleton, array)):
            assert to_list(backend, xp.equal(x, y)) == [False, False]
            result = xp.equal(x, y, equal_nan=True)
            assert to_list(backend, result) == [False, True]
        assert to_list(backend, xp.equal(array[:0], singleton)) == []

    def test_pandas_aligns_by_label(self) -> None:
        r"""Align operands by label and fill absent labels with nulls."""
        x = pd.Series({"a": 1, "b": 3}, dtype="Int16")
        y = pd.Series({"b": 3}, dtype="Int16")
        xp = array_namespace(x)
        expected = pd.Series({"a": pd.NA, "b": True}, dtype="boolean")

        pd.testing.assert_series_equal(xp.equal(x, y), expected)
        pd.testing.assert_series_equal(xp.equal(y, x), expected)
        pd.testing.assert_series_equal(xp.not_equal(x, y), ~expected)


class TestAsarray:
    @pytest.mark.parametrize("backend", Backend.PANDAS)
    def test_pandas_asarray_infers_namespace_dtype(self, backend: Backend) -> None:
        r"""Infer nullable integer storage from the selected namespace."""
        xp = backend.namespace
        value = 2**53 + 1
        result = xp.asarray([value, None])
        expected = pd.Series([value, pd.NA], dtype=xp.i64)
        pd.testing.assert_series_equal(result, expected)

    @pytest.mark.parametrize(("backend", "dtype_name"), SAMPLE_DATA)
    def test_samples(self, backend: Backend, dtype_name: str) -> None:
        r"""Check that the samples are correctly converted."""
        xp = backend.namespace
        values = get_sample(backend, dtype_name)
        dtype = xp.get_dtype(dtype_name)
        array = xp.asarray(values, dtype=dtype)
        assert py_array_equal(to_list(backend, array), values)

    @pytest.mark.parametrize("input_form", ["scalar", "list", "array"])
    @pytest.mark.parametrize(("backend", "case"), CAST_FIXTURES_TRUE_POSITIVES, ids=str)
    def test_asarray_cast_safety(
        self, backend: Backend, case: CastingCase, input_form: str
    ) -> None:
        r"""Check which conversions raise for scalars, lists, and native arrays."""
        values = case.source_values
        xp = backend.namespace
        dtype = get_dtype(backend, case.target_dtype)

        match input_form:
            case "scalar":
                if len(values) != 1:
                    pytest.skip("Only singleton inputs have a scalar form")
                [obj] = values
            case "list":
                obj = values
            case "array":
                obj = make_array(values, backend, dtype=case.source_dtype)
            case _:
                raise AssertionError(f"Unsupported input form: {input_form}")

        if case.rule in Casting.ASARRAY_OPTIONS:
            with pytest.raises(CAST_REJECTION_ERRORS):
                xp.asarray(obj, dtype=dtype)
        # else:
        #     xp.asarray(obj, dtype=dtype)

    @pytest.mark.parametrize("backend", Backend.NULLABLE)
    def test_tabular_asarray(self, backend: Backend) -> None:
        r"""Convert native arrays, scalars, and sequences to native arrays."""
        values = get_sample(backend, "f64")
        array = make_array(values, backend, dtype="f64")
        xp = array_namespace(array)

        result = xp.asarray(array)
        assert xp.array_equal(result, array, equal_nan=True)

        result = xp.asarray([0.0, None, nan], dtype=xp.get_dtype("f32"))
        assert xp.get_dtype(result) == xp.get_dtype("f32")
        assert list(map(bool, xp.isnull(result))) == [False, True, False]
        assert to_list(backend, xp.isnan(result)) == [False, None, True]

        scalar = xp.asarray(3)
        assert list(map(int, scalar)) == [3]

    @pytest.mark.parametrize(("backend", "case"), SAMPLE_DATA)
    def test_asarray_list_round_trip(self, backend: Backend, case: str) -> None:
        r"""Rebuild an array from its list representation with its original dtype."""
        xp = backend.namespace
        values = get_sample(backend, case)

        array = make_array(values, backend, dtype=case)
        dtype = xp.get_dtype(array)
        result = xp.asarray(xp.to_list(array), dtype=dtype)

        assert xp.get_dtype(result) == dtype
        assert xp.array_equal(result, array, equal_nan=case != "string")

    @pytest.mark.parametrize("conversion", ["item", "index"])
    @pytest.mark.parametrize("case", NULLABLE_FLOAT_SAMPLES, ids="-".join)
    def test_asarray_round_trip(
        self, case: tuple[Backend, DtypeName], conversion: str
    ) -> None:
        r"""Rebuild a typed array from an extracted scalar."""
        backend, name = case
        values = get_sample(backend, name)
        value = next(compress(values, py_is_finite(values)), values[0])
        expected = make_array([value], backend, dtype=name)
        xp = backend.namespace
        dtype = xp.get_dtype(name)

        match conversion:
            case "index":
                obj = expected[0]
            case "item":
                obj = xp.item(expected)
            case _:
                raise AssertionError(f"Unsupported conversion: {conversion}")

        result = xp.asarray(obj, dtype=dtype)
        assert xp.get_dtype(result) == dtype
        assert xp.array_equal(result, expected, equal_nan=True)


class TestNewLikeMethods:
    DTYPE_KINDS = (
        Kind.BOOL,
        Kind.UINT,
        Kind.INT,
        Kind.FLOAT,
        Kind.COMPLEX,
        Kind.DURATION,
    )
    CREATION_CASES = [
        pytest.param(backend, dtype, id=f"{backend}-{dtype}")
        for backend, kind in product(Backend, DTYPE_KINDS)
        for dtype in sorted(backend.namespace.DataTypes.by_kind(kind), key=str)
    ]
    FILL_VALUES = {"zeros_like": 0, "ones_like": 1}

    @pytest.mark.parametrize("kernel", FILL_VALUES)
    @pytest.mark.parametrize(("backend", "dtype"), CREATION_CASES)
    def test_creation(
        self,
        backend: Backend,
        dtype: Dtype,
        *,
        kernel: str,
    ) -> None:
        r"""Preserve shape and fill the inferred or requested dtype with zeros or ones."""
        xp = backend.namespace
        create = getattr(xp, kernel)
        kind = xp.get_kind(dtype)
        value = self.FILL_VALUES[kernel]
        values = [False, True] if kind == Kind.BOOL else [2, 3]
        array = xp.asarray(values, dtype=dtype)
        assert xp.get_dtype(array) == dtype
        result = create(array)

        assert xp.shape(result) == (2,)
        assert xp.get_dtype(result) == dtype
        # Converting durations directly to Python can truncate nanoseconds.
        counts = xp.astype(result, xp.i64) if kind == Kind.DURATION else result
        assert to_list(backend, counts) == [value, value]

    @pytest.mark.parametrize("backend", Backend)
    def test_ones_like_and_zeros_like(self, backend: Backend) -> None:
        r"""Create boolean fills and distinguish input NaNs from nulls."""
        values = get_sample(backend, "f64")
        array = make_array(values, backend, dtype="f64")
        xp = array_namespace(array)
        zeros = xp.zeros_like(array, dtype=xp.bool)
        ones = xp.ones_like(array, dtype=xp.bool)
        for result, value in ((zeros, False), (ones, True)):
            assert xp.get_dtype(result) == xp.bool
            assert list(map(bool, result)) == [value] * len(array)
        expected_null = py_is_null(values)
        assert list(map(bool, xp.isnull(array))) == expected_null

    @pytest.mark.parametrize("backend", Backend)
    def test_full_like(self, backend: Backend) -> None:
        r"""Fill a native array with a scalar and the requested dtype."""
        values = get_sample(backend, "f64")
        array = make_array(values, backend, dtype="f64")
        xp = array_namespace(array)
        dtype = xp.i16
        result = xp.full_like(array, 7, dtype=dtype)
        assert xp.get_dtype(result) == dtype
        assert list(map(int, result)) == [7] * len(array)

    @pytest.mark.parametrize("dtype", ["float64[pyarrow]", "Float64"])
    def test_pandas_full_like_nan(self, dtype: str) -> None:
        r"""Preserve an explicit NaN fill in nullable floating-point series."""
        series = pd.Series([1.0, 2.0], dtype=dtype)
        xp = array_namespace(series)
        result = xp.full_like(series, nan)
        assert result.dtype == series.dtype
        assert xp.isnan(result).to_list() == [True, True]
        assert xp.isnull(result).to_list() == [False, False]

    def test_pandas_full_like_dtype_override(self) -> None:
        r"""Use the input dtype by default and honor an explicit dtype."""
        series = pd.Series({"a": 1, "b": 2}, name="values", dtype="int8")
        xp = array_namespace(series)

        assert xp.full_like(series, 2).dtype == series.dtype
        expected = pd.Series({"a": 1.5, "b": 1.5}, dtype="Float32")
        actual = xp.full_like(series, 1.5, dtype=pd.Float32Dtype())
        pd.testing.assert_series_equal(actual, expected)

    INCOMPATIBLE_FILLS = {
        "numpy-integer-nan": ("int8", nan),
        "numpy-boolean-null": ("bool", None),
        "nullable-integer-fraction": ("Int8", 1.5),
        "arrow-integer-fraction": ("int8[pyarrow]", 1.5),
        "arrow-boolean-out-of-range": ("bool[pyarrow]", 2),
    }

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
    @pytest.mark.parametrize("case", NULLABLE_FLOAT_SAMPLES, ids="-".join)
    def test_item_asarray_round_trip(self, case: tuple[Backend, DtypeName]) -> None:
        r"""Rebuild a singleton array from its extracted scalar."""
        backend, name = case
        values = get_sample(backend, name)
        value = next(compress(values, py_is_finite(values)), values[0])
        array = make_array([value], backend, dtype=name)
        xp = backend.namespace
        dtype = xp.get_dtype(name)

        result = xp.asarray(xp.item(array), dtype=dtype)

        assert xp.get_dtype(result) == dtype
        with xfail(
            case == (Backend.pyarrow, "null"),
            reason="https://github.com/apache/arrow/issues/55996",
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

    @pytest.mark.parametrize("backend", Backend)
    def test_item_requires_exactly_one_element(self, backend: Backend) -> None:
        values = get_sample(backend, "i64")
        array = make_array(values, backend, dtype="i64")[-2:]
        if backend == Backend.pandas_numpy_nullable:
            dtype = get_dtype(Backend.numpy, "i64")
            array = array.astype(dtype)
        xp = array_namespace(array)
        value = xp.item(array[:1])
        assert type(value) is int
        assert value == values[-2]

        for invalid in (array[:0], array):
            with pytest.raises(ShapeError):
                xp.item(invalid)

    @pytest.mark.parametrize("data", [7, [[7]]], ids=("zero-dimensional", "matrix"))
    @pytest.mark.parametrize("backend", Backend.IMPORTED)
    def test_item_accepts_any_rank(
        self, backend: Backend, data: int | list[list[int]]
    ) -> None:
        array = np.array(data) if backend == Backend.numpy else torch.tensor(data)
        xp = array_namespace(array)
        assert xp.item(array) == 7

    @pytest.mark.parametrize("backend", Backend.NULLABLE)
    def test_item_preserves_native_null(self, backend: Backend) -> None:
        array = make_array([None], backend, dtype="f64")
        xp = array_namespace(array)
        expected = pd.NA if isinstance(array, pd.Series) else None
        assert xp.item(array) is expected


class TestToList:
    RANK_ONE_CASES = {
        "empty": ("i64", slice(0)),
        "singleton": ("i64", slice(-1, None)),
        "signed-integers": ("i64", slice(None)),
        "floats": ("f64", slice(None)),
        "booleans": ("bool", slice(None)),
    }

    @xfail(
        lambda _, backend, case: (
            backend == Backend.numpy and case in {"duration_ns", "timestamp_ns"}
        ),
        reason="nanoseconds get converted to integer values",
    )
    @pytest.mark.parametrize(("backend", "case"), SAMPLE_DATA)
    def test_native_round_trip(self, backend: Backend, case: str) -> None:
        expected = get_sample(backend, case)
        array = make_array(expected, backend, dtype=case)
        actual = to_list(backend, array)

        assert py_array_equal(actual, expected), (actual, expected)

    @pytest.mark.parametrize("case", RANK_ONE_CASES)
    @pytest.mark.parametrize("backend", Backend)
    def test_rank_one_matches_item(self, backend: Backend, case: str) -> None:
        r"""Convert rank-one arrays like extracting the item from each singleton."""
        xp = backend.namespace
        dtype, selection = self.RANK_ONE_CASES[case]
        values = get_sample(backend, dtype)
        if case == "floats":
            values = list(compress(values, py_is_finite(values)))
        x = make_array(values, backend, dtype=dtype)[selection]
        expected = [xp.item(x[i : i + 1]) for i in range(len(x))]

        assert xp.to_list(x) == expected


class TestBroadcastArrays:
    @pytest.mark.parametrize("backend", Backend.NULLABLE)
    def test_no_arrays(self, backend: Backend) -> None:
        xp = backend.namespace
        assert xp.broadcast_arrays() == ()

    @pytest.mark.parametrize("size", [0, 1, 3])
    @pytest.mark.parametrize("backend", Backend.NULLABLE)
    def test_single_array(self, backend: Backend, size: int) -> None:
        xp = backend.namespace
        values = get_sample(backend, "i16")
        array = make_array(values, backend, dtype="i16")[:size]

        (result,) = xp.broadcast_arrays(array)

        assert result is array

    @pytest.mark.parametrize("lengths", [(0, 0), (0, 1), (1, 0)])
    @pytest.mark.parametrize("backend", Backend.NULLABLE)
    def test_broadcast_to_empty(
        self, backend: Backend, lengths: tuple[int, int]
    ) -> None:
        r"""Check whether broadcasting to length zero can drop a singleton."""
        xp = backend.namespace
        left_size, right_size = lengths

        left_values = get_sample(backend, "i16")
        left = make_array(left_values, backend, dtype="i16")
        left = left[:left_size]

        right_values = get_sample(backend, "f64")
        right = make_array(right_values, backend, dtype="f64")
        right = right[:right_size]

        match backend:
            case Backend.pandas_numpy_nullable | Backend.pandas_pyarrow if (
                left_size != right_size
            ):
                with pytest.raises(BroadcastError, match="missing indices"):
                    xp.broadcast_arrays(left, right)
            case _:
                first, second = xp.broadcast_arrays(left, right)

                assert xp.array_equal(first, left[:0])
                assert xp.array_equal(second, right[:0])

    @pytest.mark.parametrize("lengths", [(0, 2), (2, 0)])
    @pytest.mark.parametrize("backend", Backend.NULLABLE)
    def test_incompatible_empty(
        self, backend: Backend, lengths: tuple[int, int]
    ) -> None:
        xp = backend.namespace
        values = get_sample(backend, "i64")
        array = make_array(values, backend, dtype="i64")
        arrays = tuple(array[:size] for size in lengths)
        with pytest.raises(BroadcastError, match="Cannot broadcast"):
            xp.broadcast_arrays(*arrays)

    @pytest.mark.parametrize("size", [1, 3])
    @pytest.mark.parametrize("backend", Backend.PANDAS)
    def test_pandas_asarray_scalars(self, backend: Backend, size: int) -> None:
        r"""Align scalar conversions as singleton series with label zero."""
        xp = backend.namespace
        series = xp.asarray(range(1, size + 1), dtype=xp.get_dtype("i16"))
        null = xp.asarray(None)
        scalar = xp.asarray(1.5)
        assert scalar.dtype == xp.f64

        first, missing, aligned = xp.broadcast_arrays(series, null, scalar)

        index = pd.RangeIndex(size)
        expected_null = pd.Series(pd.NA, index=index, dtype=null.dtype)
        expected_scalar = pd.Series(
            [1.5, None, None][:size], index=index, dtype=scalar.dtype
        )
        assert first is series
        pd.testing.assert_series_equal(missing, expected_null)
        pd.testing.assert_series_equal(aligned, expected_scalar)

    @pytest.mark.parametrize("backend", Backend.PANDAS)
    def test_pandas_broadcast_on_index(self, backend: Backend) -> None:
        xp = backend.namespace
        values = get_sample(backend, "i64")
        array = make_array(values, backend, dtype="i64")
        left, right = array[:2], array[:3]
        left, right = xp.broadcast_arrays(left, right)
        assert left.index.equals(right.index)
        assert left.iloc[[-1]].item() is pd.NA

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
        assert xp.isnull(aligned).tolist() == [False, True, False, True, False]

    @pytest.mark.parametrize("name", ["i64", "u64", "bool", "f64"])
    def test_pandas_index_subset_requires_nullable_dtype(self, name: str) -> None:
        dtype = get_dtype(Backend.numpy, name)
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
        xp = B.pandas.pyarrow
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
    @pytest.mark.parametrize("backend", Backend.NULLABLE)
    def test_shape(
        self,
        backend: Backend,
        *,
        values: tuple[int | None, ...],
        size: int,
        expected: tuple[int | None, ...],
    ) -> None:
        xp = backend.namespace
        dtype = xp.get_dtype("i16")
        array = xp.asarray(list(values), dtype=dtype)
        expected_array = xp.asarray(list(expected), dtype=dtype)
        if isinstance(expected_array, pd.Series) and len(values) == 1:
            expected_array = expected_array.set_axis([0] * size)

        result = xp.broadcast_to(array, shape=(size,))

        assert xp.array_equal(result, expected_array)

    @pytest.mark.parametrize(
        ("size", "shape"), [(1, ()), (1, (2, 3)), (1, (-1,)), (0, (2,)), (2, (3,))]
    )
    @pytest.mark.parametrize("backend", Backend.NULLABLE)
    def test_incompatible_shape(
        self, backend: Backend, size: int, shape: tuple[int, ...]
    ) -> None:
        xp = backend.namespace
        values = get_sample(backend, "i64")
        array = make_array(values, backend, dtype="i64")[:size]

        with pytest.raises(BroadcastError):
            xp.broadcast_to(array, shape)

    @pytest.mark.parametrize("backend", Backend.NULLABLE)
    def test_non_singleton_cannot_broadcast_to_empty(self, backend: Backend) -> None:
        xp = backend.namespace
        values = get_sample(backend, "i64")
        array = make_array(values, backend, dtype="i64")[:2]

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


class TestMaskedReplace:
    @pytest.mark.parametrize("backend", Backend.NULLABLE)
    def test_null_behavior(self, backend: Backend) -> None:
        r"""Check every combination of mask, input, and replacement states."""
        xp = backend.namespace
        dtype = xp.get_dtype("f64")
        nullable = xp.supports_null(dtype)
        conditions = [True, False, None] if nullable else [True, False]
        data = [1.0, nan, None] if nullable else [1.0, nan]
        replacements = [2.0, nan, None] if nullable else [2.0, nan]

        cases = list(product(conditions, data, replacements))
        flags, inputs, fills = zip(*cases, strict=True)
        mask = xp.asarray(flags, dtype=xp.bool)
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

    @pytest.mark.parametrize("dtype_name", ["u8", "u32", "i64", "f32"])
    @pytest.mark.parametrize("backend", Backend)
    def test_dtype_preservation(self, backend: Backend, dtype_name: str) -> None:
        r"""Preserve dtype when broadcasting a scalar, a singleton array, or a mask."""
        xp = backend.namespace
        # Exercise plain NumPy-backed Series alongside the nullable pandas dtypes.
        dtype = get_dtype(backend, dtype_name)
        x = xp.asarray([1, 2, 3], dtype=dtype)
        first = None if backend in Backend.NULLABLE else False
        mask = xp.asarray([first, True, False], dtype=xp.bool)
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
        singleton = xp.asarray([9.0], dtype=xp.get_dtype("f64"))
        try:
            # Backends may reject float argument when x is integer
            result = xp.masked_replace(x, mask, singleton)
        except TypeError:
            pass
        else:
            expected = (
                expected
                if backend not in Backend.PANDAS
                # The selected row has label 1, which is missing from the singleton.
                else pd.Series([1, pd.NA, 3], index=[0, 1, 2], dtype=dtype)
            )
            assert xp.array_equal(result, expected)
            assert xp.get_dtype(result) == dtype

        mask = xp.asarray([True], dtype=xp.bool)
        values = xp.asarray([7, 8, 9], dtype=xp.get_dtype("i64"))
        result = xp.masked_replace(x, mask, values)
        expected = xp.asarray([7, 8, 9], dtype=dtype)
        assert xp.array_equal(result, expected)
        assert xp.get_dtype(result) == dtype

        if dtype_name == "u64":
            result = xp.masked_replace(x, mask, 2**64 - 1)
            expected = xp.asarray([2**64 - 1] * 3, dtype=dtype)
            assert xp.array_equal(result, expected)

    LOSSY_CASTS = {
        "fractional-to-int": ("f64", 1.5, "i32"),
        "negative-to-unsigned": ("i64", -1, "u64"),
        "unsigned-to-signed": ("u64", 2**64 - 1, "i64"),
        "integer-overflow": ("i64", 256, "u8"),
        "nonfinite-to-int": ("f64", -inf, "i64"),
        # "rounded-float": ("f64", 1.1, "f32"),  OK
        # "rounded-integer": ("i64", 2**53 + 1, "f64"),
        # "rounded-complex-component": ("c128", complex(nan, 1.1), "c64"),
        "nonbinary-to-bool": ("i64", 2, "bool"),
    }
    XFAIL_CASTS = {
        (Backend.torch, "scalar"): {"fractional-to-int", "nonbinary-to-bool"},
        (Backend.torch, "array"): {
            "fractional-to-int",
            "negative-to-unsigned",
            "unsigned-to-signed",
            "integer-overflow",
            "nonfinite-to-int",
            "nonbinary-to-bool",
        },
        (Backend.pandas_numpy_nullable, "array"): {
            "fractional-to-int",
            "negative-to-unsigned",
            "unsigned-to-signed",
            "integer-overflow",
            "nonfinite-to-int",
            "nonbinary-to-bool",
        },
        (Backend.pandas_pyarrow, "scalar"): {"fractional-to-int", "nonbinary-to-bool"},
        (Backend.pandas_pyarrow, "array"): {"nonbinary-to-bool"},
        # https://github.com/apache/arrow/issues/36202 tracks scalar truncation.
        (Backend.pyarrow, "scalar"): {"fractional-to-int"},
        (Backend.pyarrow, "array"): {"nonbinary-to-bool"},
    }

    @pytest.mark.parametrize("replacement_form", ["scalar", "array"])
    @pytest.mark.parametrize("case", LOSSY_CASTS)
    @pytest.mark.parametrize("backend", Backend)
    def test_rejects_lossy_casts(
        self, backend: Backend, case: str, replacement_form: str
    ) -> None:
        r"""Reject replacements that would wrap, overflow, round, or truncate."""
        xp = backend.namespace
        source, value, target = self.LOSSY_CASTS[case]
        x = xp.asarray(
            [False, False] if target == "bool" else [0, 0],
            dtype=xp.get_dtype(target),
        )
        mask = xp.asarray([True, False], dtype=xp.bool)
        replacement = (
            xp.asarray([value, value], dtype=xp.get_dtype(source))
            if replacement_form == "array"
            else value
        )
        with (
            xfail(
                case in self.XFAIL_CASTS.get((backend, replacement_form), ()),
                reason=f"{backend} accepts this lossy {replacement_form} replacement",
                raises=pytest.fail.Exception,
            ),
            pytest.raises((
                TypeError,
                RuntimeError,
                ValueError,
                OverflowError,
                pl.exceptions.InvalidOperationError,
            )),
        ):
            xp.masked_replace(x, mask, replacement)


class TestWhere:
    @pytest.mark.parametrize("backend", Backend.NULLABLE)
    def test_conformance(self, backend: Backend) -> None:
        r"""Select values elementwise and propagate null conditions."""
        condition = make_array([True, False, None], backend, dtype="bool")
        make_data = partial(make_array, backend=backend, dtype="f64")
        x = make_data([1.0, None, 3.0])
        y = make_data([4.0, 5.0, 6.0])
        xp = array_namespace(condition)

        assert xp.array_equal(xp.where(condition, x, y), make_data([1.0, 5.0, None]))
        assert xp.array_equal(xp.where(condition, y, x), make_data([4.0, None, None]))
        assert xp.array_equal(xp.where(condition, 0.0, y), make_data([0.0, 5.0, None]))
        assert xp.array_equal(xp.where(condition, x, 0.0), make_data([1.0, 0.0, None]))

    @pytest.mark.parametrize("backend", Backend.NULLABLE)
    def test_scalar_branches(self, backend: Backend) -> None:
        r"""Broadcast both scalar branches to the condition and propagate its null."""
        cond = make_array([True, False, None], backend, dtype="bool")
        if isinstance(cond, pd.Series):
            cond = cond.set_axis(["a", "b", "c"]).rename("condition")

        xp = array_namespace(cond)
        result = xp.where(cond, 1.0, 2.0)

        if isinstance(cond, pd.Series):
            expected = pd.Series({"a": 1.0, "b": 2.0, "c": pd.NA}, dtype=xp.f64)
            pd.testing.assert_series_equal(result, expected)
        else:
            expected = make_array([1.0, 2.0, None], backend, dtype="f64")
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
            [pd.NA, 5, 2**64 - 1, pd.NA], index=cond.index, dtype="UInt64"
        )
        xp = array_namespace(cond)

        result = xp.where(cond, yes, no)

        pd.testing.assert_series_equal(result, expected)

    @pytest.mark.parametrize(
        ("yes_name", "no_name", "out_name"),
        [("value", "value", "value"), ("yes", "no", None), ("yes", None, None)],
    )
    def test_pandas_series_branch_names(
        self, yes_name: str, no_name: str | None, out_name: str | None
    ) -> None:
        cond = pd.Series([True, False])
        yes = pd.Series([1, 2], name=yes_name, dtype="int64")
        no = pd.Series([3, 4], name=no_name, dtype="int64")
        xp = array_namespace(cond)

        result = xp.where(cond, yes, no)
        expected = pd.Series([1, 4], name=out_name, dtype="Int64")

        pd.testing.assert_series_equal(result, expected)

    @pytest.mark.parametrize("null", [None, pd.NA])
    @pytest.mark.parametrize("condition_dtype", ["boolean", "bool[pyarrow]"])
    def test_pandas_null_scalar_branches(
        self, null: pd.api.typing.NAType | None, condition_dtype: str
    ) -> None:
        cond = pd.Series([True, False, pd.NA], dtype=condition_dtype)
        series = pd.Series([1, 2**64 - 1, 3], name="value", dtype="uint64")
        xp = array_namespace(cond)

        scalar_result = xp.where(cond, null, 7)
        series_result = xp.where(cond, null, series)

        expected_scalar = pd.Series([pd.NA, 7, pd.NA], dtype=xp.i64)
        expected_series = pd.Series(
            [pd.NA, 2**64 - 1, pd.NA], name="value", dtype=xp.u64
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


class TestBetweenOutside:
    BOUNDS = {
        "closed": ((0, 1), {}, [False, True, True, False, False]),
        "left-closed": ((0,), {"below": 1}, [False, True, False, False, False]),
        "right-closed": ((None, 1), {"above": 0}, [False, False, True, False, False]),
        "open": ((), {"above": 0, "below": 1}, [False, False, False, False, False]),
        "unbounded": ((), {}, [True, True, True, True, False]),
    }
    BOUND_VALUES = {
        "omitted": (None, None),
        "null": (None, None),
        "nan": (nan, nan),
        "finite": (0.0, 2.0),
    }
    BOUND_PAIRS = {
        f"{backend}-lower-{lower}-upper-{upper}": (backend, lower, upper)
        for backend, lower, upper in product(Backend, BOUND_VALUES, BOUND_VALUES)
        if backend in Backend.NULLABLE or "null" not in (lower, upper)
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
        self,
        backend: Backend,
        case: str,
        *,
        dtype: DtypeName,
        origin: datetime | timedelta,
    ) -> None:
        def from_microseconds(*offsets: int | None) -> Array:
            values = [
                None if offset is None else origin + timedelta(microseconds=offset)
                for offset in offsets
            ]
            return make_array(values, backend, dtype=dtype)

        x = from_microseconds(-1, 0, 1, 2, 3, None)
        limits = {
            "lower": x[1],
            "upper": x[3],
            "missing": x[-1:],
            "min_array": from_microseconds(None, 0, None, 2, None, 0),
            "max_array": from_microseconds(2, None, 0, 2, 2, 2),
        }
        names, membership, nat_positions = self.TEMPORAL_BOUNDS[case]
        bounds = {key: limits[name] for key, name in names.items()}
        native_nat = backend == Backend.pandas_numpy_nullable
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
    @pytest.mark.parametrize("backend", Backend.NULLABLE)
    def test_timedelta(self, backend: Backend, case: str) -> None:
        r"""Apply interval predicates to durations with native missing values."""
        self._check_temporal_bounds(
            backend, case, dtype="duration_us", origin=timedelta()
        )

    @pytest.mark.parametrize("case", TEMPORAL_BOUNDS)
    @pytest.mark.parametrize("backend", Backend.NULLABLE)
    def test_datetime(self, backend: Backend, case: str) -> None:
        r"""Apply interval predicates to timestamps with native missing values."""
        self._check_temporal_bounds(
            backend, case, dtype="timestamp_us", origin=datetime(1970, 1, 1)
        )

    @pytest.mark.parametrize("case", BOUNDS)
    @pytest.mark.parametrize("backend", Backend)
    def test_endpoints(self, backend: Backend, case: str) -> None:
        x = make_array([-1.0, 0.0, 1.0, 2.0, nan], backend, dtype="f64")
        xp = array_namespace(x)
        args, kwargs, expected = self.BOUNDS[case]
        inside = xp.between(x, *args, **kwargs)
        outside = xp.outside(x, *args, **kwargs)
        expected_outside = [*[not value for value in expected[:-1]], False]
        assert np.asarray(inside).tolist() == expected
        assert np.asarray(outside).tolist() == expected_outside

    @pytest.mark.parametrize("backend", Backend)
    def test_fractional_bounds_on_integer_array(self, backend: Backend) -> None:
        x = make_array([1, 2, 3], backend, dtype="i64")
        xp = array_namespace(x)
        inside = xp.between(x, min=1.5, below=2.5)
        outside = xp.outside(x, min=1.5, below=2.5)
        assert np.asarray(inside).tolist() == [False, True, False]
        assert np.asarray(outside).tolist() == [True, False, True]

        lower = xp.asarray([0.7, 2.5, 1.2], dtype=xp.get_dtype("f64"))
        inside = xp.between(x, min=lower, below=4)
        outside = xp.outside(x, min=lower, below=4)
        assert np.asarray(inside).tolist() == [True, False, True]
        assert np.asarray(outside).tolist() == [False, True, False]

    @pytest.mark.parametrize("backend", Backend)
    def test_non_uint8_bounds_on_uint8_array(self, backend: Backend) -> None:
        r"""Compare uint8 values against negative, oversized, and fractional bounds."""
        values = [0, 1, 2, 255]
        dtype = get_dtype(Backend.numpy, "u8")
        x = (
            pd.Series(values, dtype=dtype)
            if backend == Backend.pandas_numpy_nullable
            else make_array(values, backend, dtype="u8")
        )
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

    @pytest.mark.parametrize("backend", Backend)
    def test_conflicting_bounds(self, backend: Backend) -> None:
        values = get_sample(backend, "i64")
        x = make_array(values, backend, dtype="i64")
        xp = array_namespace(x)
        for predicate in (xp.between, xp.outside):
            with pytest.raises(ValueError, match="min and above"):
                predicate(x, 0, above=0)
            with pytest.raises(ValueError, match="max and below"):
                predicate(x, None, 1, below=1)

    @pytest.mark.parametrize("backend", Backend)
    def test_broadcast_bounds(self, backend: Backend) -> None:
        x = make_array([1], backend, dtype="i64")
        xp = array_namespace(x)
        lower = make_array([0, 1, 2], backend, dtype="i64")

        inside = xp.between(x, lower, x)
        outside = xp.outside(x, lower, x)
        if backend in Backend.PANDAS:
            expected_inside = make_array([True, None, None], backend, dtype="bool")
            expected_outside = make_array([False, None, None], backend, dtype="bool")
        else:
            expected_inside = make_array([True, True, False], backend, dtype="bool")
            expected_outside = make_array([False, False, True], backend, dtype="bool")
        assert xp.array_equal(inside, expected_inside)
        assert xp.array_equal(outside, expected_outside)

    def test_broadcast_plain_pandas_bounds_require_nullable_dtype(self) -> None:
        x = pd.Series([1], dtype=np.int64)
        lower = pd.Series([0, 1, 2], dtype=x.dtype)
        xp = array_namespace(x)

        for predicate in (xp.between, xp.outside):
            with pytest.raises(DTypeError, match="dtype does not support nulls"):
                predicate(x, lower, x)

    @pytest.mark.parametrize("case", BOUND_PAIRS)
    def test_bound_pairs(self, case: str) -> None:
        r"""Check both interval masks and their XOR across all bound pairs."""
        backend, lower_kind, upper_kind = self.BOUND_PAIRS[case]
        lower = self.BOUND_VALUES[lower_kind][0]
        upper = self.BOUND_VALUES[upper_kind][1]
        x = np.array([-1.0, 0.0, 1.0, 2.0, 3.0, nan])

        if nullable := (backend in Backend.NULLABLE):
            arg = make_array([*x, None], backend, dtype="f64")
            null_bound = make_array([None], backend, dtype="f64")
        else:
            arg = make_array(x.tolist(), backend, dtype="f64")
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
        null_result = None if xp.supports_null(xp.bool) else False
        if nullable:
            expected_inside.append(null_result)
            expected_outside.append(null_result)
        expected = {
            "between": expected_inside,
            "outside": expected_outside,
            "xor": (~has_nan).tolist(),
        }
        assert actual == expected

    @pytest.mark.parametrize("backend", Backend.NULLABLE)
    def test_missing_values_and_bounds(self, backend: Backend) -> None:
        x = make_array([1.0, 1.0, nan, None], backend, dtype="f64")
        xp = array_namespace(x)
        upper = make_array([nan, None, 2.0, 2.0], backend, dtype="f64")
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


class TestClip:
    VALUES = (0.0, 2.0, 8.0)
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

    @pytest.mark.parametrize("backend", Backend)
    def test_clip_bounds(self, backend: Backend) -> None:
        r"""Clip with scalar bounds."""
        array = make_array(self.VALUES, backend, dtype="f64")
        xp = array_namespace(array)

        assert xp.array_equal(xp.clip(array), array)
        result = xp.clip(array, 1, max=3)
        assert list(map(float, result)) == [1, 2, 3]

    @pytest.mark.parametrize("backend", Backend)
    def test_clip_broadcast_bounds(self, backend: Backend) -> None:
        r"""Broadcast length-one arrays in either role."""
        if backend in Backend.PANDAS:
            pytest.skip("Pandas aligns array bounds by index.")

        array = make_array(self.VALUES, backend, dtype="f64")
        xp = array_namespace(array)
        expected = xp.clip(array, 1, max=3)
        upper = xp.full_like(array[:1], 3)
        assert xp.array_equal(xp.clip(array, 1, upper), expected)
        assert xp.array_equal(xp.clip(array[:1], min=array), array)
        result = xp.clip(array[:1], 1, max=array[1:])
        assert xp.array_equal(result, xp.full_like(array[1:], 1))
        assert xp.array_equal(xp.clip(array[:0], max=upper), array[:0])

    @pytest.mark.parametrize("backend", Backend.NULLABLE)
    def test_clip_missing_operands(self, backend: Backend) -> None:
        r"""Retain input nulls, ignore null bounds, and propagate NaNs."""
        array, lower, upper, expected = (
            make_array(list(values), backend, dtype="f64")
            for values in zip(*self.MISSING_CASES, strict=True)
        )
        xp = array_namespace(array)
        result = xp.clip(array, lower, upper)
        assert xp.array_equal(result, expected, equal_nan=True)

    @pytest.mark.parametrize("backend", Backend.NULLABLE)
    def test_clip_none_bounds_equal_omitted_bounds(self, backend: Backend) -> None:
        values = get_sample(backend, "f64")
        array = make_array(values, backend, dtype="f64")
        xp = array_namespace(array)
        lower = xp.clip(array, None, 1.0)
        upper = xp.clip(array, -1.0, None)
        unbounded = xp.clip(array, None, None)
        assert xp.array_equal(lower, xp.clip(array, max=1.0), equal_nan=True)
        assert xp.array_equal(upper, xp.clip(array, min=-1.0), equal_nan=True)
        assert xp.array_equal(unbounded, xp.clip(array), equal_nan=True)

    @pytest.mark.parametrize("backend", Backend)
    def test_clip_propagates_nans(self, backend: Backend) -> None:
        array = make_array([nan, 0.0, 0.0, 3.0], backend, dtype="f64")
        lower = make_array([0.0, nan, 0.0, 0.0], backend, dtype="f64")
        upper = make_array([2.0, 2.0, nan, 2.0], backend, dtype="f64")
        xp = array_namespace(array)
        result = xp.clip(array, lower, upper)
        expected = make_array([nan, nan, nan, 2.0], backend, dtype="f64")
        assert xp.array_equal(result, expected, equal_nan=True)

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


class TestExtrema:
    MISSING_RESULTS = {
        "default": (False, False, (None, None, None, nan, nan)),
        "skip-nulls": (True, False, (None, nan, 2.0, nan, nan)),
        "skip-nans": (False, True, (None, None, None, nan, 2.0)),
        "skip-both": (True, True, (None, nan, 2.0, nan, 2.0)),
    }

    @pytest.mark.parametrize("backend", Backend.NULLABLE)
    @pytest.mark.parametrize(
        ("method", "regular_result"), [("maximum", inf), ("minimum", -inf)]
    )
    @pytest.mark.parametrize("case", MISSING_RESULTS)
    def test_missing_values(
        self, backend: Backend, method: str, regular_result: float, case: str
    ) -> None:
        r"""Apply the missing-value rules independently of operand order."""
        left = make_array([None, None, None, nan, nan, -inf], backend, dtype="f32")
        right = make_array([None, nan, 2.0, nan, 2.0, inf], backend, dtype="f32")
        op = getattr(array_namespace(left), method)

        skip_nulls, skip_nans, missing_results = self.MISSING_RESULTS[case]
        expected = [*missing_results, regular_result]
        for x, y in ((left, right), (right, left)):
            result = op(x, y, skip_nulls=skip_nulls, skip_nans=skip_nans)
            assert py_array_equal(to_list(backend, result), expected)
            dtype = array_namespace(result).get_dtype(result)
            assert dtype == get_dtype(backend, "f32")

    @pytest.mark.parametrize("backend", Backend.NULLABLE | {Backend.pandas_numpy})
    @pytest.mark.parametrize(
        ("method", "expected"), [("maximum", [2, 4]), ("minimum", [1, 2])]
    )
    def test_promotion_and_scalar_broadcast(
        self, backend: Backend, method: str, expected: list[int]
    ) -> None:
        left = make_array([1, 4], backend, dtype="i8")
        right = make_array([2, 2], backend, dtype="i32")
        xp = array_namespace(left)
        op = getattr(xp, method)

        result = op(left, right)
        assert to_list(backend, result) == expected
        assert xp.get_dtype(result) == get_dtype(backend, "i32")
        for x, y in ((left, 2), (2, left)):
            result = op(x, y)
            assert to_list(backend, result) == expected
            assert xp.get_dtype(result) == get_dtype(backend, "i8")

    @pytest.mark.parametrize(("method", "expected"), [("maximum", 7), ("minimum", 3)])
    def test_pandas_aligns_singleton_by_label(self, method: str, expected: int) -> None:
        left = pd.Series({"a": 1, "b": 3}, dtype="Int16", name="values")
        right = pd.Series({"b": 7}, dtype="Int16", name="values")
        op = getattr(array_namespace(left), method)

        for x, y in ((left, right), (right, left)):
            propagated = op(x, y)
            skipped = op(x, y, skip_nulls=True)
            expected_propagated = pd.Series(
                [pd.NA, expected], index=left.index, dtype=left.dtype, name=left.name
            )
            expected_skipped = expected_propagated.fillna(1)
            pd.testing.assert_series_equal(propagated, expected_propagated)
            pd.testing.assert_series_equal(skipped, expected_skipped)

    @pytest.mark.parametrize("backend", [Backend.pyarrow, Backend.polars])
    def test_positional_singleton_broadcast(self, backend: Backend) -> None:
        left = make_array([1, 4], backend, dtype="i8")
        right = make_array([2], backend, dtype="i8")
        xp = array_namespace(left)

        result = xp.maximum(right, left)
        assert to_list(backend, result) == [2, 4]
        result = xp.minimum(left[:0], right)
        assert to_list(backend, result) == []

    def test_pandas_numpy_float_scalar(self) -> None:
        array = pd.Series([nan, 2.0], dtype="float64")
        xp = array_namespace(array)
        expected = pd.Series([1.0, 1.0], dtype=array.dtype)
        result = xp.minimum(array, 1.0, skip_nans=True)
        pd.testing.assert_series_equal(result, expected)

    @pytest.mark.parametrize("backend", Backend.ARROW_BASED)
    def test_all_null_array_with_scalar(self, backend: Backend) -> None:
        array = make_array([None, None], backend, dtype="null")
        xp = array_namespace(array)
        propagated = xp.maximum(array, 2)
        skipped = xp.maximum(array, 2, skip_nulls=True)
        assert to_list(backend, propagated) == [None, None]
        assert to_list(backend, skipped) == [2, 2]
        assert xp.get_dtype(skipped) == get_dtype(backend, "i64")

    def test_arrow_rejects_integer_overflow_during_promotion(self) -> None:
        left = pa.array([-1], type=pa.int64())
        right = pa.array([2**64 - 1], type=pa.uint64())
        xp = array_namespace(left)

        with pytest.raises(pa.ArrowInvalid, match="not in range"):
            xp.maximum(left, right)


class TestConcat:
    @pytest.mark.parametrize("backend", Backend.NULLABLE)
    def test_concat_preserves_nullable_values(self, backend: Backend) -> None:
        r"""Preserve dtype, nulls, and NaNs when joining arrays in order."""
        values = get_sample(backend, "f64")
        array = make_array(values, backend, dtype="f64")
        xp = array_namespace(array)
        parts = (array[:1], array[:0], array[1:])
        result = xp.concat(parts)
        assert xp.array_equal(result, array, equal_nan=True)

        for axis in (-1, 1, None):
            with pytest.raises(ValueError, match="axis=0"):
                xp.concat(parts, axis=axis)

    @pytest.mark.parametrize("backend", Backend)
    def test_concat_promotes(self, backend: Backend) -> None:
        r"""Promote mixed signed and unsigned integers to their common dtype."""
        signed_values = get_sample(backend, "i8")
        signed = make_array(signed_values, backend, dtype="i8")[-1:]
        unsigned_values = get_sample(backend, "u8")
        unsigned = make_array(unsigned_values, backend, dtype="u8")[-1:]
        xp = backend.namespace
        result = xp.concat([signed, unsigned], axis=0)
        assert xp.get_dtype(result) == xp.get_dtype("i16")

    def test_concat_preserves_index_labels(self) -> None:
        r"""Append series without resetting or aligning their indexes."""
        left = pd.Series({"b": 1}, name="values", dtype="Int16")
        right = pd.Series({"b": 2, "a": pd.NA}, name="values", dtype="Int16")
        expected = pd.Series(
            [1, 2, pd.NA], index=["b", "b", "a"], name="values", dtype="Int16"
        )
        xp = array_namespace(left)

        pd.testing.assert_series_equal(xp.concat([left, right]), expected)


class TestSplit:
    @pytest.mark.parametrize("backend", Backend.NULLABLE)
    def test_split_rejects_other_axes(self, backend: Backend) -> None:
        values = get_sample(backend, "f64")
        array = make_array(values, backend, dtype="f64")
        xp = array_namespace(array)

        for axis in (-1, 1, None):
            with pytest.raises(ValueError, match="axis=0"):
                xp.split(array, [1], axis=axis)


class TestDropMissing:
    @pytest.mark.parametrize("backend", Backend)
    def test_drop_nan_preserves_non_nan_values(self, backend: Backend) -> None:
        values = get_sample(backend, "f64")
        present = list(compress(values, map(not_, py_is_null(values))))
        array = make_array(present, backend, dtype="f64")
        xp = array_namespace(array)
        expected = list(compress(present, map(not_, py_is_nan(present))))
        actual = to_list(backend, xp.drop_nan(array))
        assert py_array_equal(actual, expected)
        assert xp.array_equal(xp.drop_null(array), array, equal_nan=True)

    @pytest.mark.parametrize("backend", Backend.NULLABLE)
    def test_drop_distinguishes_nulls_and_nans(self, backend: Backend) -> None:
        values = get_sample(backend, "f64")
        array = make_array(values, backend, dtype="f64")
        xp = array_namespace(array)
        nulls, nans = py_is_null(values), py_is_nan(values)

        non_null = xp.drop_null(array)
        expected_non_null = list(compress(nans, map(not_, nulls)))
        assert to_list(backend, xp.isnan(non_null)) == expected_non_null
        assert list(map(bool, xp.isnull(non_null))) == [False] * len(expected_non_null)

        non_nan = xp.drop_nan(array)
        expected_null = list(compress(nulls, map(not_, nans)))
        expected_non_nan = list(compress(nans, map(not_, nans)))
        assert list(map(bool, xp.isnull(non_nan))) == expected_null
        assert to_list(backend, xp.isnan(non_nan)) == expected_non_nan

    @pytest.mark.parametrize("backend", Backend.IMPORTED)
    def test_drop_complex_nans(self, backend: Backend) -> None:
        values = get_sample(backend, "c64")
        array = make_array(values, backend, dtype="c64")
        xp = array_namespace(array)
        expected = list(compress(values, map(not_, py_is_nan(values))))
        actual = to_list(backend, xp.drop_nan(array))
        assert py_array_equal(actual, expected)
        assert xp.array_equal(xp.drop_null(array), array, equal_nan=True)

    @pytest.mark.parametrize("backend", Backend.IMPORTED)
    def test_drop_requires_one_dimension(self, backend: Backend) -> None:
        values = get_sample(backend, "c64")
        array = make_array(values, backend, dtype="c64")
        xp = array_namespace(array)
        for invalid in (array.reshape(1, -1), array[:1].reshape(())):
            with pytest.raises(ValueError, match="one-dimensional"):
                xp.drop_nan(invalid)
            with pytest.raises(ValueError, match="one-dimensional"):
                xp.drop_null(invalid)

    @pytest.mark.parametrize("case", SAMPLES_WITH_NAT, ids="-".join)
    def test_drop_nat(self, case: tuple[Backend, DtypeName]) -> None:
        backend, dtype = case
        values = SAMPLES_WITH_NAT[case]
        array = make_array(values, backend, dtype=dtype)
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


class TestAggregation:
    r"""Test the boolean reductions `all` and `any`."""

    # values, expected `all`, expected `any`
    BOOLEAN_CASES = {
        "empty": ([], True, False),
        "all-true": ([True, True], True, True),
        "mixed": ([True, False], False, True),
        "all-false": ([False, False], False, False),
    }
    # values, `all`, `any`, `all` with skip_nulls, `any` with skip_nulls
    NULL_CASES = {
        "true-null": ([True, None], None, True, True, True),
        "false-null": ([False, None], False, None, False, False),
        "mixed-null": ([True, False, None], False, True, False, True),
        "only-null": ([None, None], None, None, True, False),
    }
    NUMERIC_DTYPES = [
        (backend, dtype) for backend, dtype in SAMPLE_DATA if dtype in DTypes.NUMERIC
    ]
    FLOATING_DTYPES = [
        (backend, dtype) for backend, dtype in SAMPLE_DATA if dtype in DTypes.FLOATING
    ]

    @staticmethod
    def as_bool(value: Array, /) -> bool | None:
        r"""Convert a reduction result to a Python bool, or None if it is null."""
        return None if value is None or value is pd.NA else bool(value)

    @pytest.mark.parametrize("skip_nulls", [False, True])
    @pytest.mark.parametrize("case", BOOLEAN_CASES)
    @pytest.mark.parametrize("backend", Backend)
    def test_boolean(self, backend: Backend, case: str, *, skip_nulls: bool) -> None:
        r"""Ignore `skip_nulls` if the input has no nulls."""
        xp = backend.namespace
        values, expected_all, expected_any = self.BOOLEAN_CASES[case]
        array = make_array(values, backend, dtype="bool")

        assert self.as_bool(xp.all(array, skip_nulls=skip_nulls)) is expected_all
        assert self.as_bool(xp.any(array, skip_nulls=skip_nulls)) is expected_any

    @pytest.mark.parametrize("dtype", ["bool", "i32", "f64"])
    @pytest.mark.parametrize("case", NULL_CASES)
    @pytest.mark.parametrize("backend", Backend.NULLABLE)
    def test_nulls(self, backend: Backend, case: str, dtype: DtypeName) -> None:
        r"""Follow Kleene logic by default and ignore nulls on request."""
        xp = backend.namespace
        values, all_, any_, all_skip, any_skip = self.NULL_CASES[case]
        if dtype != "bool":
            values = [None if value is None else int(value) for value in values]
        array = make_array(values, backend, dtype=dtype)

        assert self.as_bool(xp.all(array)) is all_
        assert self.as_bool(xp.any(array)) is any_
        assert self.as_bool(xp.all(array, skip_nulls=True)) is all_skip
        assert self.as_bool(xp.any(array, skip_nulls=True)) is any_skip

    @pytest.mark.parametrize(("backend", "dtype"), NUMERIC_DTYPES)
    def test_numeric(self, backend: Backend, dtype: DtypeName) -> None:
        r"""Treat exactly the nonzero elements as true."""
        xp = backend.namespace
        kind = bool if dtype == "bool" else int
        zero, one = kind(0), kind(1)
        # values, expected `all`, expected `any`
        cases = (
            ([one, one], True, True),
            ([zero, one], False, True),
            ([zero, zero], False, False),
        )
        for values, expected_all, expected_any in cases:
            array = make_array(values, backend, dtype=dtype)
            assert self.as_bool(xp.all(array)) is expected_all
            assert self.as_bool(xp.any(array)) is expected_any

    @pytest.mark.parametrize(("backend", "dtype"), FLOATING_DTYPES)
    def test_special_floats(self, backend: Backend, dtype: DtypeName) -> None:
        r"""Treat NaNs and infinities as true, and negative zero as false."""
        xp = backend.namespace
        nonzero = make_array([nan, inf, -inf], backend, dtype=dtype)
        zero = make_array([0.0, -0.0], backend, dtype=dtype)

        assert self.as_bool(xp.all(nonzero)) is True
        assert self.as_bool(xp.any(zero)) is False

    @pytest.mark.parametrize("axis", [None, (), 0, -1, (0,), (0, 2)])
    @pytest.mark.parametrize("keepdims", [False, True])
    @pytest.mark.parametrize("backend", Backend.IMPORTED)
    def test_multidimensional(
        self, backend: Backend, axis: Axis, *, keepdims: bool
    ) -> None:
        r"""Match NumPy over all supported axes."""
        data = np.arange(24).reshape(2, 3, 4) % 5
        array = torch.from_numpy(data) if backend == Backend.torch else data
        xp = array_namespace(array)

        for name in ("all", "any"):
            actual = getattr(xp, name)(array, axis=axis, keepdims=keepdims)
            expected = getattr(np, name)(data, axis=axis, keepdims=keepdims)
            assert xp.get_dtype(actual) == xp.bool
            np.testing.assert_array_equal(np.asarray(actual), expected, strict=False)
            assert tuple(actual.shape) == np.shape(expected)

    @pytest.mark.parametrize("axis", [None, (), 0, (0,)])
    @pytest.mark.parametrize("backend", Backend.NULLABLE)
    def test_tabular_axes(self, backend: Backend, axis: Axis) -> None:
        r"""Accept the axes of a one-dimensional array and reject `keepdims`."""
        xp = backend.namespace
        array = make_array([True, False], backend, dtype="bool")

        assert self.as_bool(xp.all(array, axis=axis)) is False
        assert self.as_bool(xp.any(array, axis=axis)) is True
        for reduce in (xp.all, xp.any):
            with pytest.raises(ValueError, match="keepdims=False"):
                reduce(array, axis=axis, keepdims=True)
            with pytest.raises(ValueError, match="Expected axis"):
                reduce(array, axis=1)


class TestNanReductions:
    @pytest.mark.parametrize("axis", [None, (), 0, -1, (0,), (0, 2)])
    @pytest.mark.parametrize("keepdims", [False, True])
    @pytest.mark.parametrize("backend", Backend.IMPORTED)
    def test_multidimensional_nan_reductions(
        self, backend: Backend, axis: Axis, keepdims: bool
    ) -> None:
        data = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
        data[0] = np.nan
        data[1, 0, 0] = np.nan
        array = torch.from_numpy(data) if backend == Backend.torch else data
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
    @pytest.mark.parametrize("backend", Backend.NULLABLE)
    def test_nan_reductions(self, backend: Backend, axis: Axis) -> None:
        r"""Return native scalars for all supported tabular axes."""
        values = get_sample(backend, "f64")
        finite_mask = py_is_finite(values)
        # Keep missing values in the input and omit infinities from both sides.
        keep = [
            finite is not False or nan_value is True
            for finite, nan_value in zip(finite_mask, py_is_nan(values), strict=True)
        ]
        array = make_array(list(compress(values, keep)), backend, dtype="f64")
        finite = list(compress(values, finite_mask))
        xp = array_namespace(array)
        kwargs = {"axis": axis, "keepdims": False}
        results = (
            (xp.nanmax(array, **kwargs), max(finite)),
            (xp.nanmin(array, **kwargs), min(finite)),
            (xp.nanmean(array, **kwargs), np.mean(finite)),
            (xp.nanstd(array, **kwargs), np.std(finite)),
            (xp.nanstd(array, correction=1, **kwargs), np.std(finite, correction=1)),
            (
                xp.nanstd(array, correction=0.5, **kwargs),
                np.std(finite, correction=0.5),
            ),
        )
        for result, expected in results:
            assert isinstance(result, (float, np.floating, pa.Scalar))
            assert float(result) == pytest.approx(expected)

    @pytest.mark.parametrize("backend", Backend.NULLABLE)
    def test_nan_reductions_reject_keepdims(self, backend: Backend) -> None:
        values = get_sample(backend, "f64")
        array = make_array(values, backend, dtype="f64")
        xp = array_namespace(array)
        for reduce in (xp.nanmax, xp.nanmin, xp.nanmean, xp.nanstd):
            with pytest.raises(ValueError, match="keepdims=False"):
                reduce(array, keepdims=True)

    @pytest.mark.parametrize("axis", [1, -1, (0, 0), (1,), (-1,)])
    @pytest.mark.parametrize("backend", Backend.NULLABLE)
    def test_nan_reductions_reject_invalid_axes(
        self, backend: Backend, axis: Axis
    ) -> None:
        values = get_sample(backend, "f64")
        array = make_array(values, backend, dtype="f64")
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
