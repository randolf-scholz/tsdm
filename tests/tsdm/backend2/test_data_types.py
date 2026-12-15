__all__ = [
    "TestGetDType",
    "TestIsDType",
    "TestMissingValueSupport",
    "TestPandasDataTypes",
    "TestTemporalTypes",
]

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
import torch
from pandas.api.types import pandas_dtype

from tsdm.backend2 import (
    array_namespace,
    numpy as np_backend,
    polars as pl_backend,
    pyarrow as pa_backend,
    torch as torch_backend,
)
from tsdm.backend2.abstract import ArrayAPI_Extension
from tsdm.backend2.dtypes import DataTypesMeta, DTypeError, Kind
from tsdm.backend2.pandas import (
    numpy_nullable as pd_numpy_backend,
    pyarrow as pd_arrow_backend,
)

from .fixtures import (
    Backend,
    DTypes,
    get_dtype,
    get_namespace,
    get_sample,
    make_array,
)


class TestGetDType:
    NUMPY_SCALARS = {
        "float32": np.float32(1.0),
        "datetime64-us": np.datetime64("NaT", "us"),
        "string-with-dtype-name": np.str_("f64"),
    }

    UNAVAILABLE_DTYPES = {
        f"{Backend.numpy}-null": (Backend.numpy, "null"),
        f"{Backend.pandas_numpy_nullable}-null": (
            Backend.pandas_numpy_nullable,
            "null",
        ),
    }

    CASES = {
        Backend.numpy: ("timestamp_ns", "datetime64[ns]"),
        Backend.torch: ("f64", "torch.double"),
        Backend.polars: ("i16", "Int16"),
        Backend.pyarrow: ("f64", "double"),
        Backend.pandas_numpy_nullable: ("i16", "Int16"),
        Backend.pandas_pyarrow: ("i16", "int16[pyarrow]"),
    }

    @pytest.mark.parametrize("backend", CASES)
    def test_get_dtype(self, backend: Backend) -> None:
        r"""Resolve dtypes through the selected namespace."""
        name, native_name = self.CASES[backend]
        values = get_sample(backend, name)
        array = make_array(values, backend, dtype=name)
        xp = array_namespace(array)
        dtype = xp.DataTypes[name]
        assert xp.get_dtype is xp.DataTypes.get_dtype
        assert xp.get_dtype(None) is None
        assert xp.get_dtype(dtype) is dtype
        assert xp.get_dtype(array) == dtype
        assert xp.get_dtype(name) == dtype
        actual = xp.get_dtype(native_name)
        assert isinstance(actual, type(dtype))
        assert actual == dtype

        with pytest.raises(
            DTypeError, match=r"^Could not resolve dtype from 'not_a_dtype'\.$"
        ):
            xp.get_dtype("not_a_dtype")

    @pytest.mark.parametrize("case", NUMPY_SCALARS)
    def test_numpy_scalar(self, case: str) -> None:
        r"""Preserve a NumPy scalar's dtype, including its unit or string length."""
        scalar = self.NUMPY_SCALARS[case]
        assert np_backend.get_dtype(scalar) == scalar.dtype

    @pytest.mark.parametrize("case", UNAVAILABLE_DTYPES)
    def test_explicitly_unavailable_dtype(self, case: str) -> None:
        r"""Reject an explicit missing dtype even when its name is exported."""
        backend, name = self.UNAVAILABLE_DTYPES[case]
        xp = get_namespace(backend)
        assert getattr(xp, name, None) is None
        with pytest.raises(DTypeError, match=name):
            xp.get_dtype(name)

    @pytest.mark.parametrize("name", ["c64", "c128"])
    @pytest.mark.parametrize("backend", Backend)
    def test_complex_dtype(self, backend: Backend, name: str) -> None:
        r"""Resolve native complex dtypes and reject explicitly unavailable ones."""
        xp = get_namespace(backend)
        dtype = getattr(xp, name)

        match backend:
            case (
                Backend.polars
                | Backend.pyarrow
                | Backend.pandas_pyarrow
                | Backend.pandas_numpy_nullable
            ):
                assert dtype is None
                with pytest.raises(DTypeError, match=name):
                    xp.get_dtype(name)
            case _:
                assert dtype is not None
                assert name not in xp.DataTypes
                assert xp.get_dtype(name) is dtype
                array = xp.asarray([1 + 2j], dtype=dtype)
                assert xp.get_dtype(array) == dtype


class TestIsDType:
    CASES: list[tuple[str, str | Kind | tuple[str | Kind, ...], bool]] = [
        ("bool", "bool", True),
        ("bool", "numeric", False),
        ("i16", "signed integer", True),
        ("int16", "i", True),
        ("i16", "unsigned integer", False),
        ("u16", "integral", True),
        ("uint16", "signed integer", False),
        ("float32", "real floating", True),
        ("f32", "complex floating", False),
        ("f32", Kind.FLOATING, True),
        ("u16", Kind.INT | Kind.FLOAT, False),
        ("i16", ("real floating", Kind.INTEGRAL), True),
        ("f32", ("integral", "bool"), False),
        ("f32", (), False),
    ]

    @pytest.mark.parametrize("backend", Backend)
    def test_namespace_export(self, backend: Backend) -> None:
        r"""Expose the registry's predicate through each backend namespace."""
        xp = get_namespace(backend)
        registry = xp.DataTypes
        assert isinstance(registry, DataTypesMeta)
        assert xp.isdtype == registry.isdtype

    @pytest.mark.parametrize("backend", Backend)
    @pytest.mark.parametrize("case", CASES)
    def test_isdtype(
        self,
        backend: Backend,
        case: tuple[str, str | Kind | tuple[str | Kind, ...], bool],
    ) -> None:
        r"""Match dtype names and native dtype objects across registries."""
        dtype_name, kind, expected = case
        registry = get_namespace(backend).DataTypes
        assert isinstance(registry, DataTypesMeta)
        dtype = registry[dtype_name]
        assert registry.isdtype(dtype_name, kind) is expected
        assert registry.isdtype(dtype, kind) is expected

    @pytest.mark.parametrize("backend", Backend)
    def test_native_dtype_target(self, backend: Backend) -> None:
        r"""Match native dtype objects by equality."""
        registry = get_namespace(backend).DataTypes
        assert isinstance(registry, DataTypesMeta)
        assert registry.isdtype("i16", registry["int16"])
        assert not registry.isdtype("i16", registry["i32"])

    @pytest.mark.parametrize("backend", Backend)
    @pytest.mark.parametrize("name", ["i16", "int16"])
    def test_kind_rejects_dtype_names(self, backend: Backend, name: str) -> None:
        r"""Reject dtype aliases supplied as kind names, including in tuples."""
        registry = get_namespace(backend).DataTypes
        assert isinstance(registry, DataTypesMeta)
        with pytest.raises(ValueError, match=name):
            registry.isdtype("i16", name)
        with pytest.raises(ValueError, match=name):
            registry.isdtype("i16", ("real floating", name))

    @pytest.mark.parametrize("backend", Backend)
    def test_unknown_dtype_name(self, backend: Backend) -> None:
        r"""Reject a dtype name absent from the registry."""
        registry = get_namespace(backend).DataTypes
        assert isinstance(registry, DataTypesMeta)
        with pytest.raises(DTypeError, match="not_a_dtype"):
            registry.isdtype("not_a_dtype", "numeric")


class TestMissingValueSupport:
    CASES: dict[str, tuple[ArrayAPI_Extension, object, bool, bool]] = {
        "numpy-int": (np_backend, np.dtype("int64"), False, False),
        "numpy-float": (np_backend, np.dtype("float64"), False, True),
        "numpy-complex": (np_backend, np.dtype("complex128"), False, True),
        "numpy-timestamp": (np_backend, np.dtype("datetime64[ns]"), False, True),
        "numpy-duration": (np_backend, np.dtype("timedelta64[ns]"), False, True),
        "torch-bool": (torch_backend, torch.bool, False, False),
        "torch-int": (torch_backend, torch.int64, False, False),
        "torch-float": (torch_backend, torch.bfloat16, False, True),
        "torch-complex": (torch_backend, torch.complex64, False, True),
        "torch-float4": (torch_backend, torch.float4_e2m1fn_x2, False, False),
        "pandas-numpy-int": (pd_numpy_backend, np.dtype("int64"), False, False),
        "pandas-numpy-float": (pd_numpy_backend, np.dtype("float64"), False, True),
        "pandas-nullable-int": (pd_numpy_backend, pd.Int64Dtype(), True, False),
        "pandas-nullable-float": (pd_numpy_backend, pd.Float64Dtype(), True, True),
        "pandas-numpy-timestamp": (pd_numpy_backend, "datetime64[ns]", False, True),
        "pandas-numpy-timestamp-utc": (
            pd_numpy_backend,
            "datetime64[ns, UTC]",
            False,
            True,
        ),
        "pandas-category": (pd_numpy_backend, pd.CategoricalDtype(), True, False),
        "pandas-int-interval": (pd_numpy_backend, "interval[int64]", False, False),
        "pandas-sparse-int": (pd_numpy_backend, pd.SparseDtype("int64"), False, False),
        "pandas-sparse-nullable-int": (
            pd_numpy_backend,
            pd.SparseDtype("int64", float("nan")),
            True,
            False,
        ),
        "pandas-sparse-float": (
            pd_numpy_backend,
            pd.SparseDtype("float64"),
            False,
            True,
        ),
        "pandas-arrow-int": (pd_arrow_backend, "int64[pyarrow]", True, False),
        "pandas-arrow-float": (pd_arrow_backend, "float64[pyarrow]", True, True),
        "pandas-arrow-timestamp": (
            pd_arrow_backend,
            "timestamp[ns][pyarrow]",
            True,
            False,
        ),
        "pandas-arrow-duration": (
            pd_arrow_backend,
            "duration[ns][pyarrow]",
            True,
            False,
        ),
        "polars-int": (pl_backend, pl.Int64, True, False),
        "polars-float": (pl_backend, pl.Float64, True, True),
        "polars-timestamp": (pl_backend, pl.Datetime("ns", "UTC"), True, False),
        "pyarrow-int": (pa_backend, pa.int64(), True, False),
        "pyarrow-float": (pa_backend, pa.float16(), True, True),
        "pyarrow-float-alias": (pa_backend, "double", True, True),
        "pyarrow-timestamp": (pa_backend, pa.timestamp("ns"), True, False),
    }

    NULL_DTYPE_CASES = {
        f"{backend}-{name}": (backend, name)
        for backend in Backend
        if get_dtype(backend, "null") is not None
        for name in DTypes
        if get_dtype(backend, name) is not None
    }

    @pytest.mark.parametrize("case", NULL_DTYPE_CASES)
    def test_null_dtype_compatibility(self, case: str) -> None:
        r"""Check that each dtype can store nulls and keeps its type in promotion."""
        backend, name = self.NULL_DTYPE_CASES[case]
        xp = get_namespace(backend)
        dtype = xp.get_dtype(name)
        null = xp.get_dtype("null")
        assert xp.supports_null(dtype)
        actual = xp.result_type(dtype, null)
        assert actual == dtype

    @pytest.mark.parametrize("case", CASES)
    def test_supports_null(self, case: str) -> None:
        r"""Identify dtypes with a stored null representation."""
        xp, dtype, expected, _ = self.CASES[case]
        assert xp.supports_null(dtype) is expected

    @pytest.mark.parametrize("case", CASES)
    def test_supports_nan(self, case: str) -> None:
        r"""Identify dtypes with a numeric NaN or native temporal NaT."""
        xp, dtype, _, expected = self.CASES[case]
        assert xp.supports_nan(dtype) is expected


class TestPandasDataTypes:
    ARROW_DTYPES = {
        "bool": "bool[pyarrow]",
        "i16": "int16[pyarrow]",
        "u64": "uint64[pyarrow]",
        "f32": "float32[pyarrow]",
        "f64": "float64[pyarrow]",
    }
    NUMPY_DTYPES = {
        "bool": "boolean",
        "i16": "Int16",
        "u64": "UInt64",
        "f32": "Float32",
        "f64": "Float64",
    }
    PANDAS_DTYPES = {
        "int16": NUMPY_DTYPES,
        "Int16": NUMPY_DTYPES,
        "int16[pyarrow]": ARROW_DTYPES,
    }

    @pytest.mark.parametrize("input_dtype", PANDAS_DTYPES)
    def test_pandas_default_dtypes(self, input_dtype: str) -> None:
        r"""Use the default dtypes for the storage family of the input values."""
        series = pd.Series(
            [1, 2, 3], dtype=input_dtype, index=["a", "b", "c"], name="x"
        )
        xp = array_namespace(series)
        for name, expected_dtype in self.PANDAS_DTYPES[input_dtype].items():
            dtype = getattr(xp, name)
            assert dtype is getattr(xp, name)
            actual = xp.zeros_like(series, dtype=dtype)
            assert actual.dtype == pandas_dtype(expected_dtype)
            nulls = xp.full_like(actual, None)
            assert nulls.dtype == actual.dtype
            expected = xp.ones_like(series, dtype=xp.bool)
            pd.testing.assert_series_equal(xp.is_null(nulls), expected)

    @pytest.mark.parametrize("input_dtype", PANDAS_DTYPES)
    def test_pandas_nan_mask_dtype(self, input_dtype: str) -> None:
        r"""Preserve labels and use the namespace boolean dtype for NaN masks."""
        series = pd.Series([1], dtype=input_dtype, index=["a"], name="x")
        xp = array_namespace(series)
        expected = xp.zeros_like(series, dtype=xp.bool, name=series.name)
        pd.testing.assert_series_equal(xp.isnan(series), expected)


class TestTemporalTypes:
    TEMPORAL_DTYPES = {
        "duration_ms": pa.duration("ms"),
        "duration_us": pa.duration("us"),
        "duration_ns": pa.duration("ns"),
        "timestamp_ms": pa.timestamp("ms"),
        "timestamp_us": pa.timestamp("us"),
        "timestamp_ns": pa.timestamp("ns"),
        "timestamp_ms_utc": pa.timestamp("ms", tz="UTC"),
        "timestamp_us_utc": pa.timestamp("us", tz="UTC"),
        "timestamp_ns_utc": pa.timestamp("ns", tz="UTC"),
    }

    @pytest.mark.parametrize(
        "backend", [Backend.pandas_pyarrow, Backend.polars, Backend.pyarrow]
    )
    @pytest.mark.parametrize("name", TEMPORAL_DTYPES)
    def test_temporal_dtype(self, backend: Backend, name: str) -> None:
        r"""Preserve the unit, timezone, and validity of temporal data."""
        arrow_dtype = self.TEMPORAL_DTYPES[name]
        data = pa.array([1, 0, None], type=arrow_dtype)
        mask = pa.array([True, False, None], type=pa.bool_())
        match backend:
            case Backend.pandas_pyarrow:
                condition = pd.Series(mask, dtype="bool[pyarrow]")
                expected = pd.Series(data, dtype=pd.ArrowDtype(arrow_dtype))
            case Backend.polars:
                condition = pl.Series(mask)
                expected = pl.Series(data)
            case Backend.pyarrow:
                condition = mask
                expected = data
            case _:
                raise ValueError(f"Unknown backend {backend!r}")

        xp = array_namespace(condition)
        dtype = getattr(xp, name)
        assert dtype is getattr(xp, name)
        assert dtype == xp.get_dtype(expected)

        zeros = xp.zeros_like(condition, dtype=dtype)
        ones = xp.ones_like(condition, dtype=dtype)
        assert xp.array_equal(xp.where(condition, ones, zeros), expected)
        nulls = xp.full_like(expected, None, dtype=dtype)
        assert list(map(bool, xp.is_null(nulls))) == [True, True, True]

        assert xp.array_equal(xp.drop_nan(expected), expected)
        assert xp.array_equal(xp.drop_null(expected), expected[:2])
