r"""Static conformance checks for the backend namespaces."""

__all__ = [
    "test_numpy_dispatch",
    "test_pandas_dispatch",
    "test_polars_dispatch",
    "test_pyarrow_dispatch",
    "test_torch_dispatch",
]

from collections.abc import Callable as Fn, Iterable
from typing import TYPE_CHECKING, assert_type, cast, get_protocol_members
from unittest.mock import Mock

import array_api_strict as xps
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import torch
from numpy.typing import NDArray

from tsdm.backend2 import array_namespace, numpy as np_backend, torch as pt_backend
from tsdm.backend2.abstract import (
    ArrayAPI_DataTypeKernels,
    ArrayAPI_DataTypes,
    ArrayAPI_Kernels,
    DataTypeKernels,
    NumericalDataTypes,
)

if TYPE_CHECKING:
    from array_api_strict._array_object import Array


class Checker:
    def __init__(self, overrides: Iterable[str], /) -> None:
        self.overrides = set(overrides)

    def __call__[**P, R](self, name: str, _ref: Fn[P, R], /) -> Fn[[Fn[P, R]], None]:
        self.overrides.remove(name)
        return cast("Fn[[Fn[P, R]], None]", lambda _impl: None)


class TestAPI_Compatible:
    r"""Test that the backend API is compatible with the array API."""

    def test_api_kernels(self) -> None:
        r"""Test that our API is compatible with the array API."""
        api = cast("ArrayAPI_Kernels[Array]", Mock(spec_set=ArrayAPI_Kernels))

        checker = Checker(get_protocol_members(ArrayAPI_Kernels))

        # static typing checks that check that our api is compatible with the array api
        checker("abs", xps.abs)(api.abs)
        checker("all", xps.all)(api.all)
        checker("any", xps.any)(api.any)
        checker("asarray", xps.asarray)(api.asarray)
        checker("astype", xps.astype)(api.astype)
        checker("broadcast_arrays", xps.broadcast_arrays)(api.broadcast_arrays)
        checker("broadcast_to", xps.broadcast_to)(api.broadcast_to)
        checker("clip", xps.clip)(api.clip)
        checker("concat", xps.concat)(api.concat)
        checker("equal", xps.equal)(api.equal)
        checker("full_like", xps.full_like)(api.full_like)
        checker("isdtype", xps.isdtype)(api.isdtype)
        checker("isfinite", xps.isfinite)(api.isfinite)
        checker("isinf", xps.isinf)(api.isinf)
        checker("isnan", xps.isnan)(api.isnan)
        checker("maximum", xps.maximum)(api.maximum)
        checker("minimum", xps.minimum)(api.minimum)
        checker("not_equal", xps.not_equal)(api.not_equal)
        checker("ones_like", xps.ones_like)(api.ones_like)
        checker("result_type", xps.result_type)(api.result_type)
        checker("sign", xps.sign)(api.sign)
        checker("where", xps.where)(api.where)
        checker("zeros_like", xps.zeros_like)(api.zeros_like)
        assert not checker.overrides, f"forgot to check {checker.overrides}"

    def test_dtype_kernels(self) -> None:
        r"""Test that our API is compatible with the array API."""
        api = cast("ArrayAPI_DataTypeKernels", Mock(spec_set=ArrayAPI_DataTypeKernels))

        checker = Checker(get_protocol_members(ArrayAPI_DataTypeKernels))

        # static typing checks that check that our api is compatible with the array api
        checker("isdtype", xps.isdtype)(api.isdtype)
        checker("result_type", xps.result_type)(api.result_type)

        assert not checker.overrides, f"forgot to check {checker.overrides}"


if TYPE_CHECKING:
    from tsdm.backend2 import (
        polars as pl_backend,
        pyarrow as pa_backend,
    )
    from tsdm.backend2.dtypes import Kind
    from tsdm.backend2.pandas import (
        numpy_nullable as pd_numpy_backend,
        pyarrow as pd_arrow_backend,
    )

    _numpy_dtypes: ArrayAPI_DataTypes[np.dtype] = np_backend.DataTypes
    _torch_dtypes: ArrayAPI_DataTypes[torch.dtype] = pt_backend.DataTypes
    _polars_dtypes: ArrayAPI_DataTypes[pl.DataType] = pl_backend.DataTypes
    _pyarrow_dtypes: ArrayAPI_DataTypes[pa.DataType] = pa_backend.DataTypes
    _pandas_arrow_dtypes: ArrayAPI_DataTypes[pd_arrow_backend.DataType] = (
        pd_arrow_backend.DataTypes
    )
    _pandas_numpy_dtypes: ArrayAPI_DataTypes[pd_numpy_backend.DataType] = (
        pd_numpy_backend.DataTypes
    )
    _numpy: np_backend.NamespaceType = np_backend
    _torch: pt_backend.NamespaceType = pt_backend
    _pandas_arrow: pd_arrow_backend.NamespaceType = pd_arrow_backend
    _pandas_numpy: pd_numpy_backend.NamespaceType = pd_numpy_backend
    _polars: pl_backend.NamespaceType = pl_backend
    _pyarrow: pa_backend.NamespaceType = pa_backend

    assert_type(_torch.DataTypes.float32, pt_backend.DataType)

    def _check_dtype_registry(
        xp: DataTypeKernels[np.ndarray, np.dtype],
        registry: NumericalDataTypes[np.dtype],
    ) -> None:
        assert_type(xp.get_dtype(None), None)
        assert_type(xp.get_dtype("i16"), np.dtype)
        assert_type(xp.get_kind("i16"), Kind)
        assert_type(xp.isdtype("i16", "integral"), bool)
        assert_type(xp.result_type(registry.int8, registry.int16), np.dtype)

    def _check_numpy_data_types(
        namespace: np_backend.NamespaceType, array: NDArray, /
    ) -> None:
        assert_type(namespace.DataTypes.timestamp_ms, np.dtype)
        assert_type(namespace.astype(array, namespace.DataTypes.i16), NDArray)


def test_numpy_dispatch() -> None:
    array = np.array([1, 2, 3], dtype=np.int64)
    xp = array_namespace(array)
    assert_type(xp.drop_null(array), NDArray[np.int64])
    assert_type(xp.isdtype(array.dtype, "integral"), bool)
    assert_type(array.device, np_backend.DeviceType)
    assert_type(xp.DataTypes.f32, np.dtype[np.float32])
    assert_type(xp.get_dtype(array), np.dtype)
    assert_type(xp.get_dtype(None), None)


def test_torch_dispatch() -> None:
    tensor = torch.tensor([1, 2, 3])
    xp = array_namespace(tensor)
    assert_type(xp.unique_values(tensor), torch.Tensor)
    assert_type(xp.DataTypes.f32, torch.dtype)
    assert_type(tensor.device, pt_backend.DeviceType)
    assert_type(xp.get_dtype("f32"), torch.dtype)
    assert_type(xp.get_dtype(None), None)


def test_pandas_dispatch() -> None:
    numpy_series = pd.Series([1, 2, 3], dtype="Int64")
    numpy_xp = array_namespace(numpy_series)
    assert_type(numpy_xp.abs(numpy_series), pd.Series)
    assert numpy_xp.get_dtype("i64") == numpy_series.dtype
    assert numpy_xp.isdtype("i64", numpy_series.dtype)

    arrow_series = pd.Series([1, 2, 3], dtype="int64[pyarrow]")
    arrow_xp = array_namespace(arrow_series)
    assert_type(arrow_xp.abs(arrow_series), pd.Series)
    assert arrow_xp.get_dtype("i64") == arrow_series.dtype
    assert arrow_xp.isdtype("i64", arrow_series.dtype)
    assert arrow_xp.DataTypes is not numpy_xp.DataTypes
    assert not arrow_xp.isdtype(arrow_series.dtype, numpy_series.dtype)


def test_polars_dispatch() -> None:
    series = pl.Series([1, 2, 3])
    xp = array_namespace(series)
    assert_type(xp.abs(series), pl.Series)
    assert_type(xp.DataTypes.f32, pl.Float32)
    assert_type(xp.DataTypes.duration_ms, pl.Duration)


def test_pyarrow_dispatch() -> None:
    array = pa.array([1, 2, 3])
    xp = array_namespace(array)
    assert_type(xp.abs(array), pa.Array)
    assert_type(xp.i64, pa.DataType)
    assert_type(xp.get_dtype("i64"), pa.DataType)
    assert xp.isdtype("i64", array.type)
