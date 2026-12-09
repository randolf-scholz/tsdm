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
from tsdm.backend2.protocols import (
    ArrayAPI_DataTypes,
    ArrayAPI_Overrides,
    ExtendedDataTypes,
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

    def test_api(self) -> None:
        r"""Test that our API is compatible with the array API."""
        api = cast("ArrayAPI_Overrides[Array]", Mock(spec_set=ArrayAPI_Overrides))

        overrides = get_protocol_members(ArrayAPI_Overrides) - get_protocol_members(
            ArrayAPI_DataTypes
        )
        checker = Checker(overrides)

        # static typing checks that check that our api is compatible with the array api
        checker("abs", xps.abs)(api.abs)
        checker("asarray", xps.asarray)(api.asarray)
        checker("astype", xps.astype)(api.astype)
        checker("broadcast_arrays", xps.broadcast_arrays)(api.broadcast_arrays)
        checker("broadcast_to", xps.broadcast_to)(api.broadcast_to)
        checker("clip", xps.clip)(api.clip)
        checker("concat", xps.concat)(api.concat)
        checker("full_like", xps.full_like)(api.full_like)
        checker("isfinite", xps.isfinite)(api.isfinite)
        checker("isinf", xps.isinf)(api.isinf)
        checker("isnan", xps.isnan)(api.isnan)
        checker("ones_like", xps.ones_like)(api.ones_like)
        checker("result_type", xps.result_type)(api.result_type)
        checker("where", xps.where)(api.where)
        checker("zeros_like", xps.zeros_like)(api.zeros_like)
        assert not checker.overrides, f"forgot to check {checker.overrides}"


if TYPE_CHECKING:
    from tsdm.backend2 import (
        polars as pl_backend,
        pyarrow as pa_backend,
    )
    from tsdm.backend2.pandas import (
        arrow as pd_arrow_backend,
        numpy as pd_numpy_backend,
    )

    _: ArrayAPI_Overrides[Array] = xps
    _data_types: ExtendedDataTypes[np.dtype] = np_backend.data_types
    _numpy: np_backend.Namespace = np_backend
    _torch: pt_backend.Namespace = pt_backend
    _pandas_arrow: pd_arrow_backend.Namespace = pd_arrow_backend
    _pandas_numpy: pd_numpy_backend.Namespace = pd_numpy_backend
    _polars: pl_backend.Namespace = pl_backend
    _pyarrow: pa_backend.Namespace = pa_backend

    assert_type(_torch.data_types.float32, pt_backend.DType)

    def _check_numpy_data_types(
        namespace: np_backend.Namespace, array: NDArray, /
    ) -> None:
        assert_type(namespace.data_types.timestamp_ms, np.dtype)
        assert_type(namespace.astype(array, namespace.data_types.i16), NDArray)


def test_numpy_dispatch() -> None:
    array = np.array([1, 2, 3], dtype=np.int64)
    xp = array_namespace(array)
    assert_type(xp.drop_null(array), NDArray[np.int64])
    assert_type(xp.isdtype(array.dtype, "integral"), bool)
    assert_type(array.device, np_backend.Device)
    assert_type(xp.data_types.f32, np.dtype[np.float32])
    assert_type(xp.get_dtype(array), np.dtype)
    assert_type(xp.get_dtype(None), None)


def test_torch_dispatch() -> None:
    tensor = torch.tensor([1, 2, 3])
    xp = array_namespace(tensor)
    assert_type(xp.unique_values(tensor), torch.Tensor)
    assert_type(xp.data_types.f32, torch.dtype)
    assert_type(tensor.device, pt_backend.Device)
    assert_type(xp.get_dtype("f32"), torch.dtype)
    assert_type(xp.get_dtype(None), None)


def test_pandas_dispatch() -> None:
    series = pd.Series([1, 2, 3])
    xp = array_namespace(series)
    assert_type(xp.abs(series), pd.Series)


def test_polars_dispatch() -> None:
    series = pl.Series([1, 2, 3])
    xp = array_namespace(series)
    assert_type(xp.abs(series), pl.Series)
    assert_type(xp.data_types.f32, pl.Float32)
    assert_type(xp.data_types.duration_ms, pl.Duration)


def test_pyarrow_dispatch() -> None:
    array = pa.array([1, 2, 3])
    xp = array_namespace(array)
    assert_type(xp.abs(array), pa.Array)
