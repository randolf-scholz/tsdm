r"""Static conformance checks for the backend namespaces."""

__all__ = [
    "test_numpy_dispatch",
    "test_pandas_dispatch",
    "test_polars_dispatch",
    "test_pyarrow_dispatch",
    "test_torch_dispatch",
]

from typing import TYPE_CHECKING, assert_type

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import torch
from numpy.typing import NDArray

from tsdm.backend2 import array_namespace, numpy as np_backend, torch as pt_backend
from tsdm.backend2.protocols import ExtendedDataTypes

if TYPE_CHECKING:
    from tsdm.backend2 import (
        polars as pl_backend,
        pyarrow as pa_backend,
    )
    from tsdm.backend2.pandas import (
        arrow as pd_arrow_backend,
        numpy as pd_numpy_backend,
    )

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
        assert_type(namespace.astype(array, namespace.data_types.int16), NDArray)


def test_numpy_dispatch() -> None:
    array = np.array([1, 2, 3], dtype=np.int64)
    xp = array_namespace(array)
    assert_type(xp.drop_null(array), NDArray[np.int64])
    assert_type(xp.isdtype(array.dtype, "integral"), bool)
    assert_type(array.device, np_backend.Device)
    assert_type(xp.data_types.float32, np.dtype[np.float32])


def test_torch_dispatch() -> None:
    tensor = torch.tensor([1, 2, 3])
    xp = array_namespace(tensor)
    assert_type(xp.unique_values(tensor), torch.Tensor)
    assert_type(xp.data_types.float32, torch.dtype)
    assert_type(tensor.device, pt_backend.Device)


def test_pandas_dispatch() -> None:
    series = pd.Series([1, 2, 3])
    xp = array_namespace(series)
    assert_type(xp.abs(series), pd.Series)


def test_polars_dispatch() -> None:
    series = pl.Series([1, 2, 3])
    xp = array_namespace(series)
    assert_type(xp.abs(series), pl.Series)
    assert_type(xp.data_types.float32, pl.Float32)
    assert_type(xp.data_types.duration_ms, pl.Duration)


def test_pyarrow_dispatch() -> None:
    array = pa.array([1, 2, 3])
    xp = array_namespace(array)
    assert_type(xp.abs(array), pa.Array)
