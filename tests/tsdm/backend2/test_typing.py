r"""Static conformance checks for the backend namespaces."""

from typing import TYPE_CHECKING, assert_type

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import torch
from numpy.typing import NDArray

from tsdm.backend2 import array_namespace, numpy as np_backend, torch as pt_backend

if TYPE_CHECKING:
    from typing import Any

    from tsdm.backend2 import (
        pandas as pd_backend,
        polars as pl_backend,
        pyarrow as pa_backend,
    )
    from tsdm.backend2.protocols import SeriesNamespace

    _numpy: np_backend.Namespace = np_backend
    _torch: pt_backend.Namespace = pt_backend
    _pandas: pd_backend.Namespace = pd_backend
    _polars: pl_backend.Namespace = pl_backend
    _pyarrow: pa_backend.Namespace = pa_backend

    def _check_series_data_types[A, DataType, Device, Scalar](
        namespace: SeriesNamespace[A, Any, DataType, Device, Scalar],
        array: A,
        value: Scalar,
        device: Device | None,
        /,
    ) -> None:
        assert_type(namespace.data_types.float32, DataType)
        assert_type(namespace.data_types.timestamp_ms_utc, DataType)
        assert_type(namespace.full_like(array, value, device=device), A)


def test_numpy_dispatch() -> None:
    array = np.array([1, 2, 3], dtype=np.int64)
    xp = array_namespace(array)
    assert_type(xp.drop_null(array), NDArray[np.int64])
    assert_type(xp.isdtype(array.dtype, "integral"), bool)
    assert_type(array.device, np_backend.Device)
    assert_type(xp.data_types.float32(0), np.float32)


def test_torch_dispatch() -> None:
    tensor = torch.tensor([1, 2, 3])
    xp = array_namespace(tensor)
    assert_type(xp.unique_values(tensor), torch.Tensor)
    _torch_dtype: type[pt_backend.DType] = xp.dtype
    assert_type(xp.data_types.float32, pt_backend.DType)
    assert_type(tensor.device, pt_backend.Device)


def test_pandas_dispatch() -> None:
    series = pd.Series([1, 2, 3])
    xp = array_namespace(series)
    assert_type(xp.abs(series), pd.Series)


def test_polars_dispatch() -> None:
    series = pl.Series([1, 2, 3])
    xp = array_namespace(series)
    assert_type(xp.abs(series), pl.Series)
    assert_type(xp.data_types.float32(), pl.Float32)
    assert_type(xp.data_types.duration_ms, pl.Duration)


def test_pyarrow_dispatch() -> None:
    array = pa.array([1, 2, 3])
    xp = array_namespace(array)
    assert_type(xp.abs(array), pa.Array)
