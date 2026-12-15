r"""Dtype resolution and promotion shared by the pandas backends."""

__all__ = [
    "astype",
    "asarray",
    "result_type",
    "get_dtype",
]

from copy import deepcopy
from typing import Any, overload

import pandas as pd
from pandas import Index, Series
from pandas.core.dtypes.cast import find_common_type
from pandas.core.dtypes.common import is_object_dtype
from pandas.core.dtypes.inference import is_scalar

from tsdm.backend2.dtypes import DataTypesMeta, DTypeError, Kind

from .aliases import Device, DType, DTypeArg
from .common import _backend_name, _select_dtype_backend, _to_nullable, broadcast_to


@overload
def get_dtype(arg: None, /, *, dtype_backend: DataTypesMeta[DType]) -> None: ...
@overload
def get_dtype(
    arg: Series | DTypeArg, /, *, dtype_backend: DataTypesMeta[DType]
) -> DType: ...
def get_dtype(
    arg: Series | DTypeArg | None, /, *, dtype_backend: DataTypesMeta[DType]
) -> DType | None:
    r"""Resolve a pandas dtype, using the given registry for shorthand names."""
    if arg is None:
        return None
    if isinstance(arg, str):
        return dtype_backend(arg)
    if isinstance(arg, Series):
        return dtype_backend(arg.dtype)
    return dtype_backend(arg)


def result_type(
    *arrays_and_dtypes: Series | DType,
    dtype_backend: DataTypesMeta[DType],
) -> DType:
    r"""Return the common dtype for operands from a single pandas dtype catalog."""
    if not arrays_and_dtypes:
        raise ValueError("no types given")

    raw_dtypes = [s.dtype if isinstance(s, Series) else s for s in arrays_and_dtypes]

    for dtype in raw_dtypes:
        actual_backend = _select_dtype_backend(dtype)
        if actual_backend != dtype_backend:
            actual_name = _backend_name(actual_backend)
            expected_name = _backend_name(dtype_backend)
            msg = f"Expected dtype_backend={expected_name}, got {actual_name}"
            raise DTypeError(msg)

    dtypes = [dtype_backend(dtype) for dtype in raw_dtypes]
    kinds = [dtype_backend.get_kind(dtype) for dtype in dtypes]

    non_null_kinds = set(kinds) - {Kind.NULL}

    if (
        {Kind.BOOL}
        < non_null_kinds
        <= {Kind.BOOL, Kind.INT, Kind.UINT, Kind.FLOAT, Kind.COMPLEX}
    ):
        dtypes = [
            dtype
            for dtype, kind in zip(dtypes, kinds, strict=True)
            if kind != Kind.BOOL
        ]

    result_dtype = find_common_type(dtypes)
    if is_object_dtype(result_dtype):
        raise DTypeError(f"Pandas found no supported common dtype for {dtypes!r}.")
    return result_dtype


@pd.option_context("future.distinguish_nan_and_na", True)
def astype(
    x: Series,
    dtype: DTypeArg,
    /,
    *,
    dtype_backend: DataTypesMeta[DType],
    copy: bool = True,
    device: Device | None = None,
) -> Series:
    r"""Cast a series while preserving its index and name.

    Resolve dtype names using `dtype_backend`. Cast between Arrow dtypes
    using PyArrow directly.
    """
    if not copy or device is not None:
        raise NotImplementedError("pandas astype requires copy=True and device=None.")

    target_dtype = get_dtype(dtype, dtype_backend=dtype_backend)
    if isinstance(target_dtype, pd.ArrowDtype) and isinstance(
        values := x.array, pd.arrays.ArrowExtensionArray
    ):
        casted = values.__arrow_array__().cast(target_dtype.pyarrow_dtype, safe=False)
        result = Series(casted, dtype=target_dtype, index=x.index, name=x.name)
        result.attrs = deepcopy(x.attrs)
        result.flags.allows_duplicate_labels = x.flags.allows_duplicate_labels
        return result

    return x.astype(target_dtype)


@pd.option_context("future.distinguish_nan_and_na", True)
def asarray(
    obj: Any,
    /,
    *,
    dtype_backend: DataTypesMeta[DType],
    name: str | None = None,
    index: Index | None = None,
    dtype: DType | None = None,
    device: Device | None = None,
    copy: bool | None = None,
) -> Series:
    r"""Convert input to a Series, using `dtype_backend` for dtype inference."""
    if device is not None:
        raise NotImplementedError(
            "pandas asarray requires copy!=False and device=None."
        )

    if obj is None or obj is pd.NA:
        # None: pandas creates zero element series
        obj = pd.NA
        if dtype is None:
            backend = _select_dtype_backend(dtype_backend)
            dtype = backend.get("null")
            if dtype is None:
                # NumPy-backed pandas has no dedicated null dtype.
                dtype = backend("f64")
    if obj is pd.NaT and dtype is None:
        # pd.NaT: used as NaN value for both datetime and timedelta.
        raise DTypeError(f"Explicit dtype required for singleton '{obj}'.")
    if isinstance(obj, Series):
        series = Series(obj, dtype=dtype, copy=copy, name=name)
        return series if index is None else broadcast_to(series, index)
    if dtype is not None:
        return Series(obj, dtype=dtype, copy=copy, index=index, name=name)

    backend = _select_dtype_backend(dtype_backend)
    if isinstance(obj, (list, tuple, range)) or is_scalar(obj):
        values = [obj] if is_scalar(obj) else obj
        # Infer with nullable dtypes before construction can coerce integers with nulls to float.
        dtype = pd.array(values).dtype
        if isinstance(dtype, pd.StringDtype):
            dtype = backend("string")
    series = Series(obj, dtype=dtype, copy=copy, index=index, name=name)
    if is_object_dtype(series.dtype) and series.isna().all():
        missing_dtype = backend.get("null")
        return series.astype(backend("f64") if missing_dtype is None else missing_dtype)
    return _to_nullable(series, dtype_backend=backend)
