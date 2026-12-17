__all__ = [
    "asarray",
    "astype",
    "broadcast_arrays",
    "broadcast_to",
    "get_dtype",
    "is_null",
    "isfinite",
    "isinf",
    "isnan",
    "result_type",
    "safe_cast",
    "supports_nan",
    "supports_null",
]

from copy import deepcopy
from typing import Any, cast, overload

import numpy as np
import pandas as pd
import pyarrow as pa
from pandas import ArrowDtype, Index, Series
from pandas.core.dtypes.cast import find_common_type
from pandas.core.dtypes.dtypes import BaseMaskedDtype
from pyarrow import compute as pc

from tsdm.backend2 import generic_safe_cast
from tsdm.backend2.common import BroadcastError
from tsdm.backend2.dtypes import DataTypesMeta, DTypeError

from .aliases import (
    DataType,
    DeviceType as Device,
)


def supports_null(dtype: DataType, /) -> bool:
    r"""Detect dtypes that can represent a pandas null without promotion."""
    return getattr(dtype, "na_value", None) is pd.NA


def supports_nan(dtype: DataType, /) -> bool:
    r"""Detect numeric NaNs and native temporal NaTs in pandas dtypes."""
    match dtype:
        case np.dtype(kind=kind):
            return kind in "fcmM"  # floating, complex, datetime, timedelta
        case ArrowDtype(kind=kind) | BaseMaskedDtype(kind=kind):
            return kind in "fc"  # floating, complex
        case _:
            return False


def is_null(x: Series, /) -> Series:
    r"""Detect stored nulls while excluding NaNs and NaTs."""
    nan_mask = isnan(x)
    return nan_mask.isna().astype(nan_mask.dtype)


def isnan(x: Series, /) -> Series:
    r"""Detect floating-point NaNs and temporal NaTs while preserving stored nulls."""
    return x != x


def isfinite(x: Series, /) -> Series:
    r"""Detect finite values while preserving stored nulls and index labels."""
    if isinstance(values := x.array, pd.arrays.ArrowExtensionArray):
        arrow = values.__arrow_array__()
        finite = (
            pc.is_finite(arrow)
            if pa.types.is_floating(arrow.type)
            else pc.if_else(pc.is_valid(arrow), True, None)  # noqa: FBT003
        )
        return finite.to_pandas(types_mapper=ArrowDtype)

    return np.isfinite(x)


def isinf(x: Series, /) -> Series:
    r"""Detect infinities while preserving stored nulls and index labels."""
    if isinstance(values := x.array, pd.arrays.ArrowExtensionArray):
        arrow = values.__arrow_array__()
        infinite = (
            pc.is_inf(arrow)
            if pa.types.is_floating(arrow.type)
            else pc.if_else(pc.is_valid(arrow), False, None)  # noqa: FBT003
        )
        return infinite.to_pandas(types_mapper=ArrowDtype)

    return np.isinf(x)


def _assert_broadcastable(x: Series, index: Index):
    if not x.index.is_unique:
        raise BroadcastError(
            "Cannot broadcast a series with ambiguous duplicate labels."
        )
    # Every source row must be represented, even if the target repeats some labels.
    positions = set(x.index.get_indexer(index))
    if len(positions - {-1}) != len(x):
        raise BroadcastError("Cannot broadcast to series with missing indices.")
    if -1 in positions and not supports_null(x.dtype):
        msg = f"Cannot broadcast Series[{x.dtype}]: dtype does not support nulls."
        if supports_nan(x.dtype):
            msg += f"\nNote: {x.dtype} supports NaN / NaT, but not nulls."
        raise DTypeError(msg)


def broadcast_to(x: Series, /, shape: tuple[int, ...] | Index) -> Series:
    r"""Broadcast a series to a target index or one-dimensional shape.

    An explicit index aligns every series by label, including singletons.
    The target must include every source label and may repeat labels. New
    labels receive nulls if the dtype supports them. Reindexing requires a
    unique source index.

    A shape tuple with the current length preserves the original index. A
    singleton broadcast to a larger length repeats its value and index label.
    A singleton broadcast to `(0,)` becomes empty.
    """
    match shape:
        case Index() as index:
            pass

        case [size] if len(x) == size:
            return x

        case [size] if len(x) == 1 and size > 0:
            return x.repeat(size)

        case [0] if len(x) == 1:
            return x.iloc[:0]

        case _:
            raise BroadcastError(f"Cannot broadcast a series<{x.shape}> to {shape}.")

    match x:
        # indices identical
        case expanded if x.index is index:
            pass

        # Replace equivalent indexes and preserve the type of an empty target.
        case _ if x.index.equals(index):
            expanded = x.set_axis(index)

        # reindex to target index, inserting nulls as needed
        case _:
            _assert_broadcastable(x, index)
            expanded = x.reindex(index)

    return expanded


def broadcast_arrays[*Ts](*series: *Ts) -> tuple[*Ts]:
    r"""Broadcast series to the index of the first longest series.

    Align all series by label, including singletons, while preserving each
    dtype. Fill absent labels with nulls when the dtype supports them.

    Raises:
        BroadcastError: If a series has labels outside the shared index, a series
            with duplicate labels needs reindexing, or an empty series is paired
            with a nonempty series.
        DTypeError: If filling absent labels requires an unsupported null.
    """
    series = cast("tuple[Series, ...]", series)  # TODO: upper bound on TypeVarTuple
    empty_flags = {a.empty for a in series if len(a) != 1} or {False}
    if len(empty_flags) != 1:
        raise BroadcastError(
            "Cannot broadcast an empty series with a series of length greater than one."
        )
    [has_empty] = empty_flags
    select = min if has_empty else max
    index = select((a.index for a in series), key=len, default=())
    return tuple(broadcast_to(a, index) for a in series)


@overload
def get_dtype(arg: None, /, *, dtype_backend: DataTypesMeta[DataType]) -> None: ...
@overload
def get_dtype(
    arg: Series | DataType | str, /, *, dtype_backend: DataTypesMeta[DataType]
) -> DataType: ...
def get_dtype(
    arg: Series | DataType | str | None, /, *, dtype_backend: DataTypesMeta[DataType]
) -> DataType | None:
    r"""Resolve a pandas dtype, using the given registry for shorthand names."""
    if arg is None:
        return None
    key = arg.dtype if isinstance(arg, Series) else arg
    return dtype_backend[key]


def result_type(
    *arrays_and_dtypes: Series | DataType,
    dtype_backend: DataTypesMeta[DataType],
) -> DataType:
    r"""Return the common dtype for operands from a single pandas dtype catalog."""
    if not arrays_and_dtypes:
        raise ValueError("no types given")

    dtypes = [
        dtype_backend[x.dtype if isinstance(x, Series) else x]
        for x in arrays_and_dtypes
    ]
    # kinds = [dtype_backend.get_kind(dtype) for dtype in dtypes]
    # non_null_kinds = set(kinds) - {Kind.NULL}
    #
    # if (
    #     {Kind.BOOL}
    #     < non_null_kinds
    #     <= {Kind.BOOL, Kind.INT, Kind.UINT, Kind.FLOAT, Kind.COMPLEX}
    # ):
    #     dtypes = [
    #         dtype
    #         for dtype, kind in zip(dtypes, kinds, strict=True)
    #         if kind != Kind.BOOL
    #     ]

    result_dtype = find_common_type(dtypes)
    return dtype_backend[result_dtype]  # ensures we say within the allowes set.


@pd.option_context("future.distinguish_nan_and_na", True)  # ruff: ignore[FBT003]
def astype(
    x: Series,
    dtype: DataType | str,
    /,
    *,
    dtype_backend: DataTypesMeta[DataType],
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
    if isinstance(target_dtype, ArrowDtype) and isinstance(
        values := x.array, pd.arrays.ArrowExtensionArray
    ):
        casted = values.__arrow_array__().cast(target_dtype.pyarrow_dtype, safe=False)
        result = Series(casted, dtype=target_dtype, index=x.index, name=x.name)
        result.attrs = deepcopy(x.attrs)
        result.flags.allows_duplicate_labels = x.flags.allows_duplicate_labels
        return result

    return x.astype(target_dtype)


@pd.option_context("future.distinguish_nan_and_na", True)  # ruff: ignore[FBT003]
def asarray(
    obj: Any,
    /,
    *,
    dtype_backend: DataTypesMeta[DataType],
    dtype: DataType | None = None,
    device: Device | None = None,
    copy: bool | None = None,
    name: str | None = None,
    index: Index | None = None,
) -> Series:
    r"""Convert input to a Series, using `dtype_backend` for dtype inference."""
    if device is not None:
        raise NotImplementedError(
            "pandas asarray requires copy!=False and device=None."
        )

    # replace `None` with `<pd.NA>` (pandas creates length-0 Series from None)
    if obj is None:
        obj = pd.NA

    # this does seem to broadcast correctly
    if dtype is not None:
        return Series(obj, dtype=dtype, copy=copy, index=index, name=name)

    assert dtype is None  # dtype is None, we need to infer it.

    # NOTE: refuse to infer dtype for singleton NaT, because it does not round-trip:
    #   Series( Series(NaT, dtype="timedelta64[ns]").item() )
    #   creates datetime64[ns] from NaT, which is incompatible with timedelta64[ns]
    if obj is pd.NaT:
        raise DTypeError(f"Explicit dtype required for singleton '{obj}'.")

    if obj is pd.NA:
        dtype = dtype_backend.get("null")

    try:
        s_infer = Series(obj, dtype=dtype)
    except:
        raise RuntimeError(f"Failed to infer dtype for '{obj}'.")

    dtype = s_infer.dtype

    if isinstance(obj, Series):
        series = Series(obj, dtype=dtype, copy=copy, name=name)
        return series if index is None else broadcast_to(series, index)


def _equal_values(x: Series, y: Series, /, *, equal_nan: bool) -> bool:
    r"""Compare values of identically indexed series using native operations."""
    # Compare stored nulls and NaNs separately.
    x_null = is_null(x)
    y_null = is_null(y)

    if (x_null != y_null).any():
        return False

    if not equal_nan:
        return bool((x[~x_null] == y[~y_null]).all())

    x_nan = isnan(x).fillna(False)
    y_nan = isnan(y).fillna(False)

    if not (x_nan == y_nan).all():
        return False

    valid = ~(x_null | x_nan)
    return bool((x[valid] == y[valid]).all())


def safe_cast(
    x: Series,
    dtype: DataType,
    /,
    *,
    copy: bool = True,
    device: Device | None = None,
) -> Series:
    r"""Cast to the requested dtype and check that values are preserved."""
    if not copy or device is not None:
        raise NotImplementedError("pandas astype requires copy=True and device=None.")

    return generic_safe_cast(
        x,
        x.dtype,
        dtype,
        copy=copy,
        device=device,
        cast_fn=lambda series, target, **_: series.astype(target),
        equal_fn=_equal_values,
        cast_failed=ValueError,
        cast_unsupported=(TypeError, NotImplementedError),
        equal_unsupported=NotImplementedError,
    )
