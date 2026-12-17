__all__ = [
    "DTypeBackend",
    "broadcast_to",
    "broadcast_arrays",
    "supports_nan",
    "supports_null",
    # extra function
    "asarray",
    "astype",
    "get_dtype",
    "result_type",
]

from copy import deepcopy
from enum import StrEnum
from typing import Any, Never, cast, overload

import pandas as pd
from pandas import Index, Series
from pandas.core.dtypes.base import ExtensionDtype
from pandas.core.dtypes.cast import find_common_type
from pandas.core.dtypes.common import pandas_dtype

from tsdm.backend2.common import BroadcastError
from tsdm.backend2.dtypes import DataTypesMeta, DTypeError

from .aliases import Device, DType, DTypeArg


class DTypeBackend(StrEnum):
    r"""Storage families supported by the pandas kernels."""

    ARROW = "pyarrow"
    NUMPY = "numpy_nullable"

    @classmethod
    def _missing_(cls, value: object) -> Never:
        raise DTypeError(f"Unknown dtype backend: {value!r}")


def _is_nullable(dtype: DType, /) -> bool:
    r"""Check if the given dtype is nullable."""
    dtype = pandas_dtype(dtype)
    return getattr(dtype, "na_value", None) is pd.NA


def supports_null(dtype: DType | str, /) -> bool:
    r"""Detect dtypes that can represent a pandas null without promotion."""
    dtype = pandas_dtype(dtype)
    if isinstance(dtype, pd.ArrowDtype):
        return True
    if isinstance(dtype, pd.SparseDtype):
        return dtype.kind not in "fcmM" and bool(pd.isna(dtype.fill_value))
    return (
        isinstance(dtype, ExtensionDtype)
        and not isinstance(dtype, pd.PeriodDtype)
        and dtype.kind not in "mM"
        and dtype._can_hold_na
    )


def supports_nan(dtype: DType | str, /) -> bool:
    r"""Detect numeric NaNs and native temporal NaTs in pandas dtypes."""
    dtype = pandas_dtype(dtype)
    if isinstance(dtype, pd.ArrowDtype):
        return dtype.kind == "f"
    return dtype.kind in "fcmM" or isinstance(dtype, pd.PeriodDtype)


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
    key = arg.dtype if isinstance(arg, Series) else arg
    return dtype_backend[key]


def result_type(
    *arrays_and_dtypes: Series | DType,
    dtype_backend: DataTypesMeta[DType],
) -> DType:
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
    dtype: DType | None = None,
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
