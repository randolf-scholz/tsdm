__all__ = [
    "DTypeBackend",
    "broadcast_to",
    "broadcast_arrays",
    "supports_nan",
    "supports_null",
]

from enum import StrEnum
from typing import Literal, Never, cast

import numpy as np
import pandas as pd
import pyarrow as pa
from pandas import Index, Series
from pandas.core.dtypes.base import ExtensionDtype
from pandas.core.dtypes.common import is_object_dtype, pandas_dtype

from tsdm.backend2.common import BroadcastError
from tsdm.backend2.dtypes import DataTypesMeta, DTypeError

from .aliases import DType
lazy from .numpy_nullable.data_types import DataTypes as NumPyDataTypes
lazy from .pyarrow.data_types import DataTypes as ArrowDataTypes


def _backend_name(arg: DataTypesMeta[DType], /) -> Literal["pyarrow", "numpy_nullable"]:
    if arg is ArrowDataTypes:
        return "pyarrow"
    if arg is NumPyDataTypes:
        return "numpy_nullable"
    raise ValueError(f"Unknown backend: {arg}")


class DTypeBackend(StrEnum):
    r"""Storage families supported by the pandas kernels."""

    ARROW = "pyarrow"
    NUMPY = "numpy_nullable"

    @classmethod
    def _missing_(cls, value: object) -> Never:
        raise DTypeError(f"Unknown dtype backend: {value!r}")


def _get_dtype_backend(arg: Series | DType, /) -> DTypeBackend:
    dtype = arg.dtype if isinstance(arg, Series) else arg
    if is_object_dtype(dtype):
        raise DTypeError("pandas object dtype is unsupported.")
    if getattr(dtype, "storage", None) == "pyarrow":
        return DTypeBackend.ARROW
    return DTypeBackend.NUMPY


def _is_nullable(dtype: DType, /) -> bool:
    r"""Check if the given dtype is nullable."""
    dtype = pandas_dtype(dtype)
    return getattr(dtype, "na_value", None) is pd.NA


def _to_nullable(s: Series, /, *, dtype_backend: DataTypesMeta[DType]) -> Series:
    r"""Convert a Series to nullable."""
    if isinstance(s.dtype, np.dtype) and s.dtype.kind == "f":
        # Preserve integral-valued floats and the distinction between NaN and null.
        if dtype_backend is ArrowDataTypes:
            return s.astype(pd.ArrowDtype(pa.from_numpy_dtype(s.dtype)))
        if (dtype := dtype_backend(s.dtype)) is not None:
            return s.astype(dtype)
    return s.convert_dtypes(dtype_backend=_backend_name(dtype_backend))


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
        and dtype._can_hold_na  # noqa: SLF001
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
