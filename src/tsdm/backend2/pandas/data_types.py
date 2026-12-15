r"""Dtype resolution and promotion shared by the pandas backends."""

__all__ = ["get_dtype", "result_type"]

from typing import overload

import pandas as pd
import pyarrow as pa
from pandas import Series
from pandas.api.types import is_object_dtype, pandas_dtype
from pandas.core.dtypes.cast import find_common_type

from tsdm.backend2.dtypes import DataTypesMeta, DTypeError, Kind

from .aliases import DType, DTypeArg, DTypeBackend
lazy from .arrow.data_types import DataTypes as ArrowDataTypes
lazy from .numpy.data_types import DataTypes as NumPyDataTypes


def _get_dtype_backend(dtype: DType, /) -> DTypeBackend:
    r"""Identify the storage family of an existing dtype."""
    if is_object_dtype(dtype):
        raise DTypeError("pandas object dtype is unsupported.")
    if getattr(dtype, "storage", None) == "pyarrow":
        return DTypeBackend.ARROW
    return DTypeBackend.NUMPY


def _select_backend(
    dtype_backend: str | DataTypesMeta[DType], /
) -> DataTypesMeta[DType]:
    if isinstance(dtype_backend, DataTypesMeta):
        return dtype_backend
    match DTypeBackend(dtype_backend):
        case DTypeBackend.ARROW:
            return ArrowDataTypes
        case DTypeBackend.NUMPY:
            return NumPyDataTypes


@overload
def get_dtype(
    arg: None, /, *, dtype_backend: str | DataTypesMeta[DType] | None = None
) -> None: ...
@overload
def get_dtype(
    arg: Series | DTypeArg,
    /,
    *,
    dtype_backend: str | DataTypesMeta[DType] | None = None,
) -> DType: ...
def get_dtype(
    arg: Series | DTypeArg | None,
    /,
    *,
    dtype_backend: str | DataTypesMeta[DType] | None = None,
) -> DType | None:
    r"""Resolve a pandas dtype, using the given registry for shorthand names."""
    match arg:
        case None:
            return None
        case Series(dtype=dtype):
            return dtype
        case str(name) if dtype_backend is not None:
            dtypes = _select_backend(dtype_backend)
            if (dtype := dtypes.get(name)) is not None:
                return dtype
            if getattr(dtypes, name, ...) is None:
                raise DTypeError(f"Data type {name!r} is explicitly unsupported.")
        case _:
            pass

    try:
        return pandas_dtype(arg)
    except (TypeError, ValueError) as exc:
        raise DTypeError(f"Could not resolve dtype from {arg!r}.") from exc


_ARROW_KINDS = {
    pa.null().id: Kind.NULL,
    pa.string_view().id: Kind.STRING,
    pa.binary().id: Kind.BINARY,
    pa.binary(1).id: Kind.BINARY,
    pa.large_binary().id: Kind.BINARY,
    pa.binary_view().id: Kind.BINARY,
    pa.date32().id: Kind.EMPTY,
    pa.date64().id: Kind.EMPTY,
}


def _get_kind(dtype: DType, /) -> Kind:
    if isinstance(dtype, pd.StringDtype):
        return Kind.STRING
    if (
        isinstance(dtype, pd.ArrowDtype)
        and (kind := _ARROW_KINDS.get(dtype.pyarrow_dtype.id)) is not None
    ):
        return kind
    try:
        return Kind(dtype.kind)
    except ValueError:
        return Kind.EMPTY


def result_type(*arrays_and_dtypes: Series | DType) -> DType:
    r"""Return the common dtype for operands from a single pandas dtype catalog."""
    dtypes = [get_dtype(dt) for dt in arrays_and_dtypes]
    backends = {_get_dtype_backend(dtype) for dtype in dtypes}

    if len(backends) > 1:
        raise DTypeError(f"Cannot mix pandas dtype catalogs: {dtypes}.")
    kinds = {_get_kind(dtype) for dtype in dtypes} - {Kind.NULL}

    if (
        {Kind.BOOL}
        < kinds
        <= {Kind.BOOL, Kind.INT, Kind.UINT, Kind.FLOAT, Kind.COMPLEX}
    ):
        dtypes = [dtype for dtype in dtypes if dtype.kind != "b"]

    result_dtype = find_common_type(dtypes)
    if is_object_dtype(result_dtype):
        raise DTypeError(f"Pandas found no supported common dtype for {dtypes!r}.")
    return result_dtype
