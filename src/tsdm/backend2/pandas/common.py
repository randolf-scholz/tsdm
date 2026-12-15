r"""Dtype resolution and classification shared by both pandas namespaces."""

from typing import Literal, overload

import pandas as pd
from pandas import Series
from pandas.api.types import pandas_dtype
from pandas.core.dtypes.cast import find_common_type
from pandas.core.dtypes.common import is_object_dtype

from tsdm.backend2.dtypes import DataTypesMeta, DTypeError, Kind
from tsdm.backend2.pyarrow.data_types import isdtype as arrow_isdtype
lazy from tsdm.backend2.pandas.arrow.data_types import DataTypes as ArrowDataTypes
lazy from tsdm.backend2.pandas.numpy.data_types import DataTypes as NumPyDataTypes

from .aliases import DType, DTypeArg

DEFAULT_BACKEND = ArrowDataTypes

type DTypeBackends = Literal["pyarrow", "numpy_nullable"]


def _get_dtype_backend(arg: Series | DType | str | None, /) -> DataTypesMeta[DType]:
    r"""Return the dtype catalog for a pandas storage family."""
    match arg:
        case None:
            return DEFAULT_BACKEND
        case "pyarrow":
            return ArrowDataTypes
        case "numpy_nullable":
            return NumPyDataTypes
        case str(other):
            raise DTypeError(f"Unknown dtype backend: {other!r}")
        case Series(dtype=dtype) | dtype:
            if is_object_dtype(dtype):
                raise DTypeError("pandas object dtype is unsupported.")

    match getattr(dtype, "storage", None):
        case None:
            return DEFAULT_BACKEND
        case "pyarrow":
            return ArrowDataTypes
        case "numpy":
            return NumPyDataTypes
        case _:
            return DEFAULT_BACKEND


@overload
def get_dtype(
    arg: None, /, *, dtype_backend: DataTypesMeta[DType] | None = None
) -> None: ...
@overload
def get_dtype(
    arg: Series | DTypeArg, /, *, dtype_backend: DataTypesMeta[DType] | None = None
) -> DType: ...
def get_dtype(
    arg: Series | DTypeArg | None,
    /,
    *,
    dtype_backend: DataTypesMeta[DType] | None = None,
) -> DType | None:
    r"""Resolve a pandas dtype, using the given registry for shorthand names."""
    match arg:
        case None:
            return None
        case Series(dtype=dtype):
            return dtype
        case str(name) if dtype_backend is not None:
            if (dtype := dtype_backend.get(name)) is not None:
                return dtype
            if getattr(dtype_backend, name, ...) is None:
                raise DTypeError(f"Data type {name!r} is explicitly unsupported.")
        case _:
            pass

    try:
        return pandas_dtype(arg)
    except (TypeError, ValueError) as exc:
        raise DTypeError(f"Could not resolve dtype from {arg!r}.") from exc


def isdtype(
    dtype: DType,
    kind: DType | str | tuple[DType | str, ...],
    *,
    data_types: DataTypesMeta[DType],
) -> bool:
    r"""Match dtypes and registry aliases by equality, with named kinds taking precedence."""
    kind_name = "U" if isinstance(dtype, pd.StringDtype) else dtype.kind
    try:
        dtype_kind = Kind(kind_name)
    except ValueError:
        dtype_kind = Kind.EMPTY

    targets = kind if isinstance(kind, tuple) else (kind,)
    for target in targets:
        if isinstance(target, str):
            try:
                target_kind = Kind(target)  # pyrefly: ignore[bad-argument-type]
            except ValueError:
                if (alias := data_types.get(target)) is None:
                    raise
                matches = dtype == alias
            else:
                matches = (
                    arrow_isdtype(dtype.pyarrow_dtype, target)
                    if isinstance(dtype, pd.ArrowDtype)
                    else bool(dtype_kind & target_kind)
                )
        else:
            matches = dtype == target
        if matches:
            return True
    return False


def result_type(*arrays_and_dtypes: Series | DType) -> DType:
    r"""Return the common dtype for operands from a single pandas dtype catalog."""
    dtypes = [get_dtype(dt) for dt in arrays_and_dtypes]
    if len({_get_dtype_backend(dtype) for dtype in dtypes}) > 1:
        raise DTypeError(f"Cannot mix pandas dtype catalogs: {dtypes}.")

    kinds = {dtype.kind for dtype in dtypes if dtype != ArrowDataTypes.null}
    if {"b"} < kinds <= {"b", "i", "u", "f", "c"}:
        dtypes = [dtype for dtype in dtypes if dtype.kind != "b"]

    result_dtype = find_common_type(dtypes)
    if is_object_dtype(result_dtype):
        raise DTypeError(f"Pandas found no supported common dtype for {dtypes!r}.")
    return result_dtype
