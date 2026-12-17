r"""Native numeric, boolean, and temporal dtypes exposed by the NumPy backend."""

__all__ = [
    "DataTypes",
    "get_dtype",
    "get_kind",
    "isdtype",
    "result_type",
    "supports_nan",
    "supports_null",
]

import builtins
from typing import TYPE_CHECKING, overload

import numpy as np
from numpy.typing import NDArray

from tsdm.backend2.dtypes import DataTypesMeta, DTypeError, Kind, datatype

from .aliases import DType

if TYPE_CHECKING:
    from numpy import result_type as _result_type
else:
    from array_api_compat.numpy import result_type as _result_type


class DataTypes(metaclass=DataTypesMeta[DType]):
    r"""Native numeric, boolean, string, and temporal NumPy dtypes.

    Invariants:
        Unavailable dtypes have value `None` and are excluded from the registry.
    """

    # fmt: off
    bool   = datatype( np.dtype(np.bool_) , Kind.BOOL   )
    string = datatype( np.dtype(np.str_)  , Kind.STRING )
    binary = datatype( np.dtype(np.bytes_), Kind.BINARY )

    u8   = uint8      = datatype( np.dtype(np.uint8)     , Kind.UINT    )
    u16  = uint16     = datatype( np.dtype(np.uint16)    , Kind.UINT    )
    u32  = uint32     = datatype( np.dtype(np.uint32)    , Kind.UINT    )
    u64  = uint64     = datatype( np.dtype(np.uint64)    , Kind.UINT    )
    i8   = int8       = datatype( np.dtype(np.int8)      , Kind.INT     )
    i16  = int16      = datatype( np.dtype(np.int16)     , Kind.INT     )
    i32  = int32      = datatype( np.dtype(np.int32)     , Kind.INT     )
    i64  = int64      = datatype( np.dtype(np.int64)     , Kind.INT     )
    f16  = float16    = datatype( np.dtype(np.float16)   , Kind.FLOAT   )
    f32  = float32    = datatype( np.dtype(np.float32)   , Kind.FLOAT   )
    f64  = float64    = datatype( np.dtype(np.float64)   , Kind.FLOAT   )
    c32  = complex32  = None
    c64  = complex64  = datatype( np.dtype(np.complex64) , Kind.COMPLEX )
    c128 = complex128 = datatype( np.dtype(np.complex128), Kind.COMPLEX )

    duration_ms  = datatype( np.dtype("timedelta64[ms]"), Kind.DURATION  )
    duration_us  = datatype( np.dtype("timedelta64[us]"), Kind.DURATION  )
    duration_ns  = datatype( np.dtype("timedelta64[ns]"), Kind.DURATION  )
    timestamp_ms = datatype( np.dtype("datetime64[ms]"),  Kind.TIMESTAMP )
    timestamp_us = datatype( np.dtype("datetime64[us]"),  Kind.TIMESTAMP )
    timestamp_ns = datatype( np.dtype("datetime64[ns]"),  Kind.TIMESTAMP )
    # fmt: on

    @staticmethod
    @overload
    def get_dtype(arg: None, /) -> None: ...
    @staticmethod
    @overload
    def get_dtype(arg: NDArray | np.dtype | np.generic | str, /) -> np.dtype: ...
    @staticmethod
    def get_dtype(
        arg: NDArray | np.dtype | np.generic | str | None, /
    ) -> np.dtype | None:
        r"""Resolve a NumPy dtype from an array, scalar, dtype, or name."""
        match arg:
            case None | np.dtype():
                return arg
            case np.ndarray(dtype=dtype) | np.generic(dtype=dtype):
                return dtype
            case str(name):
                if (dtype := DataTypes.get(name)) is not None:
                    return dtype
                if getattr(DataTypes, name, ...) is None:
                    raise DTypeError(f"Data type {name!r} is explicitly unsupported.")
                try:
                    return np.dtype(name)
                except TypeError, ValueError:
                    pass
        raise DTypeError(f"Could not resolve dtype from {arg!r}.")

    result_type = staticmethod(_result_type)

    @staticmethod
    def supports_null(_dtype: DType | str, /) -> builtins.bool:
        r"""Return false for ordinary NumPy array dtypes."""
        return False

    @staticmethod
    def supports_nan(dtype: DType | str, /) -> builtins.bool:
        r"""Detect floating-point, complex, and temporal dtypes."""
        return DataTypes[dtype].kind in "fcmM"


get_dtype = DataTypes.get_dtype
get_kind = DataTypes.get_kind
isdtype = DataTypes.isdtype
result_type = DataTypes.result_type
supports_nan = DataTypes.supports_nan
supports_null = DataTypes.supports_null
