r"""Type aliases for the PyArrow backend."""

__all__ = [
    "ArrayType",
    "ScalarType",
    "DType",
    "DTypeArg",
    "Device",
    "Namespace",
]

from typing import Any, Never

from pyarrow import Array, DataType, Scalar

from tsdm.backend2.abstract import ArrayAPI_Extension, ExtendedDataTypeNamespace

type ArrayType = Array
# Arrow converts Python values, including nested values, to scalars of the target dtype.
type ScalarType = Any | Scalar | None
type DType = DataType
type DTypeArg = DType | str
type Device = Never

type Namespace = ArrayAPI_Extension[
    ArrayType,
    ScalarType,
    DType,
    Device,
    ExtendedDataTypeNamespace[ArrayType, DType],
]
