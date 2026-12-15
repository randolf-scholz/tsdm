r"""Type aliases for the PyArrow backend."""

__all__ = [
    "ArrayType",
    "DType",
    "DTypeArg",
    "DataTypeNamespace",
    "Device",
    "Namespace",
    "ScalarType",
]

from typing import Any, Never

import pyarrow as pa

from tsdm.backend2.abstract import ArrayAPI_Extension, ExtendedDataTypeNamespace

type ArrayType = pa.Array
type ScalarType = pa.Scalar | Any | None
type DType = pa.DataType
type DTypeArg = DType | str
type Device = Never

type DataTypeNamespace = ExtendedDataTypeNamespace[ArrayType, DType]

type Namespace = ArrayAPI_Extension[
    ArrayType,
    ScalarType,
    DType,
    Device,
    DataTypeNamespace,
]
