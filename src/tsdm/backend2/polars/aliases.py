r"""Type aliases for the Polars backend."""

__all__ = [
    "ArrayType",
    "ScalarType",
    "DType",
    "DTypeArg",
    "Device",
    "Namespace",
]

from typing import Any, Never

from polars import DataType, Series

from tsdm.backend2.abstract import ArrayAPI_Extension, ExtendedDataTypes

type ArrayType = Series
type ScalarType = Any | None
type DType = DataType
type DTypeArg = DType | type[DataType]
type Device = Never

type Namespace = ArrayAPI_Extension[
    ArrayType,
    ScalarType,
    DType,
    Device,
    ExtendedDataTypes[DType],
]
