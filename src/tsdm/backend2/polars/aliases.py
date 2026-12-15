r"""Type aliases for the Polars backend."""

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

import polars as pl

from tsdm.backend2.abstract import ArrayAPI_Extension, ExtendedDataTypeNamespace

type ArrayType = pl.Series
type ScalarType = Any | None
type DType = pl.DataType
type DTypeArg = pl.DataType | type[pl.DataType]
type Device = Never

type DataTypeNamespace = ExtendedDataTypeNamespace[ArrayType, DType]

type Namespace = ArrayAPI_Extension[
    ArrayType,
    ScalarType,
    DType,
    Device,
    DataTypeNamespace,
]
