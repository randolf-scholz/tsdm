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

from tsdm.backend2.abstract import ArrayNamespace, ExtendedDataTypeExports

type ArrayType = pl.Series
type ScalarType = Any | None
type DType = pl.DataType
type DTypeArg = pl.DataType | type[pl.DataType]
type Device = Never

type DataTypeNamespace = ExtendedDataTypeExports[ArrayType, DType]

type Namespace = ArrayNamespace[
    ArrayType,
    ScalarType,
    DType,
    Device,
    DataTypeNamespace,
]
