r"""Type aliases for the Polars backend."""

__all__ = [
    "ArrayType",
    "DTypeArg",
    "DataType",
    "DataTypeNamespace",
    "DeviceType",
    "Namespace",
    "ScalarType",
]

from typing import Any, Never, Protocol

import polars as pl

from tsdm.backend2.abstract import (
    ArrayNamespace,
    DataTypeRegistry,
    ExtendedDataTypes,
)

type ArrayType = pl.Series
type ScalarType = Any | None
type DataType = pl.DataType
type DeviceType = Never

type DTypeArg = pl.DataType | type[pl.DataType]


# TODO: Use intersection type
class DataTypeNamespace(  # ruff: ignore[D101]
    DataTypeRegistry[DataType],
    ExtendedDataTypes[DataType],
    Protocol,
): ...


type Namespace = ArrayNamespace[
    ArrayType,
    ScalarType,
    DataType,
    DeviceType,
    DataTypeNamespace,
]
