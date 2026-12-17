r"""Type aliases for the Polars backend."""

__all__ = [
    "ArrayType",
    "DTypeArg",
    "DataType",
    "DeviceType",
    "NamespaceType",
    "RegistryType",
    "ScalarType",
    "SupportedDataTypes",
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
class SupportedDataTypes(ExtendedDataTypes[DataType], Protocol): ...  # ruff: ignore[D101]


# TODO: Use intersection type
class RegistryType(DataTypeRegistry[DataType], SupportedDataTypes, Protocol): ...  # ruff: ignore[D101]


# TODO: Use intersection type
class NamespaceType(  # ruff: ignore[D101]
    ArrayNamespace[ArrayType, ScalarType, DataType, DeviceType, RegistryType],
    SupportedDataTypes,
    Protocol,
): ...
