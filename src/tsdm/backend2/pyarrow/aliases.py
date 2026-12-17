r"""Type aliases for the PyArrow backend."""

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

import pyarrow as pa

from tsdm.backend2.abstract import (
    ArrayNamespace,
    DataTypeRegistry,
    ExtendedDataTypes,
)

type ArrayType = pa.Array
type ScalarType = pa.Scalar | Any | None
type DataType = pa.DataType
type DeviceType = Never

type DTypeArg = DataType | str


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
