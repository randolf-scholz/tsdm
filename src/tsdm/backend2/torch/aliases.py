r"""Type aliases for the PyTorch backend."""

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

from typing import Protocol

import torch

from tsdm.backend2.abstract import (
    ArrayNamespace,
    DataTypeRegistry,
    NumericalDataTypes,
)

type ArrayType = torch.Tensor
type ScalarType = bool | int | float | complex
type DataType = torch.dtype
type DeviceType = torch.device

type DTypeArg = DataType


# TODO: Use intersection type
class SupportedDataTypes(NumericalDataTypes[DataType], Protocol): ...  # ruff: ignore[D101]


# TODO: Use intersection type
class RegistryType(DataTypeRegistry[DataType], SupportedDataTypes, Protocol): ...  # ruff: ignore[D101]


# TODO: Use intersection type
class NamespaceType(  # ruff: ignore[D101]
    ArrayNamespace[ArrayType, ScalarType, DataType, DeviceType, RegistryType],
    SupportedDataTypes,
    Protocol,
): ...
