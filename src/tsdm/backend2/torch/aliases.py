r"""Type aliases for the PyTorch backend."""

__all__ = [
    "ArrayType",
    "DTypeArg",
    "DataType",
    "DataTypeNamespace",
    "DeviceType",
    "Namespace",
    "ScalarType",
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
class DataTypeNamespace(  # ruff: ignore[D101]
    DataTypeRegistry[DataType],
    NumericalDataTypes[DataType],
    Protocol,
): ...


type Namespace = ArrayNamespace[
    ArrayType,
    ScalarType,
    DataType,
    DeviceType,
    DataTypeNamespace,
]
