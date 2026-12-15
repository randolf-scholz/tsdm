r"""Type aliases for the PyTorch backend."""

__all__ = [
    "ArrayType",
    "DType",
    "DataTypeNamespace",
    "Device",
    "Namespace",
    "ScalarType",
]

import torch

from tsdm.backend2.abstract import ArrayAPI_Extension, NumericalDataTypeNamespace

type ArrayType = torch.Tensor
type ScalarType = bool | int | float | complex
type DType = torch.dtype
type Device = torch.device


type DataTypeNamespace = NumericalDataTypeNamespace[ArrayType, DType]


type Namespace = ArrayAPI_Extension[
    ArrayType,
    ScalarType,
    DType,
    Device,
    DataTypeNamespace,
]
