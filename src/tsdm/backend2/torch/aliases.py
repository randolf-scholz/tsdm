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

from tsdm.backend2.abstract import ArrayNamespace, DataTypeExports

type ArrayType = torch.Tensor
type ScalarType = bool | int | float | complex
type DType = torch.dtype
type Device = torch.device


type DataTypeNamespace = DataTypeExports[ArrayType, DType]


type Namespace = ArrayNamespace[
    ArrayType,
    ScalarType,
    DType,
    Device,
    DataTypeNamespace,
]
