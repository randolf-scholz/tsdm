r"""Type aliases for the PyTorch backend."""

__all__ = [
    "ArrayType",
    "ScalarType",
    "DType",
    "Device",
    "Namespace",
]

from torch import Tensor, device, dtype

from tsdm.backend2.abstract import ArrayAPI_Extension, StandardDataTypeNamespace

type ArrayType = Tensor
type ScalarType = bool | int | float | complex
type DType = dtype
type Device = device

type Namespace = ArrayAPI_Extension[
    Tensor,
    ScalarType,
    DType,
    Device,
    StandardDataTypeNamespace[Tensor, DType],
]
