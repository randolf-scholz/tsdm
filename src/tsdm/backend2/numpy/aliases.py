r"""Type aliases for the Numpy backend."""

__all__ = [
    "ArrayType",
    "ScalarType",
    "DType",
    "DTypeArg",
    "Device",
    "Namespace",
]


from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from tsdm.backend2.abstract import (
    ArrayAPI_Extension,
    ExtendedDataTypeNamespace,
)

type ArrayType[T: np.generic = Any] = NDArray[T]
type ScalarType = Any
type DType = np.dtype
type Device = Literal["cpu"]

type DTypeArg = np.dtype | type[np.generic]


type Namespace = ArrayAPI_Extension[
    ArrayType,
    ScalarType,
    DType,
    Device,
    ExtendedDataTypeNamespace[ArrayType, DType],
]
