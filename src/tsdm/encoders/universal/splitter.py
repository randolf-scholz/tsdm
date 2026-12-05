r"""Encoders for numpy arrays, can also be applied to pandas dataframes.

Numerical Encoders should be able to be applied with different backends such as

- numpy arrays
- pandas dataframes
- torch tensors
- pyarrow tables
- etc.

To ensure performance during encoding/decoding, the backend should be fixed.

## Goals

- numerical encoders should allow for different backends: numpy, pandas, torch, etc.
- numerical encoders should be vectorized and fast
- we should be able to "slice" vectorized encoders just like we slice numpy arrays
- calling fit twice on the same data should not change the encoder (idempotent)
- one should be able to (partially or fully) fix the encoder parameters
- should have an axis attribute that allows for broadcasting.
- switching between backends should be easy and fast
    - switching between backends probably not considered a "fit" operation
    - fitting changes the encoder parameter values, switching backends changes their types.
"""

__all__ = [
    "TensorConcatenator",
    "TensorSplitter",
]

from collections.abc import Sequence
from dataclasses import KW_ONLY, dataclass
from typing import Any, ClassVar

from tsdm.backend import Backend, get_backend
from tsdm.encoders.base import UNDEFINED, FittableEncoder
from tsdm.utils import pretty_repr

type Array = Any


@pretty_repr
@dataclass(slots=True)
class TensorSplitter[Arr: Array](
    FittableEncoder[
        tuple[Arr, list[int]],
        Sequence[Arr],
    ]
):
    r"""Split tensor along specified axis."""

    PARAMETERS: ClassVar[tuple[str, ...]] = ("axis", "backend")

    _: KW_ONLY

    axis: int = 0

    # fitted fields
    backend: Backend = UNDEFINED

    def __invert__(self) -> TensorConcatenator[Arr]:
        return TensorConcatenator[Arr](axis=self.axis, backend=self.backend)

    def fit(self, arg: tuple[Arr, list[int]], /) -> None:
        tensor, _ = arg
        self.backend = get_backend(tensor)

    def encode(self, arg: tuple[Arr, list[int]], /) -> Sequence[Arr]:
        tensor, indices = arg
        return self.backend.array_split(tensor, indices, axis=self.axis)

    def decode(self, y: Sequence[Arr], /) -> tuple[Arr, list[int]]:
        indices = [arr.shape[self.axis] for arr in y]
        joined = self.backend.concatenate(y, axis=self.axis)
        return joined, indices


@pretty_repr
@dataclass(slots=True)
class TensorConcatenator[Arr: Array](
    FittableEncoder[
        Sequence[Arr],
        tuple[Arr, list[int]],
    ]
):
    r"""Concatenate multiple tensors."""

    PARAMETERS: ClassVar[tuple[str, ...]] = ("axis", "backend")

    _: KW_ONLY

    axis: int = 0

    # fitted fields
    backend: Backend = UNDEFINED

    def __invert__(self) -> TensorSplitter[Arr]:
        return TensorSplitter[Arr](axis=self.axis, backend=self.backend)

    def fit(self, x: Sequence[Arr], /) -> None:
        self.backend = get_backend(x)

    def encode(self, y: Sequence[Arr], /) -> tuple[Arr, list[int]]:
        indices = [arr.shape[self.axis] for arr in y]
        joined = self.backend.concatenate(y, axis=self.axis)
        return joined, indices

    def decode(self, arg: tuple[Arr, list[int]], /) -> Sequence[Arr]:
        tensor, indices = arg
        return self.backend.array_split(tensor, indices, axis=self.axis)
