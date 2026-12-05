r"""Split and concatenate arrays along an axis using their native backend."""

__all__ = [
    "TensorConcatenator",
    "TensorSplitter",
]

from collections.abc import Sequence
from dataclasses import KW_ONLY, dataclass
from itertools import accumulate
from typing import ClassVar

from tsdm.backend2 import array_namespace
from tsdm.backend2.protocols import ArrayAPI_Extension
from tsdm.encoders.base import UNDEFINED, FittableEncoder
from tsdm.utils import pretty_repr


@pretty_repr
@dataclass(slots=True)
class TensorSplitter[Arr](FittableEncoder[tuple[Arr, list[int]], tuple[Arr, ...]]):
    r"""Split an `(array, indices)` pair into a tuple of consecutive pieces.

    Invariants:
        - `indices`: Cut positions are nondecreasing. Repeated positions give
          empty pieces.
        - Each cut lies between zero and the length of `array` along `axis`,
          inclusive.
        - `backend`: All arrays use the backend selected during fitting.
    """

    PARAMETERS: ClassVar[tuple[str, ...]] = ("axis", "backend")

    _: KW_ONLY

    axis: int = 0

    # fitted fields
    backend: ArrayAPI_Extension[Arr] = UNDEFINED

    def __invert__(self) -> TensorConcatenator[Arr]:
        return TensorConcatenator[Arr](axis=self.axis, backend=self.backend)

    def fit(self, arg: tuple[Arr, list[int]], /) -> None:
        tensor, _ = arg
        self.backend = array_namespace(tensor)

    def encode(self, arg: tuple[Arr, list[int]], /) -> tuple[Arr, ...]:
        tensor, indices = arg
        return self.backend.split(tensor, indices, axis=self.axis)

    def decode(self, arrays: tuple[Arr, ...], /) -> tuple[Arr, list[int]]:
        axis = self.axis
        joined = self.backend.concat(arrays, axis=axis)
        lengths = accumulate(self.backend.shape(arr)[axis] for arr in arrays[:-1])
        return joined, [*lengths]


@pretty_repr
@dataclass(slots=True)
class TensorConcatenator[Arr](FittableEncoder[tuple[Arr, ...], tuple[Arr, list[int]]]):
    r"""Join pieces into an `(array, indices)` pair.

    Invariants:
        - `arrays`: A nonempty tuple of arrays from the fitted backend.
        - The arrays share a rank, shape outside `axis`, dtype, and any
          metadata shared by the joined array, such as a series name.
        - `indices`: The output contains one cut position between each pair
          of consecutive pieces.
    """

    PARAMETERS: ClassVar[tuple[str, ...]] = ("axis", "backend")

    _: KW_ONLY

    axis: int = 0

    # fitted fields
    backend: ArrayAPI_Extension[Arr] = UNDEFINED

    def __invert__(self) -> TensorSplitter[Arr]:
        return TensorSplitter[Arr](axis=self.axis, backend=self.backend)

    def fit(self, x: Sequence[Arr], /) -> None:
        self.backend = array_namespace(tuple(x))

    def encode(self, arrays: tuple[Arr, ...], /) -> tuple[Arr, list[int]]:
        axis = self.axis
        joined = self.backend.concat(arrays, axis=axis)
        lengths = accumulate(self.backend.shape(arr)[axis] for arr in arrays[:-1])
        return joined, [*lengths]

    def decode(self, arg: tuple[Arr, list[int]], /) -> tuple[Arr, ...]:
        tensor, indices = arg
        return self.backend.split(tensor, indices, axis=self.axis)
