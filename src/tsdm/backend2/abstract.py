r"""abstract kernel protocols."""

__all__ = ["ReductionProto", "ArrayNamespace"]

from typing import Any, Protocol


class ReductionProto[T, R = T | Any](Protocol):
    r"""Protocol for reduction functions like `sum`, `mean`, `min`, `max`, etc."""

    def __call__(self, x: T, /) -> R: ...


class ArrayNamespace[A, R](Protocol):
    @property
    def nanmax(self) -> ReductionProto[A, R]: ...
    @property
    def nanmin(self) -> ReductionProto[A, R]: ...
    @property
    def sum(self) -> ReductionProto[A, R]: ...
