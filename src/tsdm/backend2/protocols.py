r"""Protocols for common computational APIs supported by all backends."""

__all__ = ["ReductionProto", "ArrayNamespace", "FullArrayNamespace"]


from typing import Any, Protocol


class ReductionProto[A, R = Any](Protocol):
    r"""Protocol for reduction functions like `sum`, `mean`, `min`, `max`, etc."""

    def __call__(self, x: A, /) -> R: ...


class ArrayNamespace[A, R = A | Any](Protocol):
    r"""Common computational API supported by all backends."""

    def abs(self, x: A, /) -> A: ...

    @property
    def nanmax(self) -> ReductionProto[A, R]: ...
    @property
    def nanmin(self) -> ReductionProto[A, R]: ...
    @property
    def nanmean(self) -> ReductionProto[A, R]: ...
    @property
    def nanstd(self) -> ReductionProto[A, R]: ...


# TODO: Use https://github.com/data-apis/array-api-typing once released
class FullArrayNamespace[A](ArrayNamespace[A, A], Protocol):
    r"""Complete Array API with additional kernels."""

    def __getattr__(self, name: str, /) -> Any: ...
