r"""Protocols for common computational APIs supported by all backends."""

__all__ = [
    "ArrayEqualityProto",
    "ReductionProto",
    "ArrayNamespace",
    "FullArrayNamespace",
]


from typing import Any, Protocol


class ArrayEqualityProto[A](Protocol):
    r"""Compare whole arrays with matching nulls and optional matching NaNs.

    With compatible shapes and metadata, the arrays compare equal when every
    pair of corresponding values agrees.

    | Values at one position | Result |
    | --- | --- |
    | `null`, `null` | `True` |
    | `null`, any present value, including `NaN` | `False` |
    | `NaN`, `NaN` | `equal_nan` |
    | `NaN`, any other present value | `False` |
    | Two other present values | Ordinary equality |
    """

    def __call__(self, x: A, y: A, /, *, equal_nan: bool = False) -> bool: ...


class ReductionProto[A, R = Any](Protocol):
    r"""Protocol for reduction functions like `sum`, `mean`, `min`, `max`, etc."""

    def __call__(self, x: A, /) -> R: ...


class ArrayNamespace[A, R = Any](Protocol):
    r"""Common computational API supported by all backends."""

    @property
    def bool(self) -> Any:
        r"""The backend's boolean dtype."""
        ...

    @property
    def int8(self) -> Any: ...

    @property
    def int16(self) -> Any: ...

    @property
    def int32(self) -> Any: ...

    @property
    def int64(self) -> Any: ...

    @property
    def uint8(self) -> Any: ...

    @property
    def uint16(self) -> Any: ...

    @property
    def uint32(self) -> Any: ...

    @property
    def uint64(self) -> Any: ...

    @property
    def float32(self) -> Any: ...

    @property
    def float64(self) -> Any: ...

    def abs(self, x: A, /) -> A: ...

    def full_like(self, x: A, fill_value: Any, /, *, dtype: Any = None) -> A: ...

    def is_null(self, x: A, /) -> A: ...

    def ones_like(self, x: A, /, *, dtype: Any = None) -> A: ...

    def zeros_like(self, x: A, /, *, dtype: Any = None) -> A: ...

    @property
    def equals(self) -> ArrayEqualityProto[A]: ...

    @property
    def nanmax(self) -> ReductionProto[A, R]: ...


# TODO: Use https://github.com/data-apis/array-api-typing once released
class FullArrayNamespace[A](ArrayNamespace[A, A], Protocol):
    r"""Complete Array API with additional kernels."""

    def __getattr__(self, name: str, /) -> Any: ...
