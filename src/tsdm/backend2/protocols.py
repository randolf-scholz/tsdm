r"""Protocols for common computational APIs supported by all backends."""

__all__ = [
    "SelfMap",
    "ArrayEqualityProto",
    "FullLikeProto",
    "LikeCreationProto",
    "ReductionProto",
    "ArrayNamespace",
    "TabularArrayNamespace",
    "FullArrayNamespace",
]


from typing import Any, Protocol


class SelfMap[A](Protocol):
    r"""A unary callable whose input and output share the same type."""

    def __call__(self, x: A, /) -> A: ...


class ArrayEqualityProto[A](Protocol):
    r"""Compare whole arrays with matching nulls and optional matching NaNs.

    With compatible shapes and metadata, the arrays compare equal when every
    pair of corresponding values agrees.

    | Values at one position                     | Result            |
    |--------------------------------------------|-------------------|
    | `null`, `null`                             | `True`            |
    | `null`, any present value, including `NaN` | `False`           |
    | `NaN`, `NaN`                               | `equal_nan`       |
    | `NaN`, any other present value             | `False`           |
    | Two other present values                   | Ordinary equality |
    """

    def __call__(self, x: A, y: A, /, *, equal_nan: bool = False) -> bool: ...


class FullLikeProto[A, DataType = Any, Device = Any](Protocol):
    r"""Create an array like the input and fill it with a scalar."""

    def __call__(
        self,
        x: A,
        fill_value: Any,
        /,
        *,
        dtype: DataType | None = None,
        device: Device | None = None,
    ) -> A: ...


class LikeCreationProto[A, DataType = Any, Device = Any](Protocol):
    r"""Create an array like the input with an optional dtype override."""

    def __call__(
        self,
        x: A,
        /,
        *,
        dtype: DataType | None = None,
        device: Device | None = None,
    ) -> A: ...


class ReductionProto[A, R = Any](Protocol):
    r"""Protocol for reduction functions like `sum`, `mean`, `min`, `max`, etc."""

    def __call__(self, x: A, /) -> R: ...


class ArrayNamespace[A, R = Any, DataType = Any](Protocol):
    r"""Common computational API supported by all backends."""

    @property
    def bool(self) -> DataType: ...
    @property
    def int8(self) -> DataType: ...
    @property
    def int16(self) -> DataType: ...
    @property
    def int32(self) -> DataType: ...
    @property
    def int64(self) -> DataType: ...
    @property
    def uint8(self) -> DataType: ...
    @property
    def uint16(self) -> DataType: ...
    @property
    def uint32(self) -> DataType: ...
    @property
    def uint64(self) -> DataType: ...
    @property
    def float16(self) -> DataType: ...
    @property
    def float32(self) -> DataType: ...
    @property
    def float64(self) -> DataType: ...

    # creation
    @property
    def full_like(self) -> FullLikeProto[A, DataType]: ...
    @property
    def ones_like(self) -> LikeCreationProto[A, DataType]: ...
    @property
    def zeros_like(self) -> LikeCreationProto[A, DataType]: ...

    # unary
    @property
    def abs(self) -> SelfMap[A]: ...
    @property
    def is_null(self) -> SelfMap[A]:
        """Return whether the array is null (but not NaN)."""

    @property
    def is_nan(self) -> SelfMap[A]:
        """Return whether the array is NaN (but not null)."""

    # selection
    def where(self, condition: A, x: A | Any, y: A | Any, /) -> A:
        r"""Select `x` for true, `y` for false, and null for a null condition."""

    # comparison
    @property
    def equals(self) -> ArrayEqualityProto[A]: ...

    # reductions
    @property
    def nanmax(self) -> ReductionProto[A, R]: ...
    @property
    def nanmean(self) -> ReductionProto[A, R]: ...
    @property
    def nanmin(self) -> ReductionProto[A, R]: ...
    def nanstd(self, x: A, /, *, correction: int = 0) -> R: ...


class TabularArrayNamespace[A, R = Any, DataType = Any](
    ArrayNamespace[A, R, DataType], Protocol
):
    r"""Computational API for pandas and Polars series and PyArrow arrays."""

    @property
    def duration_ms(self) -> DataType: ...
    @property
    def duration_us(self) -> DataType: ...
    @property
    def duration_ns(self) -> DataType: ...
    @property
    def timestamp_ms(self) -> DataType: ...
    @property
    def timestamp_us(self) -> DataType: ...
    @property
    def timestamp_ns(self) -> DataType: ...
    @property
    def timestamp_ms_utc(self) -> DataType: ...
    @property
    def timestamp_us_utc(self) -> DataType: ...
    @property
    def timestamp_ns_utc(self) -> DataType: ...


# TODO: Use https://github.com/data-apis/array-api-typing once released
class FullArrayNamespace[A](ArrayNamespace[A, A], Protocol):
    r"""Complete Array API with additional kernels."""

    def __getattr__(self, name: str, /) -> Any: ...
