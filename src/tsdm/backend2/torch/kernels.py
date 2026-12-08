r"""PyTorch Array API namespace with TSDM extensions."""

__all__ = [
    # types
    "Scalar",
    "DType",
    "Device",
    "Namespace",
    # krenels
    "array_equal",
    "between",
    "drop_nan",
    "drop_null",
    "get_dtype",
    "is_null",
    "is_nan",
    "item",
    "masked_replace",
    "nanmax",
    "nanmean",  # thin wrapper of nanmean
    "nanmin",
    "nanstd",
    "outside",
    "remove_outliers",
    "safe_cast",
    "select_outliers",
    "shape",
    "split",  # thin wrapper of tensor_split
    "supports_nan",
    "supports_null",
    "to_list",
]

from collections.abc import Callable
from operator import ge, gt, le, lt
from typing import Any, cast, overload

import array_api_compat.torch as xp
import torch
from torch import Tensor

from tsdm.backend2.common import (
    DTypeError,
    ShapeError,
    UnsafeCastError,
    _lookup_dtype,
    _validate_interval_bounds,
    _validate_outlier_bounds,
)
from tsdm.backend2.protocols import (
    ArrayAPI_Extension,
    Axis,
    PyScalar,
    StandardDataTypes,
)

from . import data_types

type Scalar = bool | int | float | complex
type DType = torch.dtype
type Device = torch.device
type Namespace = ArrayAPI_Extension[
    Tensor,
    Scalar,
    DType,
    Device,
    StandardDataTypes[DType],
]

type DTypeArg = DType


def array_equal(x: Tensor, y: Tensor, /, *, equal_nan: bool = False) -> bool:
    r"""Compare tensor shapes and values, optionally matching NaNs.

    See the [equality table][tsdm.backend2.protocols.ArrayAPI_Extension.array_equal].
    """
    if x.shape != y.shape:
        return False

    # Preserve Array API dtype promotion for zero-dimensional tensors.
    r = x == y
    if (
        equal_nan
        and (x.dtype.is_floating_point or x.dtype.is_complex)
        and (y.dtype.is_floating_point or y.dtype.is_complex)
    ):
        r = r | (x.isnan() & y.isnan())
    return bool(r.all())


def safe_cast(
    x: Tensor,
    dtype: DType,
    /,
    *,
    same_value: bool = True,
    copy: bool = True,
    device: Device | None = None,
) -> Tensor:
    r"""Cast to the requested dtype and check that values are preserved."""
    error = UnsafeCastError(f"Could not safely cast array[{x.dtype}] to {dtype}.")

    try:
        y = xp.astype(x, dtype, copy=copy, device=device)
    except Exception as exc:
        raise error from exc

    if (
        not same_value
        and (dtype.is_floating_point or dtype.is_complex)
        and (x.dtype.is_floating_point or x.dtype.is_complex)
    ):
        # check for overflow and underflow ( finite -> inf and finite -> 0 )
        if not torch.all(
            ((x.real == 0.0) == (y.real == 0.0))
            & (x.real.isfinite() == y.real.isfinite())
            & (
                (x.imag == 0.0 if x.dtype.is_complex else True)
                == (y.imag == 0.0 if y.dtype.is_complex else True)
            )
            & (
                (x.imag.isfinite() if x.dtype.is_complex else True)
                == (y.imag.isfinite() if y.dtype.is_complex else True)
            )
        ).item():
            raise error

    elif same_value or dtype != torch.bool:
        try:
            restored = xp.astype(y, x.dtype, copy=copy, device=device)
        except Exception as exc:
            raise error from exc

        if not array_equal(x, restored, equal_nan=True):
            raise error

    return y


def item(x: Tensor, /) -> PyScalar:
    r"""Return the only element of the tensor."""
    try:
        return x.item()
    except RuntimeError:
        if (size := x.numel()) != 1:
            raise ShapeError(f"Expected a single array element, got {size}.") from None
        raise


def to_list(x: Tensor, /) -> PyScalar | list[PyScalar] | list[list[Any]]:
    r"""Return a scalar for shape `()` or a possibly nested Python list."""
    return x.tolist()


def shape(x: Tensor, /) -> torch.Size:
    r"""Return the shape of the tensor."""
    return x.shape


def split(
    x: Tensor, indices: Tensor | list[int], /, *, axis: int = 0
) -> tuple[Tensor, ...]:
    return torch.tensor_split(x, indices, dim=axis)


def is_null(x: Tensor, /) -> Tensor:
    return torch.zeros_like(x, dtype=torch.bool)


@overload
def get_dtype(arg: None, /) -> None: ...
@overload
def get_dtype(arg: Tensor | DTypeArg | str, /) -> DType: ...
def get_dtype(arg: Tensor | DTypeArg | str | None, /) -> DType | None:
    r"""Resolve a PyTorch dtype from a tensor, dtype, or name."""
    match arg:
        case None | torch.dtype():
            return arg
        case Tensor():
            return arg.dtype
        case str(name):
            if (dtype := _lookup_dtype(data_types, name)) is not None:
                return dtype
            dtype = getattr(torch, name.removeprefix("torch."), None)
            if isinstance(dtype, torch.dtype):
                return dtype
        case _:
            pass
    raise DTypeError(f"Could not resolve dtype from {arg!r}.")


def supports_null(_dtype: DType, /) -> bool:
    r"""Return false for PyTorch tensor dtypes."""
    return False


def supports_nan(dtype: DType, /) -> bool:
    r"""Detect floating-point and complex dtypes with a NaN representation."""
    return dtype.is_complex or (
        dtype.is_floating_point and dtype != torch.float4_e2m1fn_x2
    )


def is_nan(x: Tensor, /) -> Tensor:
    r"""Detect NaNs, with an all-false mask for dtypes without them."""
    if supports_nan(x.dtype):
        return torch.isnan(x)
    return torch.zeros_like(x, dtype=torch.bool)


def masked_replace(x: Tensor, mask: Tensor, replacement: Tensor | Scalar, /) -> Tensor:
    r"""Replace masked elements with values that can be cast losslessly."""
    other = torch.as_tensor(replacement, dtype=x.dtype, device=x.device)
    other = torch.broadcast_to(other, x.shape)
    return x.where(~mask, other)


def _interval_mask(
    x: Tensor,
    /,
    min: Tensor | Scalar | None,  # ruff: ignore[A002]
    max: Tensor | Scalar | None,  # ruff: ignore[A002]
    *,
    above: Tensor | Scalar | None,
    below: Tensor | Scalar | None,
    inside: bool,
) -> Tensor:
    _validate_interval_bounds(min=min, max=max, above=above, below=below)

    valid = torch.ones_like(x, dtype=torch.bool)
    has_nan = is_nan(x)

    for bound, compare in ((min, ge), (max, le), (above, gt), (below, lt)):
        if bound is None:
            continue

        # Give both operands the same rank so scalar promotion cannot narrow a bound.
        # for example, `tensor([1,2,255], dtype=torch.uint8) >= -1` actually returns [F,F,T]
        bound_tensor = torch.as_tensor(bound, device=x.device)
        values, limits = torch.broadcast_tensors(x, bound_tensor)
        valid = valid & compare(values, limits)
        has_nan = has_nan | is_nan(limits)

    return (valid if inside else ~valid) & ~has_nan


def between(
    x: Tensor,
    /,
    min: Tensor | Scalar | None = None,  # ruff: ignore[A002]
    max: Tensor | Scalar | None = None,  # ruff: ignore[A002]
    *,
    above: Tensor | Scalar | None = None,
    below: Tensor | Scalar | None = None,
) -> Tensor:
    r"""Return a boolean mask of present values inside the interval."""
    return _interval_mask(x, min, max, above=above, below=below, inside=True)


def outside(
    x: Tensor,
    /,
    min: Tensor | Scalar | None = None,  # ruff: ignore[A002]
    max: Tensor | Scalar | None = None,  # ruff: ignore[A002]
    *,
    above: Tensor | Scalar | None = None,
    below: Tensor | Scalar | None = None,
) -> Tensor:
    r"""Return a boolean mask of present values outside the interval."""
    return _interval_mask(x, min, max, above=above, below=below, inside=False)


def drop_null(x: Tensor, /) -> Tensor:
    r"""Return a one-dimensional tensor unchanged."""
    if x.ndim != 1:
        raise ShapeError("drop_null requires a one-dimensional tensor.")
    return x


def drop_nan(x: Tensor, /) -> Tensor:
    r"""Remove NaNs from a one-dimensional tensor."""
    if x.ndim != 1:
        raise ShapeError("drop_nan requires a one-dimensional tensor.")
    return x[~x.isnan()] if x.is_floating_point() or x.is_complex() else x


def select_outliers(
    x: Tensor,
    /,
    *,
    lower_bound: Scalar | Tensor | None,
    upper_bound: Scalar | Tensor | None,
    lower_inclusive: bool | None,
    upper_inclusive: bool | None,
) -> Tensor:
    r"""Select values outside the supplied scalar bounds."""
    _validate_outlier_bounds(
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        lower_inclusive=lower_inclusive,
        upper_inclusive=upper_inclusive,
    )

    outliers = torch.zeros_like(x, dtype=torch.bool)
    for bound, compare in (
        (lower_bound, lt if lower_inclusive else le),
        (upper_bound, gt if upper_inclusive else ge),
    ):
        if bound is not None:
            compare_tensor = cast(
                "Callable[[Tensor, Scalar | Tensor], Tensor]", compare
            )
            outliers = outliers | compare_tensor(x, bound)
    return outliers


def remove_outliers(
    x: Tensor,
    /,
    *,
    drop: bool = True,
    lower_bound: Scalar | Tensor | None,
    upper_bound: Scalar | Tensor | None,
    lower_inclusive: bool | None,
    upper_inclusive: bool | None,
) -> Tensor:
    r"""Filter outliers from a one-dimensional tensor or replace them with NaN."""
    if x.ndim != 1:
        raise ShapeError("remove_outliers requires a one-dimensional tensor.")
    if lower_bound is None and upper_bound is None:
        return x
    outliers = select_outliers(
        x,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        lower_inclusive=lower_inclusive,
        upper_inclusive=upper_inclusive,
    )
    return x[~outliers] if drop else torch.where(outliers, torch.nan, x)


def nanmax(x: Tensor, /, *, axis: Axis = None, keepdims: bool = False) -> Tensor:
    r"""Return the maximum along the selected axes, ignoring NaNs."""
    dim = axis if axis is not None else tuple(range(x.ndim))
    if dim == ():
        return x
    if not x.is_floating_point():
        return x.amax(dim=dim, keepdim=keepdims)

    mask = x.isnan()
    return (
        x
        .masked_fill(mask, -torch.inf)
        .amax(dim=dim, keepdim=keepdims)
        .masked_fill(mask.all(dim=dim, keepdim=keepdims), torch.nan)
    )


def nanmin(x: Tensor, /, *, axis: Axis = None, keepdims: bool = False) -> Tensor:
    r"""Return the minimum along the selected axes, ignoring NaNs."""
    dim = axis if axis is not None else tuple(range(x.ndim))
    if dim == ():
        return x
    if not x.is_floating_point():
        return x.amin(dim=dim, keepdim=keepdims)

    mask = x.isnan()
    return (
        x
        .masked_fill(mask, torch.inf)
        .amin(dim=dim, keepdim=keepdims)
        .masked_fill(mask.all(dim=dim, keepdim=keepdims), torch.nan)
    )


def nanmean(x: Tensor, /, *, axis: Axis = None, keepdims: bool = False) -> Tensor:
    r"""Return the mean along the selected axes, ignoring NaNs."""
    if axis == ():
        # PyTorch reduces all dimensions for dim=(). Reduce a singleton instead.
        x, axis, keepdims = x.unsqueeze(-1), -1, False
    return torch.nanmean(x, dim=axis, keepdim=keepdims)


def nanstd(
    x: Tensor,
    /,
    *,
    axis: Axis = None,
    correction: float = 0,
    keepdims: bool = False,
) -> Tensor:
    r"""Return the standard deviation along the selected axes, ignoring NaNs."""
    dim = axis if axis is not None else tuple(range(x.ndim))
    assert correction >= 0
    if not (x.is_floating_point() or x.is_complex()):
        raise DTypeError("Expected a floating-point or complex tensor.")
    if dim == ():
        x, dim, keepdims = x.unsqueeze(-1), -1, False

    mask = x.isnan()
    count = (~mask).sum(dim=dim, keepdim=True)
    dof = count - correction

    mu = nanmean(x, axis=dim, keepdims=True)
    r = (x - mu).masked_fill(mask, 0).abs()
    scaled = r / dof.sqrt()
    result = scaled.square().sum(dim=dim, keepdim=True).sqrt()
    return result if keepdims else result.squeeze(dim)
