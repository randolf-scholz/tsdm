r"""PyTorch Array API namespace with TSDM extensions."""

__all__ = [
    "allclose",
    "array_equal",
    "between",
    "drop_nan",
    "drop_null",
    "is_null",
    "isclose",
    "item",
    "masked_replace",
    "nanmax",
    "nanmean",  # thin wrapper of nanmean
    "nanmin",
    "nanstd",
    "outside",
    "safe_cast",
    "shape",
    "split",  # thin wrapper of tensor_split
    "to_list",
]

from math import inf
from operator import ge, gt, le, lt
from typing import Any

import array_api_compat.torch as xp
import torch
from torch import Tensor

from tsdm.backend2.abstract import Axis, PyScalar
from tsdm.backend2.common import (
    ShapeError,
    _validate_interval_bounds,
    _validate_tolerances,
    generic_array_equal,
    generic_safe_cast,
)
from tsdm.backend2.dtypes import DTypeError

from .aliases import (
    DataType,
    DeviceType as Device,
    ScalarType as Scalar,
)


def isclose(
    x: Tensor,
    y: Tensor,
    /,
    *,
    rtol: float,
    atol: float,
    equal_nan: bool = False,
) -> Tensor:
    r"""Compare broadcast values using the larger of the two tolerances.

    Raises:
        DTypeError: If either tensor has an unsigned integer dtype.
    """
    _validate_tolerances(rtol=rtol, atol=atol)
    if any(xp.isdtype(tensor.dtype, "unsigned integer") for tensor in (x, y)):
        raise DTypeError("PyTorch closeness does not support unsigned integers.")
    distance = (x - y).abs()
    close = distance <= atol
    if rtol == inf:
        close = close | (y != 0)
    elif rtol:
        reference = y.abs()
        overflow = distance.isinf() | reference.isinf()
        xs, ys = x * 0.25, y * 0.25
        scaled = (xs - ys).abs() <= rtol * ys.abs()
        close = close | torch.where(overflow, scaled, distance <= rtol * reference)

    finite = x.isfinite() & y.isfinite()
    close = (finite & close) | (~finite & (x == y))
    if equal_nan:
        close = close | (x.isnan() & y.isnan())
    return close


def allclose(
    x: Tensor,
    y: Tensor,
    /,
    *,
    rtol: float,
    atol: float,
    equal_nan: bool = False,
) -> bool:
    r"""Return whether all broadcast values compare close."""
    return bool(isclose(x, y, rtol=rtol, atol=atol, equal_nan=equal_nan).all())


def safe_cast(
    x: Tensor,
    dtype: DataType,
    /,
    *,
    copy: bool = True,
    device: Device | None = None,
) -> Tensor:
    r"""Cast to the requested dtype and check that values are preserved."""
    return generic_safe_cast(
        x,
        x.dtype,
        dtype,
        copy=copy,
        device=device,
        cast_fn=xp.astype,
        equal_fn=_equal_values,
        cast_failed=ValueError,
        cast_unsupported=NotImplementedError,
        equal_unsupported=NotImplementedError,
    )


def _equal_values(x: Tensor, y: Tensor, /, *, equal_nan: bool) -> bool:
    r"""Compare same-shaped tensors using native dtype promotion."""
    if not equal_nan:
        return torch.equal(x, y)

    matches = (x == y) | (x.isnan() & y.isnan())

    return bool(matches.all())


def array_equal(
    x: Tensor,
    y: Tensor,
    /,
    *,
    equal_nan: bool = False,
) -> bool:
    r"""Compare tensor shapes and values, optionally matching NaNs.

    See the [equality table][tsdm.backend2.abstract.ArrayAPI_Checked.array_equal].
    """
    if x.shape != y.shape:
        return False

    return generic_array_equal(
        x,
        y,
        x_dtype=x.dtype,
        y_dtype=y.dtype,
        equal_nan=equal_nan,
        result_type_fn=torch.result_type,
        cast_fn=safe_cast,
        equal_fn=_equal_values,
    )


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
    has_nan = x.isnan()

    for bound, compare in ((min, ge), (max, le), (above, gt), (below, lt)):
        if bound is None:
            continue

        # Give both operands the same rank so scalar promotion cannot narrow a bound.
        # for example, `tensor([1,2,255], dtype=torch.uint8) >= -1` actually returns [F,F,T]
        bound_tensor = torch.as_tensor(bound, device=x.device)
        values, limits = torch.broadcast_tensors(x, bound_tensor)
        valid = valid & compare(values, limits)
        has_nan = has_nan | limits.isnan()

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
