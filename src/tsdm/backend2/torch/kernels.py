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
    "supports_nan",
    "supports_null",
    "to_list",
]

import logging
from operator import ge, gt, le, lt
from typing import Any, overload

import array_api_compat.torch as xp
import torch
from torch import Tensor

from tsdm.backend2.abstract import (
    ArrayAPI_Extension,
    Axis,
    PyScalar,
    StandardDataTypes,
)
from tsdm.backend2.common import (
    DTypeError,
    ShapeError,
    UnsafeCastError,
    _lookup_dtype,
    _validate_interval_bounds,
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


def safe_cast(
    x: Tensor,
    dtype: DType,
    /,
    *,
    copy: bool = True,
    device: Device | None = None,
) -> Tensor:
    r"""Cast to the requested dtype and check that values are preserved."""
    UNSUPPORTED = "torch does not support casting Tensor[{}] to {}."
    UNSAFE = "Casting Tensor[{}] to {} did not preserve values."
    FAILED = "Failed to cast Tensor[{}] to {}."
    src_type = x.dtype
    tgt_type = dtype

    try:
        casted = xp.astype(x, tgt_type, copy=copy, device=device)
    except (NotImplementedError, TypeError, RuntimeError) as exc:
        raise NotImplementedError(UNSUPPORTED.format(src_type, tgt_type)) from exc
    except ValueError as exc:
        raise UnsafeCastError(FAILED.format(src_type, tgt_type)) from exc
    else:
        if not _equal_values(x, casted, equal_nan=True):
            raise UnsafeCastError(UNSAFE.format(src_type, tgt_type))

    try:
        # Note: A signedness change can round-trip even when the cast changes values.
        roundtripped = xp.astype(casted, src_type, copy=copy, device=device)
    except NotImplementedError, TypeError, RuntimeError:
        # WORKAROUND: do not raise when round trip is not implemented (e.g. int32 -> null)
        logger = logging.getLogger(__name__)
        logger.exception(UNSUPPORTED.format(tgt_type, src_type))
    except ValueError as exc:
        raise UnsafeCastError(FAILED.format(tgt_type, src_type)) from exc
    else:
        if not _equal_values(x, roundtripped, equal_nan=True):
            raise UnsafeCastError(UNSAFE.format(tgt_type, src_type))

    return casted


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
    strict: bool = True,
) -> bool:
    r"""Compare tensor shapes and values, optionally matching NaNs.

    See the [equality table][tsdm.backend2.protocols.ArrayAPI_Extension.array_equal].
    """
    if x.shape != y.shape:
        return False

    if strict and x.dtype != y.dtype:
        target_dtype = torch.result_type(x, y)
        try:
            x = safe_cast(x, target_dtype)
            y = safe_cast(y, target_dtype)
        except UnsafeCastError:
            return False

    return _equal_values(x, y, equal_nan=equal_nan)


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
