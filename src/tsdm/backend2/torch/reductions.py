r"""Reductions of PyTorch tensors.

Kept apart from the other kernels because `all` and `any` shadow the builtins.
Kernel modules must not import this one, and should reduce with native operations.

`all` and `any` extend the utility functions of the Python Array API standard.
`nanmax`, `nanmean`, `nanmin`, and `nanstd` are TSDM extensions that skip NaNs,
modeled on its statistical functions `max`, `mean`, `min`, and `std`.

References:
    - [Array API utility functions](https://data-apis.org/array-api/latest/API_specification/utility_functions.html)
    - [Array API statistical functions](https://data-apis.org/array-api/latest/API_specification/statistical_functions.html)
"""

__all__ = [
    "all",
    "any",
    "nanmax",
    "nanmean",  # thin wrapper of nanmean
    "nanmin",
    "nanstd",
]

import array_api_compat.torch as xp
import torch
from torch import Tensor

from tsdm.backend2.abstract import Axis
from tsdm.backend2.dtypes import DTypeError


def all(  # ruff: ignore[A001]
    x: Tensor,
    /,
    *,
    axis: Axis = None,
    keepdims: bool = False,
    skip_nulls: bool = False,  # ruff: ignore[ARG001]
) -> Tensor:
    r"""Test whether all elements are nonzero. Tensors have no nulls."""
    return xp.all(x, axis=axis, keepdims=keepdims)


def any(  # ruff: ignore[A001]
    x: Tensor,
    /,
    *,
    axis: Axis = None,
    keepdims: bool = False,
    skip_nulls: bool = False,  # ruff: ignore[ARG001]
) -> Tensor:
    r"""Test whether any element is nonzero. Tensors have no nulls."""
    return xp.any(x, axis=axis, keepdims=keepdims)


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
