r"""Shared kernels for Array API backends."""

__all__ = ["equals", "is_null"]


from array_api_compat import array_namespace, is_numpy_array, is_torch_array

from .kernels import StandardArray


def equals[A: StandardArray](x: A, y: A, /, *, equal_nan: bool = False) -> bool:
    r"""Compare array shapes and values, optionally matching NaNs.

    See the [equality table][tsdm.backend2.protocols.ArrayEqualityProto].
    """
    if x.shape != y.shape:
        return False

    xp = array_namespace(x, y)
    equal = xp.equal(x, y)
    floating = ("real floating", "complex floating")
    if equal_nan and xp.isdtype(x.dtype, floating) and xp.isdtype(y.dtype, floating):
        x_nan, y_nan = xp.isnan(x), xp.isnan(y)
        equal = xp.where(x_nan | y_nan, x_nan & y_nan, equal)
    return bool(xp.all(equal))


def is_null[A: StandardArray](x: A, /) -> A:
    r"""Return an all-false boolean mask for an ordinary NumPy or PyTorch array."""
    if is_numpy_array(x) or is_torch_array(x):
        xp = array_namespace(x)
        return xp.zeros_like(x, dtype=xp.bool)

    backend_name = type(x).__module__.partition(".")[0]
    raise NotImplementedError(f"{backend_name} not supported")
