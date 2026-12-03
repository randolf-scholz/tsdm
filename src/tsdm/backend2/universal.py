r"""Shared kernels for Array API backends."""

__all__ = ["equals"]


from array_api_compat import array_namespace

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
