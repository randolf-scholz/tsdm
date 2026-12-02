r"""Positional encoding for numpy."""

__all__ = ["PositionalEncoder"]

from dataclasses import KW_ONLY, InitVar, dataclass, field
from typing import ClassVar, Final

import numpy as np
from numpy.typing import NDArray

from tsdm.types import SupportsArrayUfunc
from tsdm.utils import pretty_repr

from .base import StaticEncoder


@pretty_repr
@dataclass(slots=True)
class PositionalEncoder[T: SupportsArrayUfunc](StaticEncoder[T, T]):
    r"""Encode time using sine and cosine components.

    $$\begin{aligned}
        sₖ &= τ^{-2k/d} \\
        z(t) &= (\sin(s₀t), …, \sin(sₘ₋₁t), \cos(s₀t), …, \cos(sₘ₋₁t))
    \end{aligned}$$

    Here $d$ is `num_dim`, $τ$ is `scale`, and $m$ is the length of
    `arange(0, num_dim + 2, 2)`. Use a positive dimension and scale.
    The output has $2m$ components along its last axis.
    Decoding uses the arcsine of the first component, so it recovers the input
    only on $[-π/2, π/2]$.

    Args:
        scale: Scale factor for positional encoding.
        num: Number of dimensions.

    Attributes:
        scales: Scale factors for positional encoding.
    """

    PARAMETERS: ClassVar[tuple[str, ...]] = ("scales",)

    scale: InitVar[float]

    _: KW_ONLY

    num: InitVar[int]

    # dependent fields
    scales: Final[NDArray] = field(init=False)

    def __post_init__(self, scale: float, num: int) -> None:
        self.scales = float(scale) ** (-np.arange(0, num + 2, 2) / num)  # type: ignore
        if self.scales[0] != 1.0:
            raise ValueError("Initial scale must be 1.0")

    # Float[...] -> Float[..., 2D]
    def encode[Arr: SupportsArrayUfunc](self, x: Arr, /) -> Arr:
        # Note: we simply concatenate the sin and cosine terms without interleaving them.
        z = np.einsum("..., d -> ...d", x, self.scales)
        return np.concatenate([np.sin(z), np.cos(z)], axis=-1)  # type: ignore

    # Float[..., 2D] -> Float[...]
    def decode[Arr: SupportsArrayUfunc](self, y: Arr, /) -> Arr:
        return np.arcsin(y[..., 0])  # type: ignore
