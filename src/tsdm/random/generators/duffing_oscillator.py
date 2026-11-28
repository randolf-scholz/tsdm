r"""Duffing Oscillator Simulation."""

__all__ = ["DuffingOscillator"]

from dataclasses import KW_ONLY, dataclass, field

import numpy as np
from numpy.random import Generator, default_rng
from numpy.typing import ArrayLike, NDArray

from .base import BaseIVP_Generator, Size


@dataclass(slots=True)
class DuffingOscillator(BaseIVP_Generator):
    r"""Duffing Oscillator Simulation.

    The state comprises position $x$ and velocity $v$.

    $$\begin{aligned}
        \dot{x} &= v \\
        \dot{v} &= -δv - αx - βx³ + γ\cos(ωt)
    \end{aligned}$$

    References:
        - [Duffing equation](https://en.wikipedia.org/wiki/Duffing_equation).
    """

    _: KW_ONLY

    alpha: float = 1.0
    r"""Linear stiffness."""
    beta: float = 1.0
    r"""Nonlinear stiffness."""
    delta: float = 0.0
    r"""Damping coefficient (default: undamped)."""
    gamma: float = 0.0
    r"""Amplitude of periodic driving force (default: no driving force)."""
    omega: float = 1.0
    r"""Angular frequency of periodic driving force."""
    observation_noise: float = 0.05
    r"""Standard deviation of the independent Gaussian observation noise."""

    rng: Generator = field(
        default_factory=default_rng, init=False, repr=False, compare=False
    )
    r"""Internal random number generator."""

    def _get_initial_state_impl(self, *, size: Size = ()) -> NDArray:
        r"""Sample independent standard normal positions and velocities."""
        size = (size,) if isinstance(size, int) else size
        return self.rng.standard_normal(size=(*size, 2))

    def _make_observations_impl(self, state: NDArray, /) -> NDArray:
        r"""Add independent Gaussian noise to each state component."""
        return state + self.rng.normal(scale=self.observation_noise, size=state.shape)

    def system(self, t: ArrayLike, state: ArrayLike) -> NDArray:
        r"""Evaluate the vector field over broadcast-compatible times and states."""
        t = np.asarray(t)
        state = np.asarray(state)
        x = state[..., 0]
        v = state[..., 1]
        acceleration = (
            -self.delta * v
            - self.alpha * x
            - self.beta * x**3
            + self.gamma * np.cos(self.omega * t)
        )
        return np.stack(np.broadcast_arrays(v, acceleration), axis=-1)
