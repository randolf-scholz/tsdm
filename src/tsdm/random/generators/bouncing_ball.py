r"""Bouncing Ball Simulation.

References:
    - [Bouncing ball example](https://github.com/rtqichen/torchdiffeq/blob/master/examples/bouncing_ball.py).
    - Neural Continuous-Discrete State Space Models <br>
      Abdul Fatir Ansari, Alvin Heng, Andre Lim, Harold Soh <br>
      Proceedings of the 40th International Conference on Machine Learning <br>
      <https://proceedings.mlr.press/v202/ansari23a.html> <br>
      <https://github.com/clear-nus/NCDSSM>
"""

__all__ = ["BouncingBall"]

from dataclasses import KW_ONLY, dataclass
from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import truncnorm

from .base import BaseIVP_Generator, Size


@dataclass(slots=True)
class BouncingBall(BaseIVP_Generator):
    r"""Bouncing ball simulation.

    The position $x$ and noisy observation $y$ stay within $[-1, 1]$.
    Bounce times are computed exactly, and each bounce reverses the velocity.
    Observations $yₖ$ are sampled from a truncated normal distribution.

    For an initial velocity $v₀ ≠ 0$, the full period is
    $2(xₘₐₓ - xₘᵢₙ)/|v₀|$, or $4/|v₀|$ for the default bounds.
    """

    _: KW_ONLY

    x_min: Final[float] = -1.0
    r"""Lower bound of the ball's position."""
    x_max: Final[float] = +1.0
    r"""Upper bound of the ball's position."""
    v_min: Final[float] = 0.05
    r"""Minimum speed of the ball."""
    v_max: Final[float] = 0.5
    r"""Maximum speed of the ball."""
    y_noise: Final[float] = 0.05
    r"""Standard deviation of the observation noise."""

    def _get_initial_state_impl(self, *, size: Size = ()) -> NDArray:
        r"""Generate one or more initial states $y₀$."""
        x0 = self.rng.uniform(low=self.x_min, high=self.x_max, size=size)
        d0 = self.rng.choice([-1, 1], size=size)
        v0 = d0 * self.rng.uniform(low=self.v_min, high=self.v_max, size=size)
        return np.stack([x0, v0], axis=-1)

    def _make_observations_impl(self, state: NDArray, /) -> NDArray:
        r"""Create observations from the solution."""
        x = state[..., 0]
        # sample from truncated normal distribution
        # cf. https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.truncnorm.html
        lower = (self.x_min - x) / self.y_noise
        upper = (self.x_max - x) / self.y_noise
        y = truncnorm.rvs(
            lower,
            upper,
            loc=x,
            scale=self.y_noise,
            size=x.shape,
            random_state=self.rng,
        )
        return np.asarray(y)

    def _solve_ivp_impl(self, t: ArrayLike, *, y0: ArrayLike) -> NDArray:
        r"""Solve the initial value problem.

        Note:
            Vectorization across arbitrary batch shapes has not been verified.
        """
        # cast to array
        t = np.asarray(t)
        y0 = np.asarray(y0)

        # separate x and v
        x0 = y0[..., 0]
        v0 = y0[..., 1]

        # mod-out period ⇝ at most 2 bounces
        half_period = (self.x_max - self.x_min) / abs(v0)
        t = np.mod.outer(t, 2 * half_period)

        next_wall = np.sign(v0)  # the next wall the ball will hit
        t1 = (next_wall - x0) / v0  # first bounce
        t2 = t1 + half_period  # second bounce

        # 3-fold distinction
        x = np.select(
            [
                t <= t1,  # no bounce
                (t > t1) & (t <= t2),  # one bounce
                t > t2,  # two bounces
            ],
            [
                x0 + v0 * t,
                next_wall - v0 * (t - t1),
                -next_wall + v0 * (t - t2),
            ],
        )
        v = np.select(
            [
                t <= t1,  # no bounce
                (t > t1) & (t <= t2),  # one bounce
                t > t2,  # two bounces
            ],
            [
                v0,
                -v0,
                v0,
            ],
        )

        # move time axis to the back
        x = np.moveaxis(x, 0, -1)
        v = np.moveaxis(v, 0, -1)

        return np.stack([x, v], axis=-1)

    def validate_solution(self, sol: NDArray, /) -> None:
        r"""Validate constraints on the solution."""
        x = sol[..., 0]
        if (x_min := x.min()) < self.x_min:
            raise ValueError(f"Lower bound violated: {x_min}<{self.x_min}.")
        if (x_max := x.max()) > self.x_max:
            raise ValueError(f"Upper bound violated: {x_max}>{self.x_max}.")

    def validate_observations(self, x: NDArray, /) -> None:
        if (x_min := x.min()) < self.x_min:
            raise ValueError(f"Lower bound violated: {x_min}<{self.x_min}.")
        if (x_max := x.max()) > self.x_max:
            raise ValueError(f"Upper bound violated: {x_max}>{self.x_max}.")
