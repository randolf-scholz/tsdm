r"""Generator for helix motion."""

__all__ = ["Helix"]

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import multivariate_normal

from tsdm.random.distributions import RV

from .base import BaseIVP_Generator, Size


@dataclass(slots=True)
class Helix(BaseIVP_Generator):
    r"""Helix motion simulation.

    The particle moves at constant speed along the given direction and follows a
    circular path in the orthogonal plane. In coordinates aligned with that direction,
    the ideal trajectory is

    $$\begin{aligned}
        x(t) &= r\cos(ωt + ϕ) \\
        y(t) &= r\sin(ωt + ϕ) \\
        z(t) &= ρt
    \end{aligned}$$

    The corresponding differential equations are

    $$\begin{aligned}
        \dot{x} &= -ωy \\
        \dot{y} &= ωx \\
        \dot{z} &= ρ
    \end{aligned}$$

    Note:
        The orthogonal basis is computed using the
        [revised Frisvad algorithm](https://jcgt.org/published/0006/01/01/).
    """

    angular_velocity: float = 1.0
    r"""Angular velocity."""
    phase: float = 0.0
    r"""Initial angle in radians."""
    radius: float = 1.0
    r"""Radius of the helix."""
    pitch: float = 1.0
    r"""Pitch of the helix."""
    direction: tuple[float, float, float] = (0.0, 0.0, 1.0)
    r"""Direction of the helix."""

    def __post_init__(self) -> None:
        r"""Post-initialization hook."""
        # construct ONB using revised Frisvad algorithm
        d = np.array(self.direction)
        x, y, z = d

        s = np.copysign(1.0, z)
        a = -1.0 / (s + z)
        b = x * y * a
        u = np.array([1.0 + s * a * x**2, s * b, -s * x])
        v = np.array([b, s + a * y**2, -a * y])

        # get transformation matrix w.r.t. standard basis
        self.Q = np.stack([u, v, d], axis=-1)
        self.Q /= np.linalg.norm(self.Q, axis=0)
        self.Qt = self.Q.T  # cache transpose

    @property
    def initial_state_dist(self) -> RV:
        r"""Noise distribution."""
        return multivariate_normal(mean=np.zeros(3), cov=0.1, seed=self.rng)  # type: ignore

    @property
    def observation_noise_dist(self) -> RV:
        r"""Noise distribution."""
        return multivariate_normal(mean=np.zeros(3), cov=0.1, seed=self.rng)  # type: ignore

    # size=[...] -> Float[..., 3]
    def _get_initial_state_impl(self, *, size: Size = ()) -> NDArray:
        p = self.initial_state_dist
        size = (size,) if isinstance(size, int) else size
        # Restore singleton sample axes squeezed by SciPy.
        return p.rvs(size=size, random_state=self.rng).reshape((*size, 3))

    # Float[..., 3] -> Float[..., 3]
    def _make_observations_impl(self, state: NDArray, /) -> NDArray:
        r"""Add observation noise to the solution."""
        p = self.observation_noise_dist
        noise = p.rvs(size=state.shape[:-1], random_state=self.rng)
        # Restore singleton sample axes squeezed by scipy.stats.multivariate_normal.rvs.
        # https://github.com/scipy/scipy/issues/16278
        # https://github.com/scipy/scipy/issues/7689
        return state + noise.reshape(state.shape)

    def system(self, t: ArrayLike, state: ArrayLike) -> NDArray:
        r"""System function."""
        T = np.asarray(t)
        S = np.asarray(state)

        # 1. transform to a basis
        S = np.einsum("...i,ij->...j", S, self.Q)
        # 2. extract variables
        x = S[..., 0]
        y = S[..., 1]
        z = S[..., 2]
        # get the current angle (-> new phase)
        theta = np.arctan2(y, x)

        # 3. compute future state
        x = self.radius * np.cos(self.angular_velocity * T + theta)
        y = self.radius * np.sin(self.angular_velocity * T + theta)
        z = self.pitch * T + z

        result = np.stack([x, y, z], axis=-1)
        # 4. Transform back to the standard basis
        return np.einsum("...i,ij->...j", result, self.Qt)
