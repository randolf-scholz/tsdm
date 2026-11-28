r"""Tests for the Duffing oscillator generator."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from tsdm.random.generators import DuffingOscillator, ScipyIVPSolver

from .fixtures import TestGenerator as GeneratorTestBase


class TestDuffingOscillator(GeneratorTestBase):
    GENERATOR_TYPE = DuffingOscillator

    def test_batched_ivp_solutions(self) -> None:
        r"""The configured SciPy solver integrates each initial state independently."""
        solver = ScipyIVPSolver(DuffingOscillator().system)
        initial_states = np.array([[1.0, 0.0], [0.0, 1.0]])
        expected = np.stack(
            [solver(self.TIMESTAMPS, y0=state) for state in initial_states]
        )
        actual = solver(self.TIMESTAMPS, y0=initial_states[None, ...])

        assert_allclose(actual, expected[None, ...], strict=True)

    @pytest.mark.parametrize("batch_shape", [(), (2,)])
    def test_incomplete_ivp_solution(self, batch_shape: tuple[int, ...]) -> None:
        r"""The solver raises when a trajectory blows up before the grid ends."""
        solver = ScipyIVPSolver(DuffingOscillator(alpha=0.0, beta=-1.0).system)
        initial_states = np.broadcast_to([1.0, 1.0], (*batch_shape, 2))
        times = np.linspace(0.0, 4.0, 9)

        with pytest.raises(RuntimeError, match="did not produce full trajectory"):
            solver(times, y0=initial_states)

    def test_system(self) -> None:
        r"""The acceleration includes damping and time-dependent forcing."""
        generator = DuffingOscillator(
            alpha=2.0, beta=0.5, delta=0.25, gamma=3.0, omega=2.0
        )
        times = np.array([0.0, np.pi / 2])
        state = np.array([2.0, -1.0])

        actual = generator.system(times, state)
        expected = np.array([[-1.0, -4.75], [-1.0, -10.75]])

        assert_allclose(actual, expected, strict=True)
