r"""Tests for the Duffing oscillator generator."""

import numpy as np
from numpy.testing import assert_allclose

from tsdm.random.generators import DuffingOscillator

from .fixtures import TestGenerator as GeneratorTestBase


class TestDuffingOscillator(GeneratorTestBase):
    GENERATOR_TYPE = DuffingOscillator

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
