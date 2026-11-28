r"""Tests for the helix generator."""

from typing import override

import numpy as np

from tsdm.random.generators import Helix

from .fixtures import TestGenerator as GeneratorTestBase


class TestHelix(GeneratorTestBase):
    GENERATOR_TYPE = Helix

    def test_observation_shape(self) -> None:
        r"""Observation noise preserves singleton axes between other axes."""
        generator = self.make_generator(seed=0)
        state = np.zeros((2, 1, 4, 3))
        observations = generator.make_observations(state)
        assert observations.shape == state.shape

    @override
    def test_reproducible(self) -> None:
        super().test_reproducible()
