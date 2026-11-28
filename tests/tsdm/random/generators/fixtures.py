r"""Shared tests for initial value problem generators."""

from typing import ClassVar

import numpy as np
from numpy.testing import assert_array_equal
from numpy.typing import NDArray

from tsdm.random.generators import BaseIVP_Generator


class TestGenerator:
    r"""Shared sampling tests for subclasses of `BaseIVP_Generator`."""

    GENERATOR_TYPE: ClassVar[type[BaseIVP_Generator]]
    TIMESTAMPS: ClassVar[NDArray] = np.linspace(0.0, 1.0, 16)

    def make_generator(self, *, seed: int) -> BaseIVP_Generator:
        r"""Create an independent generator initialized with the given seed."""
        generator = self.GENERATOR_TYPE()
        generator.set_rng(seed)
        return generator

    def sample(self, generator: BaseIVP_Generator, /) -> NDArray:
        r"""Draw one trajectory using the instance's initialized random stream."""
        return generator.rvs(self.TIMESTAMPS, random_state=generator.rng)

    def test_reproducible(self) -> None:
        r"""Independently initialized generators with the same seed agree exactly."""
        seed = 0
        first = self.make_generator(seed=seed)
        second = self.make_generator(seed=seed)

        actual = self.sample(first)
        expected = self.sample(second)

        assert_array_equal(actual, expected, strict=True)
