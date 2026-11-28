r"""Shared tests for initial value problem generators."""

from typing import ClassVar

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from numpy.typing import NDArray

from tsdm.random.generators import BaseIVP_Generator, Size


class TestGenerator:
    r"""Shared sampling tests for subclasses of `BaseIVP_Generator`."""

    GENERATOR_TYPE: ClassVar[type[BaseIVP_Generator]]
    TIMESTAMPS: ClassVar[NDArray] = np.linspace(0.0, 1.0, 16)
    BATCH_SHAPE: ClassVar[list[tuple[int, ...]]] = [(), (6,), (1, 2, 3)]

    def make_generator(self, *, seed: int) -> BaseIVP_Generator:
        r"""Create an independent generator initialized with the given seed."""
        generator = self.GENERATOR_TYPE()
        generator.set_rng(seed)
        return generator

    def sample(self, generator: BaseIVP_Generator, /, *, size: Size = ()) -> NDArray:
        r"""Draw trajectories using the instance's initialized random stream."""
        return generator.rvs(self.TIMESTAMPS, size=size, random_state=generator.rng)

    def test_reproducible(self) -> None:
        r"""Independently initialized generators with the same seed agree exactly."""
        seed = 0
        first = self.make_generator(seed=seed)
        second = self.make_generator(seed=seed)

        actual = self.sample(first)
        expected = self.sample(second)

        assert_array_equal(actual, expected, strict=True)

    @pytest.mark.parametrize("batch_shape", BATCH_SHAPE)
    def test_batched_sampling(self, batch_shape: tuple[int, ...]) -> None:
        r"""Sampling adds the requested batch dimensions before the trajectory axes."""
        # Keep the sampled initial populations nonnegative for Lotka–Volterra.
        seed = 7
        batch = self.sample(self.make_generator(seed=seed), size=batch_shape)
        single = self.sample(self.make_generator(seed=seed))
        assert batch.shape == (*batch_shape, *single.shape)
