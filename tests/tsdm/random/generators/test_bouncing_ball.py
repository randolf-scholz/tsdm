r"""Tests for the bouncing ball generator."""

from typing import override

from tsdm.random.generators import BouncingBall

from .fixtures import TestGenerator as GeneratorTestBase


class TestBouncingBall(GeneratorTestBase):
    GENERATOR_TYPE = BouncingBall

    @override
    def test_reproducible(self) -> None:
        super().test_reproducible()
