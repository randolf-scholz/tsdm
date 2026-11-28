r"""Tests for the helix generator."""

from typing import override

from tsdm.random.generators import Helix

from .fixtures import TestGenerator as GeneratorTestBase


class TestHelix(GeneratorTestBase):
    GENERATOR_TYPE = Helix

    @override
    def test_reproducible(self) -> None:
        super().test_reproducible()
