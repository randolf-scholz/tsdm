r"""Tests for the SIR generator."""

from tsdm.random.generators import SIR

from .fixtures import TestGenerator as GeneratorTestBase


class TestSIR(GeneratorTestBase):
    GENERATOR_TYPE = SIR
