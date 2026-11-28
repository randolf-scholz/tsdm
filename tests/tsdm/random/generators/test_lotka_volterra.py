r"""Tests for the Lotka–Volterra generator."""

from tsdm.random.generators import LotkaVolterra

from .fixtures import TestGenerator as GeneratorTestBase


class TestLotkaVolterra(GeneratorTestBase):
    GENERATOR_TYPE = LotkaVolterra
