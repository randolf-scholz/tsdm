r"""Tests for the Cartesian damped pendulum generator."""

from tsdm.random.generators import DampedPendulumXY

from .fixtures import TestGenerator as GeneratorTestBase


class TestDampedPendulumXY(GeneratorTestBase):
    GENERATOR_TYPE = DampedPendulumXY
