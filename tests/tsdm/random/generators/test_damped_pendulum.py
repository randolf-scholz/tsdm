r"""Tests for the damped pendulum generator."""

from tsdm.random.generators import DampedPendulum

from .fixtures import TestGenerator as GeneratorTestBase


class TestDampedPendulum(GeneratorTestBase):
    GENERATOR_TYPE = DampedPendulum
