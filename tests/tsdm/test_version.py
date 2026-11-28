r"""Test the package version."""

from importlib import metadata

import tsdm


def test_version_matches_distribution_metadata() -> None:
    r"""The public package version matches the installed distribution version."""
    assert tsdm.__version__ == metadata.version("tsdm")
