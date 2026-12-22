r"""Common type aliases for paths, shapes, mappings, and tensor indices."""

__all__ = [
    # path types
    "FilePath",
    "FileStream",
    # argument types
    "Axis",
    # nested
    "JSON",
    "TOML",
    "YAML",
]

import os
from datetime import datetime
from typing import IO

type FilePath = str | os.PathLike[str]  # includes pathlib.Path
r"""Type alias for strings and path-like objects identifying files."""
type FileStream = IO[bytes]  # Note: io.BytesIO <: IO[bytes]
r"""Type alias for binary file-like objects."""
type Axis = tuple[int, ...] | int | None
r"""Type alias for a single axis, a tuple of axes, or `None` for all axes."""

type JSON = list[JSON] | dict[str, JSON] | (None | bool | int | float | str)
r"""Type alias for JSON values with recursively nested lists and string-keyed dictionaries."""
type YAML = list[YAML] | dict[str, YAML] | (None | bool | int | float | str | datetime)
r"""Type alias for YAML-like values with nested lists and string-keyed dictionaries.

This alias models a subset of YAML values, including `datetime` leaves.
"""
type TOML = list[TOML] | dict[str, TOML] | (None | bool | int | float | str | datetime)
r"""Type alias for TOML-like values with nested lists and string-keyed dictionaries.

This in-memory representation includes `None`; it does not enforce TOML's
serialization constraints.
"""
