r"""Encoder that serializes as CSV file."""

__all__ = ["CSVEncoder"]

from collections.abc import Callable, Mapping
from dataclasses import KW_ONLY, dataclass
from os import PathLike
from pathlib import Path
from typing import ClassVar

import pandas as pd

from tsdm.encoders.base import StaticEncoder
from tsdm.types.aliases import FilePath
from tsdm.utils import pretty_repr


@pretty_repr
@dataclass(slots=True)
class CSVEncoder(StaticEncoder[pd.DataFrame, Path]):
    r"""Encode the data into a CSV file.

    Args:
        destination: Fixed path or function that generates the CSV filename.
        csv_read_options: The options for the read_csv function.
        csv_write_options: The options for the to_csv function.
    """

    PARAMETERS: ClassVar[tuple[str, ...]] = (
        "destination",
        "csv_read_options",
        "csv_write_options",
    )

    destination: FilePath | Callable[[pd.DataFrame], FilePath]

    _: KW_ONLY

    csv_read_options: Mapping[str, object] = frozendict()
    csv_write_options: Mapping[str, object] = frozendict(index=False)

    def encode(self, data: pd.DataFrame, /) -> Path:
        path = Path(
            self.destination
            if isinstance(self.destination, str | PathLike)
            else self.destination(data)
        )
        data.to_csv(path, **self.csv_write_options)
        return path

    def decode(self, str_or_path: FilePath, /) -> pd.DataFrame:
        return pd.read_csv(str_or_path, **self.csv_read_options)
