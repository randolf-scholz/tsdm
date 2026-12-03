r"""pandas kernel implementations."""

__all__ = ["nanmax"]

from typing import Any, cast

import pandas as pd
from pandas.api.typing import NAType
from pandas.api.typing.aliases import Scalar

type PandasScalar = Scalar | NAType


def nanmax(x: pd.Series[Any], /) -> PandasScalar:
    return cast("PandasScalar", x.max(skipna=True))
