r"""Encoders for pandas Series and DataFrame."""

__all__ = [
    "converters",
    "csv",
    "cyclic",
    "triplet",
    # constants
    "ENCODERS",
    "CSVEncoder",
    "FrameEncoder",
    "CyclicEncoder",
    "CalendarFeatureEncoder",
    "CalendarEncoder",
    "TripletDecoder",
    "TripletEncoder",
]

from . import converters, csv, cyclic, triplet
from .calendar import CalendarEncoder, CalendarFeatureEncoder
from .converters import *  # ruff: ignore[F403]
from .csv import CSVEncoder
from .cyclic import CyclicEncoder
from .frame_encoder import FrameEncoder
from .triplet import TripletDecoder, TripletEncoder

__all__ += converters.__all__

ENCODERS = {
    "CSVEncoder"                : CSVEncoder,
    "CalendarEncoder"           : CalendarEncoder,
    "CalendarFeatureEncoder"    : CalendarFeatureEncoder,
    "CyclicEncoder"             : CyclicEncoder,
    "FrameAsDict"               : converters.FrameAsDict,
    "FrameAsTensor"             : converters.FrameAsTensor,
    "FrameAsTensorDict"         : converters.FrameAsTensorDict,
    "FrameDTypeConverter"       : converters.FrameDTypeConverter,
    "FrameEncoder"              : FrameEncoder,
    "TripletDecoder"            : TripletDecoder,
    "TripletEncoder"            : TripletEncoder,
}  # fmt: skip
r"""Dictionary of all pandas-specific encoders."""
