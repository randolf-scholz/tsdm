r"""Time Series Datasets and Models (TSDM)."""

__all__ = [
    # Constants
    "__version__",
    # Sub-Modules
    "backend",
    "config",
    "datasets",
    "encoders",
    "linalg",
    "logutils",
    "losses",
    "plotting",
    "random",
    "stats",
    "tasks",
    "timeseries",
    "types",
    "utils",
]

__version__: str = "0.8.1"

lazy from . import (
    backend,
    config,
    datasets,
    encoders,
    linalg,
    logutils,
    losses,
    plotting,
    random,
    stats,
    tasks,
    timeseries,
    types,
    utils,
)
