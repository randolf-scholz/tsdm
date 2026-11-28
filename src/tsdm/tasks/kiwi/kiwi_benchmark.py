r"""Implementation of the kiwi task."""

__all__ = [
    # Classes
    "Batch",
    "KiwiBenchmark",
]


from collections.abc import Callable, Mapping
from functools import cached_property
from random import Random
from typing import Any, Literal, NamedTuple

import numpy as np
import torch
from pandas import DataFrame, MultiIndex
from torch import Tensor, nan as NAN
from torch.nn.utils.rnn import pad_sequence

from tsdm.constants import EMPTY_MAP
from tsdm.encoders import (
    BoundaryEncoder,
    BoxCoxEncoder,
    DateTimeEncoder,
    Encoder,
    LogitBoxCoxEncoder,
    MinMaxScaler,
    StandardScaler,
)
from tsdm.encoders.pandas import FrameAsTensorDict, FrameEncoder
from tsdm.losses.sequence import mse_loss
from tsdm.random.samplers import HierarchicalSampler, Sampler, SlidingWindowSampler
from tsdm.tasks.base import TimeSeriesTask
from tsdm.tasks.partitions import rotating_partitions
from tsdm.timeseries.pandas import (
    SplitTimeData,
    TimeSeriesCollection,
    kiwi_benchmark,
    make_sample_factory,
)
from tsdm.types import CallableDataset
from tsdm.utils import LazyDict, pretty_repr


@pretty_repr
class Batch(NamedTuple):
    r"""A batch of input and target tensors with timestamps and masks."""

    x_time: Tensor  # B×N:   the input timestamps.
    x_vals: Tensor  # B×N×D: the input values.
    x_mask: Tensor  # B×N×D: the input mask.

    y_time: Tensor  # B×K:   the target timestamps.
    y_vals: Tensor  # B×K×D: the target values.
    y_mask: Tensor  # B×K×D: teh target mask.


type SplitID = tuple[int, Literal["train", "test", "valid"]]


class KiwiBenchmark(
    TimeSeriesTask[
        SplitID, TimeSeriesCollection[tuple[int, int]], Any, SplitTimeData, Batch
    ]
):
    r"""Task for the KIWI dataset.

    Forecast the configured target channels over the forecasting horizon using
    observed channels and covariates known in advance.
    """

    dataset: TimeSeriesCollection[tuple[int, int]]

    # sampler kwargs
    observation_horizon: str = "2h"
    r"""The interval of observational data."""
    forecasting_horizon: str = "1h"
    r"""The interval for which the model should forecast."""
    stride: str = "15min"
    r"""The stride of the sliding window sampler."""

    observables: list[str] = [
        "Base",
        "DOT",
        "Glucose",
        "OD600",
        "Acetate",
        "Fluo_GFP",
        "pH",
        "Temperature",
    ]
    r"""The channels to observe."""
    targets: list[str] = [
        "Base",
        "DOT",
        "Glucose",
        "OD600",
        "Acetate",
        "Fluo_GFP",
        "pH",
        "Temperature",
    ]
    r"""The channels to forecast."""
    covariates: list[str] = [
        "Cumulated_feed_volume_glucose",
        "Cumulated_feed_volume_medium",
        "InducerConcentration",
        "StirringSpeed",
        "Flow_Air",
        "Probe_Volume",
    ]
    r"""The covariates, which are known in advance."""
    fold_kwargs: dict[str, Any] = {
        "seed": 2022,
        "num_folds": 5,
        "train": 7,
        "valid": 1,
        "test": 2,
    }
    r"""The configuration of the fold generator."""
    generator_kwargs: dict[str, Any] = {
        "observables": observables,
        "covariates": covariates,
        "targets": targets,
    }
    r"""The configuration of the sample generator."""
    sampler_kwargs: dict[str, Any] = {
        "observation_horizon": observation_horizon,
        "forecasting_horizon": forecasting_horizon,
        "stride": stride,
        "early_stop": False,
        "shuffle": False,
    }
    r"""The configuration of the sampler."""
    dataloader_kwargs: dict[str, Any] = {
        "num_workers": 0,
        "pin_memory": True,
    }
    r"""The configuration of the dataloader."""

    def __init__(
        self,
        *,
        # observation_horizon: str = "2h",
        # forecasting_horizon: str = "1h",
        fold_kwargs: Mapping[str, Any] = EMPTY_MAP,
        sampler_kwargs: Mapping[str, Any] = EMPTY_MAP,
        generator_kwargs: Mapping[str, Any] = EMPTY_MAP,
        dataloader_kwargs: Mapping[str, Any] = EMPTY_MAP,
        train_batch_size: int = 32,
        eval_batch_size: int = 128,
    ) -> None:
        r"""Initialize the KIWI task."""
        self.generator_kwargs = self.generator_kwargs | dict(generator_kwargs)
        self.sampler_kwargs = self.sampler_kwargs | dict(sampler_kwargs)
        self.fold_kwargs = self.fold_kwargs | dict(fold_kwargs)
        self.dataloader_kwargs = self.dataloader_kwargs | dict(dataloader_kwargs)
        self.train_batch_size = train_batch_size
        self.eval_batch_size = eval_batch_size

        self.observables = self.generator_kwargs["observables"]
        self.covariates = self.generator_kwargs["covariates"]
        self.targets = self.generator_kwargs["targets"]
        self.stride = self.sampler_kwargs["stride"]
        self.observation_horizon = self.sampler_kwargs["observation_horizon"]
        self.forecasting_horizon = self.sampler_kwargs["forecasting_horizon"]

        super().__init__(
            dataset=kiwi_benchmark(),
            error_fn=lambda predictions, targets: mse_loss(
                predictions=predictions, targets=targets, time_dim=-2, channel_dim=-1
            ),
        )
        self.encoders = LazyDict.from_func(self.make_encoder, self.split_keys)

    @property
    def split_keys(self) -> tuple[SplitID, ...]:
        return tuple(self.split_masks.columns)

    def is_train_split(self, key: SplitID) -> bool:
        return key[-1] == "train"

    def make_partition(self, key: SplitID, /) -> TimeSeriesCollection[tuple[int, int]]:
        r"""Select complete trajectories using both components of their identifiers."""
        keys = self.split_masks.index[self.split_masks[key].to_numpy(dtype=bool)]
        metadata = self.dataset.static_covariates
        return TimeSeriesCollection(
            self.dataset.name,
            timeseries=self.dataset.timeseries.loc[
                self.dataset.timeindex.index.isin(keys)
            ],
            timeseries_metadata=self.dataset.timeseries_metadata,
            static_covariates=None if metadata is None else metadata.loc[keys],
            static_covariates_metadata=self.dataset.static_covariates_metadata,
            constants=self.dataset.constants,
            constants_metadata=self.dataset.constants_metadata,
        )

    @cached_property
    def split_masks(self) -> DataFrame:
        r"""Create split masks that keep replicate experiments together.

        A trajectory is identified by `(run_id, experiment_id)`. Biologists run
        multiple experiments with the same setup simultaneously, marking these
        replicates with the same `color` within a run. Their group identity is
        therefore `(run_id, color)`, even when their experiment identifiers differ.
        Colors reused in different runs describe separate groups.

        For example, two red experiments in run 1 must share a split; a red
        experiment in run 2 belongs to a separate group. Splitting replicates
        between training and evaluation would leak information about the shared
        experimental setup. Complete trajectories are assigned before sampling
        windows, so all windows from a trajectory inherit its split.

        Split weights apply to replicate groups, not trajectory counts or numbers
        of timestamps. Groups remain intact even when their sizes differ.
        """
        md = self.dataset.static_covariates
        if md is None:
            raise ValueError("KIWI fold generation requires static covariates.")
        index = md.index
        groups = md.groupby(["run_id", "color"], sort=False, dropna=False).ngroup()
        chunks = self.fold_kwargs.copy()
        seed = chunks.pop("seed", None)
        num_folds = chunks.pop("num_folds", 5)
        folds = rotating_partitions(
            index,
            num=num_folds,
            chunks=chunks,
            rng=Random() if seed is None else seed,
            group_labels=groups,
        )
        masks = {
            (fold_id, split): index.isin(members)
            for fold_id, fold in enumerate(folds)
            for split, members in sorted(fold.items())
            if members
        }
        columns = MultiIndex.from_tuples(list(masks), names=["fold", "partition"])
        return DataFrame(masks, index=index, columns=columns)

    def make_collate_fn(
        self, key: SplitID, /
    ) -> Callable[[list[SplitTimeData]], Batch]:
        r"""Create the collate function for the given split."""
        encoder = self.encoders[key]

        def collate_fn(samples: list[SplitTimeData], /) -> Batch:
            x_vals: list[Tensor] = []
            y_vals: list[Tensor] = []
            x_time: list[Tensor] = []
            y_time: list[Tensor] = []
            x_mask: list[Tensor] = []
            y_mask: list[Tensor] = []

            for sample in samples:
                if sample.target_values is None:
                    raise ValueError(
                        "Cannot collate a forecasting sample without targets."
                    )
                tx, x = encoder.encode(sample.context_values).values()
                ty, y = encoder.encode(sample.target_values).values()
                # Restore singleton axes removed by the tensor encoder before padding.
                x = x.reshape(sample.context_values.shape)
                y = y.reshape(sample.target_values.shape)
                # create a mask for looking up the target values
                x_time.append(tx.reshape(-1))
                x_vals.append(x)
                x_mask.append(x.isfinite())

                y_time.append(ty.reshape(-1))
                y_vals.append(y)
                y_mask.append(y.isfinite())

            return Batch(
                x_time=pad_sequence(x_time, batch_first=True).squeeze(),
                x_vals=pad_sequence(
                    x_vals, batch_first=True, padding_value=NAN
                ).squeeze(),
                x_mask=pad_sequence(x_mask, batch_first=True).squeeze(),
                y_time=pad_sequence(y_time, batch_first=True).squeeze(),
                y_vals=pad_sequence(
                    y_vals, batch_first=True, padding_value=NAN
                ).squeeze(),
                y_mask=pad_sequence(y_mask, batch_first=True).squeeze(),
            )

        return collate_fn

    def get_columns_encoder(self, variable: str, /) -> Encoder:
        descr = self.dataset.timeseries_metadata
        if descr is None:
            raise ValueError("KIWI encoders require timeseries metadata.")
        kind, lower, upper = descr.loc[variable, ["kind", "lower_bound", "upper_bound"]]

        match kind:
            case "percent" | "fraction":
                return (
                    StandardScaler()
                    @ LogitBoxCoxEncoder()
                    @ MinMaxScaler(xmin=lower, xmax=upper)
                    @ BoundaryEncoder(lower, upper, mode="clip")
                )
            case "absolute":
                return (
                    StandardScaler()
                    @ BoxCoxEncoder()
                    @ BoundaryEncoder(lower, upper, mode="clip")
                )
            case "linear":
                return StandardScaler()
            case _:
                raise ValueError(f"{kind=} unknown")

    def make_encoder(self, key: SplitID, /) -> Encoder:
        encoder = FrameEncoder(
            {
                col: self.get_columns_encoder(col)
                for col in self.dataset.timeseries.columns
            },
            elapsed_time=DateTimeEncoder() >> MinMaxScaler(),
        ) >> FrameAsTensorDict(
            schema={
                "T": ["elapsed_time"],
                "X": ...,
            },
            dtypes={"T": torch.float32, "X": torch.float32},
        )

        self.LOGGER.info("Initializing Encoder for key='%s'", key)
        train_key: SplitID = (key[0], "train")
        associated_train_split = self.partitions[train_key]
        self.LOGGER.info("Fitting encoder to associated train split '%s'", train_key)
        encoder.fit(
            associated_train_split.timeseries.droplevel(["run_id", "experiment_id"])
        )

        return encoder

    def make_sampler(self, key: SplitID, /, **kwds: Any) -> Sampler:
        split = self.partitions[key]

        # get configuration
        sampler_kwargs: dict[str, Any] = (
            self.sampler_kwargs | {"shuffle": self.is_train_split(key)} | kwds
        )
        observation_horizon = sampler_kwargs.pop("observation_horizon")
        forecasting_horizon = sampler_kwargs.pop("forecasting_horizon")
        stride = sampler_kwargs.pop("stride")
        early_stop = sampler_kwargs.pop("early_stop")
        shuffle = sampler_kwargs.pop("shuffle")
        rng = sampler_kwargs.pop("rng", np.random.default_rng())

        if sampler_kwargs:
            raise ValueError(f"Unknown sampler_kwargs: {sampler_kwargs}")

        subsamplers = {
            key: SlidingWindowSampler(
                tsd.timeindex,
                horizons=[observation_horizon, forecasting_horizon],
                stride=stride,
                shuffle=shuffle,
                mode="mask",
                rng=rng,
            )
            for key, tsd in split.items()
        }

        sampler = HierarchicalSampler[tuple[int, int], Any](
            split,
            subsamplers,
            early_stop=early_stop,
            shuffle=shuffle,
            rng=rng,
        )

        return sampler

    def make_generator(
        self, key: SplitID, /, **kwds: Any
    ) -> CallableDataset[Any, SplitTimeData]:
        r"""Sample generator for the KIWI dataset."""
        # get configuration
        generator_kwargs = self.generator_kwargs | kwds
        observables = generator_kwargs.pop("observables")
        targets = generator_kwargs.pop("targets")
        covariates = generator_kwargs.pop("covariates")

        if generator_kwargs:
            raise ValueError(f"Unknown generator_kwargs: {generator_kwargs}")

        return make_sample_factory(
            self.partitions[key],
            observables=observables,
            targets=targets,
            covariates=covariates,
        )
