r"""Organize logging callbacks by training event.

`BaseLogger` groups callbacks under string keys. Its `log_batch_end`,
`log_epoch_end`, and `log_results` methods dispatch the `batch`, `epoch`, and
`result` groups, respectively. Each callback receives the current `step` and
keyword arguments from the supplied state, and applies its own frequency check.

Callbacks can hold mutable objects such as models and optimizers. Pass existing
losses, predictions, targets, or other computed results as keyword arguments to
reuse them during logging. `WrapCallback` adapts a callable to this interface.

Example:
    ```python
    from tsdm.logutils import BaseLogger, WrapCallback


    def log_loss(step: int, /, *, loss: float) -> None:
        print(f"Step {step}: loss={loss}")


    logger = BaseLogger()
    logger.add_callbacks("batch", [WrapCallback(log_loss)])
    logger.log_batch_end(1, loss=0.5)
    ```
"""

__all__ = [
    # ABCs & Protocols
    "Logger",
    "BaseLogger",
    #  Classes
    "DefaultLogger",
]

import logging
import os
from abc import abstractmethod
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import KW_ONLY, InitVar, dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Protocol

import polars as pl
from torch import Tensor
from torch.nn import Module as TorchModule
from torch.optim import Optimizer as TorchOptimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
from torch.utils.tensorboard.writer import SummaryWriter

from tsdm.types import JSON, FilePath
from tsdm.utils.pprint import Identifier, pretty_repr, repr_object

from .callbacks import (
    BestEpochTracker,
    Callback,
    CallbackList,
    CallbackSequence,
    CheckpointCallback,
    EvaluationCallback,
    HParamCallback,
    KernelCallback,
    LRSchedulerCallback,
    MetricsCallback,
    ModelCallback,
    OptimizerCallback,
)

type Loss = Callable[..., Tensor]


class Logger[CallbackT: CallbackSequence](Protocol):  # +CallbackT
    r"""Protocol for loggers that expose callback sequences by event key."""

    @property
    @abstractmethod
    def callbacks(self) -> Mapping[str, CallbackT]:
        r"""Callback sequences indexed by event key."""
        ...


class BaseLogger(Mapping[str, CallbackList]):
    r"""Base class for loggers."""

    __slots__ = ("callbacks",)

    LOGGER: ClassVar[logging.Logger] = logging.getLogger(f"{__name__}.{__qualname__}")
    r"""Diagnostic logger for this class."""

    callbacks: dict[str, CallbackList]
    r"""Callback lists indexed by event key."""

    def __init__(
        self,
        callbacks: Mapping[str, Sequence[Callback]]
        | Iterable[tuple[str, Sequence[Callback]]] = (),
        /,
        **kwargs: Sequence[Callback],
    ) -> None:
        self.callbacks = {}
        for k, v in dict(callbacks).items():
            self.callbacks.setdefault(k, CallbackList()).extend(v)
        for k, v in kwargs.items():
            self.callbacks.setdefault(k, CallbackList()).extend(v)

    def __repr__(self) -> str:
        r"""Display the callback groups as a mapping."""
        return repr_object(self.callbacks, wrapped=self, identifier=Identifier.MAPPING)

    def __len__(self) -> int:
        return len(self.callbacks)

    def __iter__(self) -> Iterator[str]:
        return iter(self.callbacks)

    def __getitem__(self, key: str, /) -> CallbackList:
        return self.callbacks[key]

    def add_callbacks(self, key: str, callbacks: Iterable[Callback]) -> None:
        r"""Extend the group identified by `key`, creating it if absent."""
        self.callbacks.setdefault(key, CallbackList()).extend(callbacks)

    def log_batch_end(self, step: int, /, **state_dict: Any) -> None:
        r"""Log the end of a batch.

        Raises:
            KeyError: If the `batch` group is absent.
        """
        self["batch"].callback(step, **state_dict)

    def log_epoch_end(self, step: int, /, **state_dict: Any) -> None:
        r"""Log the end of an epoch.

        Raises:
            KeyError: If the `epoch` group is absent.
        """
        self["epoch"].callback(step, **state_dict)

    def log_results(self, step: int, /, **state_dict: Any) -> None:
        r"""Log the results of the experiment.

        Raises:
            KeyError: If the `result` group is absent.
        """
        self["result"].callback(step, **state_dict)


@pretty_repr
@dataclass(slots=True)
class DefaultLogger(BaseLogger):
    r"""Register batch, epoch, and result callbacks for the supplied objects.

    The default callbacks write TensorBoard events, history CSVs, and YAML
    result reports to the writer's directory. Checkpoints go in `checkpoint_dir`.
    The `log_dir` and `results_dir` attributes are available for caller-managed
    output. Relative `logs`, `results`, and `checkpoints` paths are interpreted
    under `run_dir`. Absolute paths are used as supplied.
    """

    callbacks: dict[str, CallbackList] = field(init=False, default_factory=dict)
    r"""Callback groups registered during setup or added through `add_callbacks`."""

    writer_or_path: InitVar[SummaryWriter | FilePath]
    r"""Existing TensorBoard writer or directory in which to create one."""

    _: KW_ONLY

    logs: InitVar[FilePath] = "logs"
    r"""Path used to derive `log_dir` for caller-managed logs."""
    results: InitVar[FilePath] = "results"
    r"""Path used to derive `results_dir` for caller-managed results."""
    checkpoints: InitVar[FilePath] = "checkpoints"
    r"""Path to the checkpoint directory."""

    # Optional Arguments
    checkpoint_frequency: int = 1
    r"""Positive number of epoch steps between checkpoints."""
    config: JSON | None = None
    r"""Configuration of the experiment."""
    dataloaders: dict[str, DataLoader] | None = None
    r"""Dataloaders used for evaluation."""
    kernel: Tensor | None = None
    r"""Kernel used for the model."""
    selection_column: str | None = None
    r"""Enable best-epoch tracking for this score column when supplied."""
    selection_window: int = 1
    r"""Number of evaluations used to smooth the selection column."""
    hparam_dict: dict[str, Any] | None = None
    r"""Hyperparameters used for the experiment."""
    lr_scheduler: LRScheduler | None = None
    r"""Learning rate scheduler."""
    metrics: dict[str, Loss] | None = None
    r"""Metrics used for evaluation."""
    model: TorchModule | None = None
    r"""Model used for training."""
    optimizer: TorchOptimizer | None = None
    r"""Optimizer used for training."""
    predict_fn: Callable[..., tuple[Tensor, Tensor]] | None = None
    r"""Function called as `predict_fn(model, batch)` to return targets and predictions."""
    checkpointable_objects: dict[str, Any] | None = None
    r"""Objects to be checkpointed."""

    # derived from other arguments
    writer: SummaryWriter = field(init=False)
    r"""Supplied TensorBoard writer or a new writer created from `writer_or_path`."""
    run_dir: Path = field(init=False)
    r"""Absolute path to the TensorBoard writer's directory."""
    log_dir: Path = field(init=False)
    r"""Absolute path for caller-managed logs."""
    checkpoint_dir: Path = field(init=False)
    r"""Path to the checkpoint directory."""
    results_dir: Path = field(init=False)
    r"""Absolute path for caller-managed results."""

    history: pl.DataFrame | None = field(init=False, default=None)
    r"""Raw history owned and constructed by the evaluation callback, when present."""
    best_history: pl.DataFrame | None = field(init=False, default=None)
    r"""Winning-row history owned by the optional best-epoch callback."""
    best_epoch: BestEpochTracker | None = field(init=False, default=None)
    r"""Optional best-epoch callback, constructed after the evaluation callback."""

    def __post_init__(
        self,
        writer_or_path: SummaryWriter | FilePath,
        logs: FilePath,
        results: FilePath,
        checkpoints: FilePath,
    ) -> None:
        r"""Initialize the writer, evaluation history, and default callback groups."""
        self.writer = (
            writer_or_path
            if isinstance(writer_or_path, SummaryWriter)
            else SummaryWriter(log_dir=os.fspath(writer_or_path))
        )
        self.run_dir = Path(self.writer.log_dir).absolute()
        self.log_dir = self.run_dir / logs
        self.checkpoint_dir = self.run_dir / checkpoints
        self.results_dir = self.run_dir / results

        # add default objects to checkpointable objects
        objects: dict[str, Any] = {
            key: val
            for key in ("config", "model", "optimizer", "lr_scheduler")
            if (val := getattr(self, key)) is not None
        }

        if self.checkpointable_objects is not None and objects:
            self.checkpointable_objects = objects | dict(self.checkpointable_objects)

        # set default callbacks
        self.add_callbacks("batch", self.make_default_batch_callbacks())
        self.add_callbacks("epoch", self.make_default_epoch_callbacks())
        self.add_callbacks("result", self.make_default_result_callbacks())

    def log_results(self, step: int, /, **state_dict: Any) -> None:
        r"""Process pending evaluations before logging the experiment's results.

        Final selection includes every available evaluation, regardless of the
        best-epoch callback's execution frequency.
        """
        if self.best_epoch is not None and not self.best_epoch.history.is_empty():
            self.best_epoch(self.best_epoch.history["step"][-1])
        super().log_results(step, **state_dict)

    def make_default_batch_callbacks(self) -> Iterator[Callback]:
        r"""Yield the default batch callbacks."""
        if self.metrics is not None:
            yield MetricsCallback(self.metrics, writer=self.writer, key="batch")
        if self.optimizer is not None:
            yield OptimizerCallback(
                self.optimizer, writer=self.writer, log_histograms=False
            )

    def make_default_result_callbacks(self) -> Iterator[Callback]:
        r"""Yield the default result callbacks."""
        if self.best_history is not None and self.hparam_dict is not None:
            yield HParamCallback(
                self.hparam_dict,
                history=self.best_history,
                writer=self.writer,
            )

    def make_default_epoch_callbacks(self) -> Iterator[Callback]:
        r"""Yield the default epoch callbacks."""
        if (
            self.metrics is not None
            and self.model is not None
            and self.dataloaders is not None
            and self.predict_fn is not None
        ):
            callback = EvaluationCallback(
                model=self.model,
                writer=self.writer,
                metrics=self.metrics,
                dataloaders=self.dataloaders,
                predict_fn=self.predict_fn,
            )
            self.history = callback.history
            yield callback
            if self.selection_column is not None:
                self.best_epoch = BestEpochTracker(
                    callback.history,
                    selection_column=self.selection_column,
                    window=self.selection_window,
                    writer=self.writer,
                )
                self.best_history = self.best_epoch.best_history
                yield self.best_epoch

        if self.lr_scheduler is not None:
            yield LRSchedulerCallback(self.lr_scheduler, writer=self.writer)
        if self.kernel is not None:
            yield KernelCallback(self.kernel, writer=self.writer)
        if self.checkpointable_objects is not None:
            yield CheckpointCallback(
                self.checkpointable_objects,
                path=self.checkpoint_dir,
                frequency=self.checkpoint_frequency,
            )
        if self.model is not None:
            yield ModelCallback(
                self.model,
                writer=self.writer,
                log_norms=True,
                log_histograms=True,
            )
