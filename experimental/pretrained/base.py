r"""Base Class for pretrained models.

A Pretrained Model is a model that has been trained on a specific task.
It can be used to make predictions without having to train the model again.

Therefore, a pretrained model is a combination of a model, a task and an encoder/decoder.

We allow several ways of initializing Pretrained Models:

1. Load a pretrained model from a local directory or file
    - keep the file in its original location and load it from there
2. Load a pretrained model from a remote directory or file
    - download the file to a local directory and load it from there
3. Load a pretrained model from a remote database via a key / identifier
    - download the file to a local directory and load it from there


A model checkpoint might consist of several files, such as:

- The model weights
- The optimizer state
- The training history
- The hyperparameters

Therefore, we need to define a way of storing and loading these files.

- There should be some way to automatically determine which components are available
"""

__all__ = [
    # ABCs & Protocols
    "PreTrainedBase",
    "PreTrainedMetaClass",
    # functions
    "initialize_from_config",
    "import_module_from_path",
]

import inspect
import json
import logging
import pickle
import shutil
import subprocess
import sys
import warnings
import webbrowser
from collections.abc import Collection, Mapping
from contextlib import ContextDecorator
from functools import cached_property
from importlib.util import module_from_spec, spec_from_file_location
from io import IOBase
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, TracebackType
from typing import (
    IO,
    Any,
    ClassVar,
    Literal as L,
    Self,
    _ProtocolMeta as ProtocolMeta,
    cast,
)
from urllib.parse import urlparse
from zipfile import BadZipFile, ZipFile

import torch
import yaml
from torch import nn
from torch.nn import Module as TorchModule
from torch.optim import Optimizer as TorchOptimizer
from torch.optim.lr_scheduler import LRScheduler as TorchLRScheduler
from tqdm.asyncio import tqdm

from tsdm import config
from tsdm.encoders import Encoder
from tsdm.types import FilePath, FileStream
from tsdm.utils import LazyDict, timer
from tsdm.utils.pprint import repr_object
from tsdm.utils.remote import _DEFAULT_TIMEOUT_SECONDS, download


class PreTrainedMetaClass(ProtocolMeta):
    r"""Metaclass for PreTrained."""

    def __init__(
            cls,  # ruff: ignore[N805]
            name: str,
            bases: tuple[type, ...],
            namespace: dict[str, Any],
            /,
            **kwds: Any,
    ) -> None:
        r"""When a new class/subclass is created, this method is called."""
        super().__init__(name, bases, namespace, **kwds)

        if not hasattr(cls, "LOGGER"):
            cls.LOGGER = logging.getLogger(f"{cls.__module__}.{cls.__name__}")

        if not hasattr(cls, "RAWDATA_DIR"):
            cls.RAWDATA_DIR = config.MODEL_DIR / cls.__name__


class PreTrainedBase(metaclass=PreTrainedMetaClass):
    r"""Base class for all pretrained models.

    A pretrained model can provide multiple components:
        - the model itself
        - the encoder
        - the optimizer
        - the hyperparameters
        - the learning rate scheduler
    """

    # Class Variables
    LOGGER: ClassVar[logging.Logger]
    r"""Logger for the class."""
    CHECKPOINT_URL: ClassVar[str | None] = None
    r"""URL with overview of available model checkpoints."""
    DOWNLOAD_URL: ClassVar[str | None] = None
    r"""URL from which model checkpoints can be downloaded."""
    DOCUMENTATION_URL: ClassVar[str | None] = None
    r"""URL of online documentation for the model."""
    RAWDATA_DIR: ClassVar[Path]
    r"""Default directory where the raw data is stored."""

    # Instance Variables
    components: Mapping[str, Any]
    r"""Mapping of component names to their respective components."""

    device: str | torch.device
    r"""Device which the model components are loaded to."""
    rawdata_path: Path
    r"""Path where the raw data is stored (subpath of RAWDATA_DIR)."""
    rawdata_hash: dict[str, str] | None = None
    r"""Dictionary of hash-method:value pairs for the raw data."""
    download_url: str | None = None
    r"""URL from which the raw data can be downloaded."""

    __component_files: dict[str, FilePath]

    __component_aliases: dict[str, Collection[str]] = frozendict({
        "model": ["model", "Model", "LinODEnet"],
        "encoder": ["encoder", "Encoder"],
        "hyperparameters": ["hyperparameters", "hparams", "hyperparameter", "hparam"],
    })
    r"""Mapping of potential component aliases for the model."""

    def __init__(
            self,
            *,
            device: str | torch.device = "cpu",
            initialize: bool = True,
            reset: bool = False,
            rawdata_file: FilePath | None = None,
            rawdata_hash: dict[str, str] | None = None,
            download_url: str | None = None,
    ) -> None:
        if rawdata_file is not None:
            self.rawdata_path = Path(rawdata_file)
        if download_url is not None:
            self.download_url = download_url
        if rawdata_hash is not None:
            self.rawdata_hash = rawdata_hash

        if self.rawdata_path is NotImplemented:
            raise NotImplementedError(
                f"\n{self.__class__.__name__} does not implement a default model!"
                "\nPlease use one of the constructor methods to specify the model."
                f"\nAvailable models are listed in {self.available_checkpoints}."
            )

        if not inspect.isabstract(self):
            if reset:
                self.rawdata_path.rmdir()
            if self.rawdata_path.is_dir():
                self.rawdata_path.mkdir(parents=True, exist_ok=True)
            if initialize and self.download_url is not None:
                self.download()
                _strip_leading_dir_from_zip(self.rawdata_path)

        self.component_files = self.autodetect_component_files()
        self.components = LazyDict.from_func(self.get_component, self.component_files)
        self.device = device

    def __repr__(self) -> str:
        r"""Return a string representation of the model."""
        return repr_object(self.components, wrapped=self, identifier="model")

    @classmethod
    def available_checkpoints(cls) -> Any:
        r"""Return a dictionary of available checkpoints."""
        if cls.CHECKPOINT_URL is None:
            raise NotImplementedError(
                f"{cls.__name__} does not implement a checkpoint documentation URL!"
            )
        webbrowser.open_new_tab(cls.CHECKPOINT_URL)

    @classmethod
    def info(cls) -> None:
        r"""Open information in about the model."""
        if cls.DOCUMENTATION_URL is None:
            raise NotImplementedError(
                f"{cls.__name__} does not implement a model documentation URL!"
            )
        webbrowser.open_new_tab(cls.DOCUMENTATION_URL)

    @classmethod
    def from_path(
            cls, file_or_directory: str | Path, /, *args: Any, **kwargs: Any
    ) -> Any:
        r"""Create model from directory."""
        path = Path(file_or_directory)
        if not path.is_relative_to(Path.cwd()):
            path = Path.cwd() / path
        if not path.exists():
            raise ValueError(f"{path} does not exist!")
        return cls(*args, rawdata_file=path, **kwargs)

    @classmethod
    def from_url(cls, url: str, /, *args: Any, **kwargs: Any) -> Self:
        r"""Obtain model from arbitrary url."""
        fname = url.rsplit("/", maxsplit=1)[-1]
        path = cls.RAWDATA_DIR / fname
        return cls(*args, rawdata_file=path, download_url=url, **kwargs)

    @classmethod
    def from_remote_checkpoint(
            cls, checkpoint: str, /, *args: Any, **kwargs: Any
    ) -> Self:
        r"""Create model from local."""
        if cls.DOWNLOAD_URL is None:
            raise NotImplementedError(
                f"{cls.__name__} does not implement a checkpoint url!"
            )
        url = cls.DOWNLOAD_URL + checkpoint
        path = cls.RAWDATA_DIR / checkpoint
        return cls(*args, rawdata_file=path, download_url=url, **kwargs)

    @cached_property
    def model(self) -> torch.nn.Module:
        r"""Model."""
        return self.components["model"]

    @cached_property
    def optimizer(self) -> torch.optim.Optimizer | None:
        r"""Optimizer."""
        return self.components.get("optimizer")

    @cached_property
    def hyperparameters(self) -> dict[str, Any] | None:
        r"""Hyperparameters."""
        return self.components.get("hyperparameters")

    @cached_property
    def encoder(self, /) -> Encoder | None:
        r"""Encoder."""
        return self.components.get("encoder")

    @cached_property
    def lr_scheduler(self) -> TorchLRScheduler | None:
        r"""Learning rate scheduler."""
        return self.components.get("lr_scheduler")

    def autodetect_component_files(self) -> dict[str, str]:
        r"""Detect which components are available."""
        if not self.rawdata_path.exists():
            raise FileNotFoundError("Path does not exist!")

        if is_zipfile(self.rawdata_path):
            with ZipFile(self.rawdata_path, "r") as zf:
                return {Path(f).stem: f for f in zf.namelist()}
        if self.rawdata_path.is_dir():
            return {f.stem: f.name for f in self.rawdata_path.iterdir()}
        if self.rawdata_path.is_file():
            raise ValueError(f"{self.rawdata_path!r} is of unknown file type!")
        raise TypeError(f"Unsupported type {self.rawdata_path!r}.")

    def detect_components(self) -> list[str]:
        r"""Detect which components are available."""
        if is_zipfile(self.rawdata_path):
            with ZipFile(self.rawdata_path, "r") as zf:
                return [Path(f).stem for f in zf.namelist()]
        if self.rawdata_path.is_dir():
            return [f.stem for f in self.rawdata_path.iterdir()]
        raise ValueError(f"{self.rawdata_path} unsupported filetype!")

    def download(self, *, force: bool = False) -> None:
        r"""Download model from url."""
        if self.rawdata_path_exists() and not force:
            self.LOGGER.info("Dataset already exists. Skipping download.")
            return

        if self.download_url is None:
            raise NotImplementedError(f"{self} has no url")
        self.LOGGER.debug("Starting to download dataset from %s.", self.download_url)
        import_from_url(self.download_url, self.rawdata_path)
        self.LOGGER.debug("Finished downloading dataset from %s.", self.download_url)

    def rawdata_path_exists(self) -> bool:
        r"""Check if raw data files exist."""
        return self.rawdata_path.exists()

    def get_component(self, component: str, /) -> Any:
        r"""Extract a model component."""
        if not self.rawdata_path_exists():
            self.LOGGER.debug("Obtaining rawdata file!")
            self.download()
        if component not in self.components:
            raise ValueError(f"{component=} is not a valid component!")

        file = self.component_files[component]
        extension = Path(file).suffix

        # if directory
        if self.rawdata_path.is_dir():
            file_path = self.rawdata_path / file
            if extension in {".yaml", ".json"}:
                with file_path.open("r", encoding="utf8") as f:
                    return self.__load_component(f, component, extension)
            else:
                with file_path.open("rb") as f:
                    return self.__load_component(f, component, extension)

        # if zipfile
        if is_zipfile(self.rawdata_path):
            with (
                ZipFile(self.rawdata_path) as zf,
                zf.open(file) as f,
            ):
                return self.__load_component(f, component, extension)

        raise ValueError(f"{self.rawdata_path=} is not a zipfile or directory!")

    def __load_component(self, file: IO, component: str, extension: str, /) -> Any:
        match component, extension:
            case "model", _:
                return self.__load_torch_model(file)
            case "optimizer", _:
                return self.__load_torch_optimizer(file)
            case "lr_scheduler", _:
                return self.__load_torch_lr_scheduler(file)
            case _, ".json":
                return json.load(file)
            case _, (".yaml" | ".yml"):
                return yaml.safe_load(file)
            case _, ".pickle":
                return pickle.load(file)
            case _, _:
                return self.__load_torch_component(file, component=component)
        raise ValueError(f"{component=} is not supported!")

    def __load_torch_component(
            self, file: FilePath | FileStream, /, *, component: str, **kwargs: Any
    ) -> TorchModule:
        r"""Load a torch component."""
        logger = self.LOGGER.getChild(component)

        try:  # attempt loading via torch.jit.load
            logger.info("Trying to load as TorchScript.")
            if isinstance(file, IOBase):
                file.seek(0, 0)
            return self.__load_torch_jit_model(file)
        except RuntimeError:
            logger.info("Could not load as TorchScript.")

        try:  # attempt loading via torch.load
            logger.info("Loading as regular torch component.")
            if isinstance(file, IOBase):
                file.seek(0, 0)
            loaded_object = torch.load(file, map_location=self.device)
        except RuntimeError:
            if isinstance(file, IOBase):
                file.seek(0, 0)
            loaded_object = torch.load(file, map_location=torch.device("cpu"))
            warnings.warn(
                "Could not load to default device. Loaded to CPU.", stacklevel=3
            )

        if not isinstance(loaded_object, dict):
            return loaded_object
        logger.info("Found state_dict.")
        state_dict = loaded_object

        logger.info("Trying to obtain module config from hyperparameters.")
        try:
            module_config = self.hyperparameters[component]  # type: ignore
        except KeyError as exc:
            raise ValueError(
                f"No {component!r} configuration in {self.hyperparameters}."
            ) from exc

        module = initialize_from_config(module_config | kwargs)
        module.load_state_dict(state_dict)
        return module

    def __load_torch_jit_model(self, file: FilePath | FileStream, /) -> TorchModule:
        r"""Load a TorchScript model."""
        try:
            # load on CPU
            if isinstance(file, IOBase):
                file.seek(0, 0)
            model = torch.jit.load(file, map_location=self.device)
        except RuntimeError:
            if isinstance(file, IOBase):
                file.seek(0, 0)
            model = torch.jit.load(file, map_location=torch.device("cpu"))
            warnings.warn(
                "Could not load model to default device. Loaded to CPU.", stacklevel=3
            )
        return model

    def __load_torch_model(self, file: FilePath | FileStream, /) -> TorchModule:
        r"""Load a torch model."""
        return self.__load_torch_component(file, component="model")

    def __load_torch_optimizer(self, file: FilePath | FileStream, /) -> TorchOptimizer:
        r"""Load a torch optimizer."""
        return cast(
            "TorchOptimizer",
            self.__load_torch_component(
                file,
                component="optimizer",
                params=self.model.parameters(),
            ),
        )

    def __load_torch_lr_scheduler(
            self, file: FilePath | FileStream, /
    ) -> TorchLRScheduler:
        r"""Load a torch learning rate scheduler."""
        return cast(
            "TorchLRScheduler",
            self.__load_torch_component(file, component="lr_scheduler"),
        )


def initialize_from_config(config: dict[str, Any], /) -> nn.Module:
    r"""Initialize `nn.Module` from a config object."""
    conf = config.copy()
    cls_name: str = conf.pop("__name__")
    module_name: str = conf.pop("__module__")

    # drop other dunder keys
    opts = {k: v for k, v in conf.items() if not k.startswith("__")}

    # import module and class
    module = import_module_from_path(module_name)
    cls = getattr(module, cls_name)

    # initialize class with options
    try:
        obj = cls(**opts)
    except Exception as exc:
        exc.add_note(f"Failed to initialize {cls_name} with {opts}.")
        raise

    return obj


def import_module_from_path(
        module_dir: FilePath, /, *, module_name: str | None = None
) -> ModuleType:
    r"""Return python module imported from the path.

    References:
        - https://docs.python.org/3/library/importlib.html#importing-a-source-file-directly
        - https://stackoverflow.com/a/41904558
    """
    module_path = Path(module_dir)
    module_init = module_path / "__init__.py"
    module_name = module_name or module_path.parts[-1]

    # validate that the module has an __init__ file.
    if not module_init.exists():
        raise FileNotFoundError(f"Module {module_path} has no __init__ file !")

    with _insert_system_path(module_path):
        spec = spec_from_file_location(module_name, str(module_init))
        assert spec is not None
        assert spec.loader is not None
        the_module = module_from_spec(spec)
        spec.loader.exec_module(the_module)
        return the_module


class _insert_system_path(ContextDecorator):
    r"""Prepends a path to environment variable ``$PATH``.

    References:
        - https://stackoverflow.com/a/41904558
    """

    path: Path
    previous_path: list[str]

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Path {self.path} does not exist.")

    def __enter__(self) -> Self:
        self.previous_path = sys.path.copy()
        sys.path.insert(0, str(self.path))
        return self

    def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc_val: BaseException | None,
            exc_tb: TracebackType | None,
            /,
    ) -> L[False]:
        sys.path = self.previous_path
        return False


def _strip_leading_dir_from_zip(filepath: FilePath, /) -> None:
    r"""Remove the leading directory from a zip file."""
    original_path = Path(filepath)

    if not is_zipfile(original_path):
        warnings.warn(f"{original_path} is not a zip file.", stacklevel=2)
        return

    # guard clause: check if requirements are met
    with ZipFile(original_path, "r") as original_archive:
        contents = original_archive.namelist()
        top = contents[0]

        requirements = (
                top.endswith("/")
                # zip file name must match top directory name
                and original_path.stem == top[:-1]
                # all items must start with top directory name
                and all(item.startswith(top) for item in contents)
        )

        if not requirements:
            logger = logging.getLogger(
                f"{__name__}/{_strip_leading_dir_from_zip.__name__}"
            )
            logger.info("Skipping repackage_zip for %s", original_path)
            return

    # create a temporary directory
    with TemporaryDirectory() as temp_dir:
        # move the zip file to the temporary directory
        temp_path = Path(temp_dir) / original_path.name
        shutil.move(original_path, temp_path)
        # create a new zipfile with the modified contents:
        with ZipFile(temp_path) as old_archive, ZipFile(filepath, "w") as new_archive:
            contents = old_archive.namelist()
            top = contents[0]
            for item in tqdm(contents[1:], desc="Repackaging zip file"):
                _, new_name = item.split(top, 1)
                new_archive.writestr(new_name, old_archive.read(item))


def is_zipfile(path: FilePath, /) -> bool:
    r"""Return `True` if the file is a zipfile."""
    try:
        with ZipFile(path):
            return True
    except BadZipFile, IsADirectoryError:
        return False


def download_from_kaggle(
        url: str,
        fname: FilePath,
        /,
        timeout: float | None = _DEFAULT_TIMEOUT_SECONDS,
        **kaggle_options: Any,
) -> None:
    r"""Import a dataset from Kaggle.

    Raises:
        TimeoutError: If the download exceeds `timeout` seconds.
    """
    # check that kaggle is installed
    if not shutil.which("kaggle"):
        raise RuntimeError("Kaggle CLI is not installed!")

    # check that the URL is a Kaggle URL
    parsed_url = urlparse(url)
    if not parsed_url.netloc == "www.kaggle.com":
        raise ValueError(f"{url=} is not a Kaggle URL!")

    # construct the path
    path = Path(fname)
    target_directory = path.parent
    if not target_directory.exists():
        target_directory.mkdir(parents=True, exist_ok=True)

    # download the dataset
    kaggle_name = Path(urlparse(url).path).name
    kaggle_opts = [
        item for k, v in kaggle_options.items() for item in (f"--{k}", str(v))
    ]
    with timer(timeout=timeout):
        subprocess.run(
            [  # ruff: ignore[S607]
                "kaggle",
                "competitions",
                "download",
                "-p",
                str(target_directory),
                "-c",
                kaggle_name,
                *kaggle_opts,
            ],
            check=True,
        )


def download_from_github(url: str, fname: FilePath, /, **svn_options: Any) -> None:
    r"""Import a file from GitHub."""
    # check that svn is installed
    if not shutil.which("svn"):
        raise RuntimeError("Subversion (svn) is not installed!")

    # check that the URL is a GitHub URL
    parsed_url = urlparse(url)
    if not parsed_url.netloc == "github.com":
        raise ValueError(f"{url=} is not a GitHub URL!")

    # construct the path
    path = Path(fname)
    target_directory = path.parent
    if not target_directory.exists():
        target_directory.mkdir(parents=True, exist_ok=True)

    # download the file
    svn_url = url.replace("tree/main", "trunk")
    svn_opts = [item for k, v in svn_options.items() for item in (f"--{k}", str(v))]
    subprocess.run(
        [
            "/usr/bin/svn",
            "export",
            "--force",
            svn_url,
            str(target_directory),
            *svn_opts,
        ],
        check=True,
    )


def import_from_url(
        url: str, fname: FilePath | None = None, /, *args: Any, **kwargs: Any
) -> None:
    r"""Wrap download so that it works with Kaggle and GitHub."""
    parsed_url = urlparse(url)
    path = Path(url.rsplit("/", maxsplit=1)[-1] if fname is None else fname)
    logger = logging.getLogger(__name__)
    logger.info("Downloading %s to %s", url, path)

    match parsed_url.netloc:
        case "www.kaggle.com":
            download_from_kaggle(url, path, **kwargs)
        case "github.com":
            download_from_github(url, path, **kwargs)
        case _:  # default parsing, including for UCI dataset
            download(url, path, *args, **kwargs)
