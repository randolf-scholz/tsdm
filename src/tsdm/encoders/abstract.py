r"""Runtime-checkable protocols for encoders.

`EncoderProtocol` defines the interface for fitting, encoding, and decoding, including
the `requires_fit` property. `Encoder` also requires a `params` mapping.
Smaller protocols describe individual capabilities such as simplification and
construction from parameters.
"""

__all__ = [
    "Encoder",
    "EncoderProtocol",
    "HasParameters",
    "SupportSimplify",
    "SupportsDecode",
    "SupportsEncode",
    "SupportsFit",
    "SupportsFromParams",
]


from abc import abstractmethod
from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class SupportsEncode[X, Y](Protocol):
    r"""Protocol for objects that support encoding."""

    def encode(self, x: X, /) -> Y: ...


@runtime_checkable
class SupportsDecode[X, Y](Protocol):
    r"""Protocol for objects that support decoding."""

    def decode(self, y: Y, /) -> X: ...


@runtime_checkable
class SupportsFit[X](Protocol):
    r"""Protocol for objects that support fitting."""

    def fit(self, x: X, /) -> None: ...


@runtime_checkable
class SupportSimplify(Protocol):  # Encoder[X, Y]
    r"""Protocol for objects that support simplification."""

    def simplify(self) -> Any: ...


@runtime_checkable
class HasParameters(Protocol):
    r"""Protocol for encoders with parameters."""

    @property
    def params(self) -> Mapping[str, object]: ...


@runtime_checkable
class SupportsFromParams[T](Protocol):
    r"""Protocol for objects that support creating new instances from parameters."""

    @classmethod
    @abstractmethod
    def from_params(cls, params: Mapping[str, object], /) -> T: ...


@runtime_checkable
class EncoderProtocol[X, Y](Protocol):
    r"""Minimal Protocol for Encoders.

    This protocol should be used in applications that only use encoders, but do not need to
    worry about creating new encoders or chaining them together.
    """

    @property
    @abstractmethod
    def requires_fit(self) -> bool: ...
    @abstractmethod
    def fit(self, x: X, /) -> None: ...
    @abstractmethod
    def encode(self, x: X, /) -> Y: ...
    @abstractmethod
    def decode(self, y: Y, /) -> X: ...


@runtime_checkable
class Encoder[X, Y](Protocol):
    r"""Protocol for Encoders with algebraic mixin methods."""

    @property
    @abstractmethod
    def params(self) -> Mapping[str, Any]: ...
    @property
    @abstractmethod
    def requires_fit(self) -> bool: ...

    @abstractmethod
    def fit(self, x: X, /) -> None: ...
    @abstractmethod
    def encode(self, x: X, /) -> Y: ...
    @abstractmethod
    def decode(self, y: Y, /) -> X: ...
