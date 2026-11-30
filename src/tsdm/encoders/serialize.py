r"""Experimental JSON serialization for encoders.

`to_json` records an encoder's class name, module, and parameters in a JSON-compatible
dictionary. Parameter values can define a `to_json` method for custom serialization.

`from_json` removes those three fields from the input dictionary, imports the recorded
class, and passes the decoded parameters as keyword arguments to its `from_params`
method. Optional recipes can reconstruct objects from dictionaries in parameter values.
"""

__all__ = [
    "JSON",
    "SupportsToJSON",
    "SupportsFromJSON",
    "from_json",
    "to_json",
]

import importlib
import json
from collections.abc import Callable, Sequence
from typing import Any, Protocol, runtime_checkable

from .abstract import Encoder, SupportsFromParams

type JSON = list[JSON] | dict[str, JSON] | (None | bool | int | float | str)
r"""Type alias for JSON values with recursively nested lists and string-keyed dictionaries."""
type Recipe = Callable[[dict[str, JSON]], Any | None]
r"""Type alias for recipes that can be used to convert JSON values to Python objects."""


@runtime_checkable
class SupportsToJSON(Protocol):
    r"""Mixin class for objects that can be converted to JSON."""

    def to_json(self) -> dict[str, JSON]: ...


@runtime_checkable
class SupportsFromJSON[T](Protocol):
    r"""Mixin class for objects that can be constructed from JSON."""

    @classmethod
    def from_json(cls, arg: dict[str, JSON], /) -> T: ...


def _json_encode(arg: object, /) -> JSON:
    match arg:
        case None | bool() | int() | float() | str():
            return arg
        case list(items) | tuple(items):
            return [_json_encode(item) for item in items]
        case object(to_json=jsonify_fn):  # type: ignore
            return jsonify_fn()
        case Encoder():  # pyrefly: ignore[unreachable-match-case]
            return to_json(arg)
        case dict(mapping):  # pyrefly: ignore[unreachable-match-case]
            return {key: _json_encode(value) for key, value in mapping.items()}
        case _:
            return json.loads(json.dumps(arg))


def _json_decode(arg: JSON, /, recipes: Sequence[Recipe] = ()) -> object:
    match arg:
        case None | bool() | int() | float() | str():
            return arg
        case list(items):
            return [_json_decode(item, recipes) for item in items]
        case dict(mapping):
            for recipe in recipes:
                if (result := recipe(mapping)) is not None:
                    return result
            # fallback default recipe
            return {key: _json_decode(value, recipes) for key, value in mapping.items()}
        case _:
            raise RuntimeError  # unreachable


def to_json(e: Encoder, /) -> dict[str, JSON]:
    r"""Convert the encoder to a JSON object."""
    return {
        "__name__": type(e).__name__,
        "__module__": type(e).__module__,
        "__params__": {key: _json_encode(param) for key, param in e.params.items()},
    }


def from_json(
    arg: dict[str, JSON], /, recipes: Sequence[Recipe] = ()
) -> Encoder | None:
    r"""Convert JSON object to encoder."""
    cls_name = arg.pop("__name__", None)
    module = arg.pop("__module__", None)
    params = arg.pop("__params__", None)

    if not (
        isinstance(cls_name, str)
        and isinstance(module, str)
        and isinstance(params, dict)
    ):
        return None

    # load the class with importlib
    module = importlib.import_module(module)
    cls = getattr(module, cls_name)
    assert issubclass(cls, SupportsFromParams)

    return cls.from_params(
        {key: _json_decode(value, recipes=recipes) for key, value in params.items()}
    )
