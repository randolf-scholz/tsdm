r"""A Lazy Dictionary implementation.

The LazyDict is a dictionary initialized with functions as the values.
Once the value is accessed, the function is called and the result is stored.
"""

__all__ = [
    # Type Alias
    "Lazy",
    # Classes
    "LazyDict",
    "LazyValue",
    # Functions
    "lazy_dict",
]

from collections.abc import Callable, ItemsView, Iterable, Mapping, ValuesView
from dataclasses import KW_ONLY, dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Concatenate,
    Final,
    Never,
    Self,
    overload,
)

from .helpers import get_return_typehint
from .pprint import pretty_repr

type Lazy[V] = Callable[[], V]


@pretty_repr
@dataclass(slots=True)
class LazyValue[V]:  # +V
    r"""A placeholder for uninitialized values.

    Args:
        func: The function to evaluate.
        args: The positional arguments to pass to the function.
        kwargs: The keyword arguments to pass to the function.
        type_hint: The type hint of the value.
    """

    MARKER: ClassVar[Final] = sentinel("MARKER")  # marker for uninitialized value

    func: Callable[..., V]
    args: tuple[object, ...] = ()
    kwargs: Mapping[str, object] = frozendict()

    _: KW_ONLY

    type_hint: str | None = None

    _value: V | LazyValue.MARKER = field(init=False, repr=False, compare=False)  # type: ignore

    @property
    def value(self) -> V:
        if self._value is self.MARKER:
            try:
                value = self.func(*self.args, **self.kwargs)
            except Exception as exc:
                exc.add_note("Failed to evaluate LazyValue.")
                raise
            self._value = value
        return self._value

    def __post_init__(self) -> None:
        if isinstance(self.func, LazyValue) and (self.args or self.kwargs):
            raise ValueError("Got unexpected args or kwargs for LazyValue.")

        self._value = LazyValue.MARKER

        self.type_hint = (
            get_return_typehint(self.func) if self.type_hint is None else self.type_hint
        )

    def __call__(self) -> V:  # for compatibility with Callable[[], V]
        return self.value

    @staticmethod
    def unwrap[T](arg: T | LazyValue[T], /) -> T:
        r"""Unwrap the value if it is a LazyValue."""
        if isinstance(arg, LazyValue):
            # recursion to unwrap nested LazyValues
            # TODO: check for fix-points?
            return LazyValue.unwrap(arg.value)
        return arg

    def __repr__(self) -> str:
        r"""Return a placeholder representation with the value's type hint."""
        return f"{self.__class__.__name__}<{self.type_hint}>"


@pretty_repr
class LazyDict[K = Any, V = Any](dict[K, V]):
    r"""Dictionary that evaluates and caches lazily registered values on access.

    Use `new` or `set_lazy` to register callables that can be invoked without
    arguments. To supply arguments, wrap the callable in a `LazyValue` or pass
    `args` and `kwargs` to `set_lazy`. Use `from_func` to pass each key as
    the first argument to a shared function.

    Note:
        - `__getitem__`, `get`, `pop`, and `popitem` evaluate lazy values.
        - `values` and `items` return views without evaluating lazy values.
        - `__setitem__` and `setdefault` store values as supplied; they do not
          wrap callables in `LazyValue`.
        - `get_lazy` retrieves a stored value without evaluating it.
    """

    @overload
    @staticmethod
    def new[T = Any, X = Any](  # pyright: ignore[reportOverlappingOverload]
        items: Mapping[T, Lazy[X]] | Iterable[tuple[T, Lazy[X]]] = ...,  # pyright: ignore[reportInvalidTypeVarUse]
        /,
    ) -> LazyDict[T, X]: ...
    @overload  # mapping and kwargs
    @staticmethod
    def new[T = Never, X = Any](
        items: Mapping[T, Lazy[X]] | Iterable[tuple[T, Lazy[X]]] = ...,  # pyright: ignore[reportInvalidTypeVarUse]
        /,
        **kwargs: Lazy[X],
    ) -> LazyDict[T | str, X]: ...
    @staticmethod
    def new[T = Never, X = Any](
        args: Mapping[T, Lazy[X]] | Iterable[tuple[T, Lazy[X]]] = (),
        /,
        **kwargs: Lazy[X],
    ) -> LazyDict[T, X] | LazyDict[T | str, X]:
        r"""Create a new LazyDict."""
        self = LazyDict[Any, X]()

        for key, value in dict(args).items():
            self.set_lazy(key, value)

        for str_key, value in kwargs.items():
            self.set_lazy(str_key, value)

        return self

    @staticmethod
    def from_func(
        func: Callable[Concatenate[K, ...], V],
        iterable: Iterable[K],
        /,
        *,
        args: tuple = (),
        kwargs: Mapping[str, object] = frozendict(),
        type_hint: str | None = None,
    ) -> LazyDict[K, V]:
        r"""Create a new LazyDict by passing the keys to a function.

        Args:
            iterable: The keys to use.
            func: The function to use. The first argument is the key.
            args: Additional fixed positional arguments to pass to the function.
            kwargs: Additional fixed keyword arguments to pass to the function.
            type_hint: The type hint of the values. Default: infer from `func`.
        """
        type_hint = get_return_typehint(func) if type_hint is None else type_hint

        return LazyDict.new(
            {
                key: LazyValue(
                    func, args=(key, *args), kwargs=kwargs, type_hint=type_hint
                )
                for key in iterable
            }
        )

    if TYPE_CHECKING:
        # fmt: off
        def values(self) -> ValuesView[V | LazyValue[V]]: ...  # type: ignore
        def items(self) -> ItemsView[K, V | LazyValue[V]]: ...  # type: ignore
        # fmt: on

    def __getitem__(self, key: K, /) -> V:
        r"""Get the value of the key."""
        value = super().__getitem__(key)
        unwrapped_value = LazyValue.unwrap(value)
        if unwrapped_value is not value:
            super().__setitem__(key, unwrapped_value)
        return unwrapped_value

    # @overload
    # def get_lazy(self, key: K, /) -> Optional[V | LazyValue[V]]: ...
    # @overload
    # def get_lazy[T](self, key: K, default: T, /) -> T | V | LazyValue[V]: ...
    def get_lazy[T](
        self, key: K, default: T | None = None, /
    ) -> V | LazyValue[V] | T | None:
        r"""Return the stored value or default without triggering lazy evaluation."""
        return super().get(key, default)

    def set_lazy(
        self,
        key: K,
        value: Lazy[V],
        *,
        args: tuple[object, ...] = (),
        kwargs: Mapping[str, object] = frozendict(),
    ) -> None:
        r"""Set the value wrapped as LazyValue."""
        lazy_value = LazyValue(value, args=args, kwargs=kwargs)
        super().__setitem__(key, lazy_value)  # type: ignore

    def asdict(self) -> dict[K, V]:
        r"""Return a dictionary with all values evaluated."""
        return {k: self[k] for k in self}

    # region dict-methods --------------------------------------------------------------

    def __or__[K2, V2](self, other: Mapping[K2, V2], /) -> LazyDict[K | K2, V | V2]:
        new_dict = super().__or__(dict(other))
        return LazyDict(new_dict)

    def __ror__[K2, V2](self, other: Mapping[K2, V2], /) -> LazyDict[K | K2, V | V2]:  # type: ignore
        new_dict = super().__ror__(dict(other))
        return LazyDict(new_dict)

    def copy(self) -> Self:
        r"""Return a shallow copy of the dictionary."""
        return self.__class__(super().copy())

    # NOTE: need to overwrite since dict.get does not call __getitem__.
    #   Also, dict.get has different overloads than Mapping.get.
    @overload
    def get(self, key: K, /, default: None = ...) -> V | None: ...
    @overload
    def get[T](self, key: K, /, default: T) -> V | T: ...
    def get[T](self, key: K, /, default: T | V | None = None) -> V | T | None:  # ty: ignore[incompatible-method-override]
        r"""Get the value of the key."""
        try:
            return self[key]
        except KeyError:
            return default

    @overload
    def pop(self, key: K, /) -> V: ...
    @overload
    def pop(self, key: K, default: V, /) -> V: ...
    @overload
    def pop[T](self, key: K, default: T, /) -> V | T: ...
    def pop[T](self, key: K, /, *args: *tuple[V | T, ...]) -> V | T:  # ty: ignore[incompatible-method-override]
        r"""Pop the value of the key."""
        value = super().pop(key, *args)
        return LazyValue.unwrap(value)

    def popitem(self) -> tuple[K, V]:
        r"""Pop the last item."""
        key, value = super().popitem()
        return key, LazyValue.unwrap(value)

    # endregion dict-methods -----------------------------------------------------------


@overload  # mapping only
def lazy_dict[K = Any, V = Any](  # pyright: ignore[reportOverlappingOverload]
    items: Mapping[K, Lazy[V]] | Iterable[tuple[K, Lazy[V]]] = ...,  # pyright: ignore[reportInvalidTypeVarUse]
    /,
) -> LazyDict[K, V]: ...
@overload  # mapping and kwargs
def lazy_dict[K = Never, V = Any](
    items: Mapping[K, Lazy[V]] | Iterable[tuple[K, Lazy[V]]] = ...,  # pyright: ignore[reportInvalidTypeVarUse]
    /,
    **kwargs: Lazy[V],
) -> LazyDict[K | str, V]: ...
def lazy_dict[K = Never, V = Any](
    arg: Mapping[K, Lazy[V]] | Iterable[tuple[K, Lazy[V]]] = (),
    /,
    **kwargs: Lazy[V],
) -> LazyDict[K, V] | LazyDict[K | str, V]:
    r"""Create a LazyDict from a mapping or iterable of key-callable pairs.

    Keyword arguments register additional lazy values under string keys.
    """
    return LazyDict.new(arg, **kwargs)
