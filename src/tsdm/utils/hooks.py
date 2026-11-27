r"""Register and install hooks on instance methods."""

__all__ = [
    "HookRegistry",
    "HookedCallable",
    "install_default_method_hooks",
    "is_hooked",
    "register_method_hooks",
]


import logging
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, ExitStack
from functools import wraps
from inspect import getattr_static
from typing import Concatenate, Protocol, ReadOnly, TypedDict, TypeIs, cast

type Hook[T] = Callable[[T], None]
type ContextHook[T] = Callable[[T], AbstractContextManager[None]]
type ExceptionHook[T] = Callable[[T, Exception], None]

__logger__ = logging.getLogger(__name__)


class HookRegistry[T](TypedDict):
    r"""Read-only entries containing mutable callback lists for a callable."""

    pre_hooks: ReadOnly[list[Hook[T]]]
    ctx_hooks: ReadOnly[list[ContextHook[T]]]
    exc_hooks: ReadOnly[list[ExceptionHook[T]]]
    post_hooks: ReadOnly[list[Hook[T]]]


class HookedCallable[T, **P, R](Protocol):
    r"""A callable that can be hooked with pre-, context-, exception-, and post-hooks."""

    @property
    def __name__(self) -> str: ...
    @property
    def __hooks__(self) -> HookRegistry[T]: ...
    def __call__(self, inst: T, /, *args: P.args, **kwargs: P.kwargs) -> R: ...


def is_hooked[T, **P, R](
    func: Callable[Concatenate[T, P], R], /
) -> TypeIs[HookedCallable[T, P, R]]:
    r"""Check whether this function is hooked."""
    if not isinstance(getattr(func, "__name__", None), str):
        return False

    match getattr(func, "__hooks__", None):
        case {
            "pre_hooks": list(),
            "ctx_hooks": list(),
            "exc_hooks": list(),
            "post_hooks": list(),
        }:
            pass
        case _:
            return False

    return True


def register_method_hooks[T, **P, R](
    func: Callable[Concatenate[T, P], R],
    *,
    pre_hooks: Sequence[Hook[T]] = (),
    post_hooks: Sequence[Hook[T]] = (),
    ctx_hooks: Sequence[ContextHook[T]] = (),
    exc_hooks: Sequence[ExceptionHook[T]] = (),
) -> HookedCallable[T, P, R]:
    r"""Register callbacks for an unbound instance method.

    An empty registration still returns a hook wrapper. Registering an
    abstract method logs a warning and preserves its abstract status.

    Pre-hooks run before the call and context hooks surround it. Context hooks
    must propagate failures. Exception hooks run on failure of the callable or
    its contexts. Post-hooks run after the callable and its contexts succeed.
    Callback failures propagate to the caller unless handled by the callback.
    A failing exception hook stops the remaining hooks and is raised with the
    callable's exception as context.

    Install the wrapper under the method's original `__name__`. Each wrapper
    checks at entry whether lookup on the receiver's class selects it. A call
    through `super()` into an overridden method runs that method's body alone.
    Calls on other instances and recursive calls through the selected method
    each run their own hooks. Aliases under another name and decorators that
    change the method name are outside this contract.

    Pass the returned wrapper to subsequent registrations to compose hooks.
    Each call appends its callbacks in the order supplied within each hook
    kind. Existing wrappers are extended in place, so classes sharing a
    wrapper see the appended hooks.

    Use `install_default_method_hooks` for automatic setup in `__init_subclass__`.
    Calling `register_method_hooks` there can append callbacks to a wrapper shared
    with a base class or register the same callbacks twice when a slotted
    dataclass recreates the class.
    """
    if is_hooked(func):
        __logger__.debug("Extending existing hooks on method %r", func)
        hooks = func.__hooks__
        hooks["pre_hooks"].extend(pre_hooks)
        hooks["ctx_hooks"].extend(ctx_hooks)
        hooks["post_hooks"].extend(post_hooks)
        hooks["exc_hooks"].extend(exc_hooks)
        return func

    if (name := getattr(func, "__name__", None)) is None:
        raise TypeError("Cannot register hooks on a method with no name")

    if getattr(func, "__isabstractmethod__", False):
        __logger__.warning("Registering hooks for abstract method %r", func)

    # register the hooks
    __logger__.debug("Registering new hooks on method %r", func)
    pre_hooks = list(pre_hooks)
    ctx_hooks = list(ctx_hooks)
    exc_hooks = list(exc_hooks)
    post_hooks = list(post_hooks)

    @wraps(func)
    def wrapper(self: T, /, *args: P.args, **kwargs: P.kwargs) -> R:
        if getattr(cls := type(self), name, None) is not wrapper:
            __logger__.debug("%s.%s: skipping hooks in super() call ", cls, name)
            return func(self, *args, **kwargs)

        for hook in pre_hooks:
            # note: any failing pre-hook means the method should not proceed
            hook(self)

        try:
            if ctx_hooks:
                # run with contextual hooks
                with ExitStack() as stack:
                    for hook in ctx_hooks:
                        stack.enter_context(hook(self))
                    result = func(self, *args, **kwargs)
            else:
                # fast path skipping context manager
                result = func(self, *args, **kwargs)

        except Exception as exc:
            for hook in exc_hooks:
                hook(self, exc)
            raise

        for hook in post_hooks:
            # note: any failing post-hook means the results are invalid
            hook(self)
        return result

    wrapper.__hooks__ = HookRegistry(  # type: ignore
        {
            "pre_hooks": pre_hooks,
            "ctx_hooks": ctx_hooks,
            "post_hooks": post_hooks,
            "exc_hooks": exc_hooks,
        }
    )
    return cast("HookedCallable[T, P, R]", wrapper)


def install_default_method_hooks[T](
    cls: type[T],
    name: str,
    /,
    *,
    pre_hooks: Sequence[Hook[T]] = (),
    ctx_hooks: Sequence[ContextHook[T]] = (),
    post_hooks: Sequence[Hook[T]] = (),
    exc_hooks: Sequence[ExceptionHook[T]] = (),
) -> None:
    r"""Install a local wrapper for an unhooked concrete instance method.

    Call this after `super().__init_subclass__()` to give subclasses default
    hooks. Method lookup follows the subclass's method resolution order, so a
    concrete implementation inherited from a mixin can receive hooks. The
    wrapper is installed on `cls`.

    An existing wrapper takes precedence over the defaults. This lets a
    subclass reuse an inherited wrapper and a slotted dataclass reuse the
    wrapper copied into its replacement class. A concrete, unwrapped
    override gets its own wrapper. Abstract methods and empty callback lists
    leave the class unchanged.

    Constructor lifecycle methods (`__new__`, `__init__`, and `__post_init__`)
    need their own installation policy. Class decorators can still supply the
    final initializer after `__init_subclass__` runs. Installing an inherited
    `__init__` at that point can prevent a dataclass from generating its own.

    Args:
        cls: Class on which to install a wrapper.
        name: Attribute name, matching the method's original `__name__`.
        pre_hooks: Callbacks that run before the method.
        ctx_hooks: Factories for context managers surrounding the method.
        post_hooks: Callbacks that run after the method succeeds.
        exc_hooks: Callbacks that receive an exception from the method or its contexts.

    Raises:
        TypeError: The attribute is missing, a class method, a static method,
            or noncallable.
        ValueError: The name is a constructor lifecycle method.

    Examples:
        ```pycon
        >>> from tsdm.utils.hooks import install_default_method_hooks
        >>> class Task:
        ...     def __init_subclass__(cls) -> None:
        ...         super().__init_subclass__()
        ...         install_default_method_hooks(cls, "run", post_hooks=(cls.report,))
        ...
        ...     def report(self, /) -> None:
        ...         print("Task finished")
        ...
        >>> class Compute(Task):
        ...     def run(self, /) -> int:
        ...         return 42
        ...
        >>> class DerivedTask(Compute):
        ...     pass
        ...
        >>> DerivedTask().run()
        Task finished
        42

        ```
    """
    real_name = f"{cls.__qualname__}.{name}"
    # Reject these names even if the method is absent. A class decorator may
    # supply it later, so lookup cannot tell us whether construction is ready
    # to be wrapped.
    if name in {"__new__", "__init__", "__post_init__"}:
        raise ValueError(
            f"{real_name} is a constructor lifecycle method."
            f" Install its hooks separately."
        )

    # Inspect the resolved attribute without binding descriptors. In particular,
    # a static method would look like a plain function after normal class lookup,
    # even though register_method_hooks expects the instance as its first argument.
    if (method := getattr_static(cls, name, None)) is None:
        raise TypeError(f"{real_name} is not an instance method.")
    if isinstance(method, (classmethod, staticmethod)) or not callable(method):
        raise TypeError(f"{real_name} is not an instance method.")
    if name not in cls.__dict__:
        __logger__.debug(f"{real_name} is an inherited method")

    # Skip if the method is already hooked, otherwise the same hooks may get
    # registered multiple times as __init_subclass__ may get called multiple times,
    # for instance when `@dataclass(slots=True)` is used.
    if is_hooked(method):
        __logger__.debug(f"{real_name}: skipping already hooked parent method")
        return

    # Skip hooking abstract methods
    if getattr(method, "__isabstractmethod__", False):
        __logger__.debug(f"{real_name}: skipping abstract method")
        return

    if not (pre_hooks or ctx_hooks or post_hooks or exc_hooks):
        __logger__.debug(f"{real_name}: skipping empty hook lists")
        return

    wrapped = register_method_hooks(
        method,
        pre_hooks=pre_hooks,
        ctx_hooks=ctx_hooks,
        post_hooks=post_hooks,
        exc_hooks=exc_hooks,
    )
    setattr(cls, name, wrapped)
