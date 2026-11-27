r"""Register and install hooks on instance methods."""

__all__ = [
    "HookedCallable",
    "install_default_method_hooks",
    "is_hooked",
    "register_hooks",
]


import logging
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, ExitStack
from functools import wraps
from inspect import getattr_static
from typing import Concatenate, Protocol, cast

type Hook[T] = Callable[[T], None]
type ContextHook[T] = Callable[[T], AbstractContextManager[None]]
type ExceptionHook[T] = Callable[[T, Exception], None]

__logger__ = logging.getLogger(__name__)


class HookedCallable[T, **P, R](Protocol):
    r"""A callable that can be hooked with pre-, context-, exception-, and post-hooks."""

    @property
    def __hook_owner__(self) -> Callable | None: ...
    @property
    def pre_hooks(self) -> list[Hook[T]]: ...
    @property
    def ctx_hooks(self) -> list[ContextHook[T]]: ...
    @property
    def exc_hooks(self) -> list[ExceptionHook[T]]: ...
    @property
    def post_hooks(self) -> list[Hook[T]]: ...
    def __call__(self, inst: T, /, *args: P.args, **kwargs: P.kwargs) -> R: ...


def is_hooked(func: Callable, /) -> bool:
    r"""Check whether this function is hooked."""
    return getattr(func, "__hook_owner__", None) is not None


def register_hooks[T, **P, R](
    func: Callable[Concatenate[T, P], R],
    *,
    pre_hooks: Sequence[Hook[T]] = (),
    post_hooks: Sequence[Hook[T]] = (),
    ctx_hooks: Sequence[ContextHook[T]] = (),
    exc_hooks: Sequence[ExceptionHook[T]] = (),
) -> Callable[Concatenate[T, P], R]:
    r"""Register callbacks for an unbound instance method.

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
    """
    if not (pre_hooks or ctx_hooks or post_hooks or exc_hooks):
        __logger__.debug("Skipping hooks for method %r (no hooks given)", func)
        return func

    if getattr(func, "__isabstractmethod__", False):
        __logger__.debug("Skipping hooks for abstract method %r", func)
        return func

    if is_hooked(func):
        __logger__.debug("Extending existing hooks on method %r", func)
        registered = cast("HookedCallable[T, P, R]", func)
        registered.pre_hooks.extend(pre_hooks)
        registered.ctx_hooks.extend(ctx_hooks)
        registered.post_hooks.extend(post_hooks)
        registered.exc_hooks.extend(exc_hooks)
        return func

    # register the hooks
    __logger__.debug("Registering new hooks on method %r", func)
    pre_hooks = list(pre_hooks)
    ctx_hooks = list(ctx_hooks)
    exc_hooks = list(exc_hooks)
    post_hooks = list(post_hooks)
    method_name = func.__name__

    @wraps(func)
    def wrapper(self: T, /, *args: P.args, **kwargs: P.kwargs) -> R:
        if getattr(type(self), method_name, None) is not wrapper:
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

    wrapper.pre_hooks = pre_hooks  # type: ignore
    wrapper.ctx_hooks = ctx_hooks  # type: ignore
    wrapper.post_hooks = post_hooks  # type: ignore
    wrapper.exc_hooks = exc_hooks  # type: ignore
    wrapper.__hook_owner__ = wrapper  # type: ignore
    return wrapper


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

    Use this in `__init_subclass__` to give subclasses default hooks. Lookup
    follows the class's method resolution order, so a concrete implementation
    inherited from a mixin can receive hooks. An existing wrapper takes
    precedence, including one inherited from a base or copied by a slotted
    dataclass. Use `register_hooks` to append callbacks to a shared wrapper.

    Abstract methods and empty callback lists leave the class unchanged.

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
        ValueError: The name is a constructor lifecycle method or an alias for
            the method's original `__name__`.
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
    # even though register_hooks expects the instance as its first argument.
    if (method := getattr_static(cls, name, None)) is None:
        raise TypeError(f"{real_name} is not an instance method.")
    if isinstance(method, (classmethod, staticmethod)) or not callable(method):
        raise TypeError(f"{real_name} is not an instance method.")
    if is_inherited := (name not in cls.__dict__):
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

    wrapped = register_hooks(
        method,
        pre_hooks=pre_hooks,
        ctx_hooks=ctx_hooks,
        post_hooks=post_hooks,
        exc_hooks=exc_hooks,
    )
    setattr(cls, name, wrapped)
