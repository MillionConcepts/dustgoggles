"""Functional utilities and generators.

Generated callables can be sent to multiprocessing workers when their
factory arguments (including any callbacks) are picklable.
"""
import sys
from functools import partial, reduce, update_wrapper, wraps
from itertools import accumulate, repeat
from operator import add, and_, contains
from types import MethodType
from typing import Any, Callable, Collection, Iterable, Sequence


class _GeneratedFunction:
    """Recreate a closure from its factory call when unpickling."""

    def __init__(self, function, factory, *args):
        update_wrapper(self, function)
        if hasattr(function, "__wrapped__"):
            self.__wrapped__ = function.__wrapped__
        self._function = function
        self._factory = factory
        self._args = args

    def __call__(self, /, *args, **kwargs):
        return self._function(*args, **kwargs)

    def __get__(self, instance, owner=None):
        return self if instance is None else MethodType(self, instance)

    def __reduce__(self):
        # A module-level decorator has replaced the original by this name.
        module = sys.modules.get(self.__module__)
        if module is not None and vars(module).get(self.__name__) is self:
            return self.__name__
        return self._factory, self._args


def pass_parameters(func, *args, **kwargs):
    return func(*args, **kwargs)


def catch_interaction(
    noninteractive: Any, func: Callable, *args, _default: Any = "", **kwargs
):
    """
    if noninteractive is truthy, always return default. intended
    primarily as a wrapper to preempt attempts to prompt user input.
    """
    if noninteractive:
        return _default
    return func(*args, **kwargs)


def naturals() -> accumulate:
    return accumulate(repeat(1), add)


def zero(*_, **__) -> None:
    """take anything, return nothing"""
    return


def triggerize(niladic_function: Callable) -> Callable:
    """
    implicitly turns a function into a trigger step for
    a pipeline
    """

    @wraps(niladic_function)
    def trigger(deferred_state=None):
        niladic_function()
        return deferred_state

    return _GeneratedFunction(trigger, triggerize, niladic_function)


def are_in(items: Collection, oper: Callable = and_) -> Callable:
    """
    iterable -> function
    returns function that checks if its single argument contains all
    (or by changing oper, perhaps any) items
    """

    def in_it(container: Collection) -> bool:
        inclusion = partial(contains, container)
        return reduce(oper, map(inclusion, items))

    return _GeneratedFunction(in_it, are_in, items, oper)


def is_it(*types: type) -> Callable[[Any], bool]:
    """partially-evaluated predicate form of `isinstance`"""

    def it_is(whatever: Any):
        return isinstance(whatever, types)

    return _GeneratedFunction(it_is, is_it, *types)


def intersection(*iterables: Iterable) -> set:
    return reduce(and_, [set(iterable) for iterable in iterables])


def disjoint(*sets: Iterable) -> list[list]:
    shared = intersection(*sets)
    return [
        [file for file in this_set if file not in shared] for this_set in sets
    ]


def constant(value: Any) -> Callable:
    def return_constant(*_, **__):
        return value

    return _GeneratedFunction(return_constant, constant, value)


def splat(func: Callable) -> Callable[[Sequence], Any]:
    @wraps(func)
    def splatified(args: Sequence) -> Any:
        return func(*args)

    return _GeneratedFunction(splatified, splat, func)


def gmap(
    func: Callable,
    *iterables: Iterable,
    mapper: Callable[[Callable, tuple[Iterable]], Iterable] = map,
    evaluator: Callable[[Iterable], Any] = tuple
):
    """
    'greedy map' function. map `func` across `iterables` using `mapper` and
    evaluate with `evaluator`.
    because we splat the variadic `iterables` argument into `mapper`, behavior
    is roughly equivalent to `itertools.starmap` if you pass more than one
    iterable.
    for cases in which you need a terse or configurable way to map and
    immediately evaluate functions.
    """
    return evaluator(mapper(func, *iterables))


def filtern(func: Callable, iterable: Iterable):
    """
    similar to gmap(func, things, mapper=filter, evaluator=next).
    for slightly faster or simpler cases.
    """
    return next(filter(func, iterable))


def argstop(func, arg_count=0, unpack=True):
    @wraps(func)
    def stopargs(*args, **kwargs):
        if (len(args) == 1) and (unpack is True):
            args = args[0]
        args = args[:arg_count]
        return func(*args, **kwargs)

    return _GeneratedFunction(stopargs, argstop, func, arg_count, unpack)


def optionalize(func: Callable, exc_callback: Callable = zero) -> Callable:
    """return an optional version of `func`."""
    @wraps(func)
    def optionally(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except KeyboardInterrupt:
            raise
        except Exception as e:
            exc_callback(e)
    return _GeneratedFunction(optionally, optionalize, func, exc_callback)
