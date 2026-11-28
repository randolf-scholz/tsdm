r"""Measure the relative cost of common Python operations.

Run with `uv run pytest tests/third_party/benchmark_python_ops.py --benchmark-compare=`.
The empty comparison option overrides the project default for this run.
The suite warms up each case and measures thread CPU time over repeated rounds.
Each measured call runs 512 operations. Divide the median by 512 for time per
operation, or by the `pass` median for a ratio. Use the interquartile range (IQR)
to judge how much the rounds vary. The `pass` baseline includes timing-loop
overhead and depends on the interpreter.

On Linux, run the same command under `taskset -c <cpu>` with an available logical
CPU to keep repeated runs on the same core.

Copies use exact built-in types. On CPython, `tuple(items)` and `items[:]` reuse
an exact tuple, while `(*items,)` rebuilds it. The list-to-tuple cases compare
the constructor and unpacking when both allocate a tuple. String operations
such as `str(items)` can also reuse an exact string.
"""

from contextlib import nullcontext
from time import thread_time
from timeit import Timer

import pytest
from pytest_benchmark.fixture import BenchmarkFixture

BATCH_SIZE = 512
SIZES = {"tiny": 3, "small": 100, "medium": 10_000}


def _benchmark_group(group: str, /) -> pytest.MarkDecorator:
    return pytest.mark.benchmark(
        group=group,
        disable_gc=True,
        timer=thread_time,
        warmup=True,
        warmup_iterations=4_096,
        min_time=0.001,
        min_rounds=15,
        max_time=0.2,
    )


def _measure(
    benchmark: BenchmarkFixture, statement: str, /, *, setup: str, **namespace: object
) -> None:
    # Compile the snippet once and run it inline in timeit's loop, so each
    # operation avoids a separate call through a Python wrapper.
    timer = Timer(statement, setup=setup, globals=namespace)
    benchmark.extra_info["operations_per_call"] = BATCH_SIZE
    benchmark(timer.timeit, BATCH_SIZE)


class _AttributeHolder:
    r"""An ordinary instance with an existing attribute."""

    def __init__(self) -> None:
        self.x = 1


def _empty_function() -> None:
    pass


@_benchmark_group("Scalar operations")
class TestScalarOperations:
    r"""Compare individual statements against an empty loop body."""

    OPERATIONS = {
        "pass": "pass",
        "lookup-local": "x",
        "lookup-attribute": "obj.x",
        "lookup-getattr": 'getattr(obj, "x")',
        "assign-local": "x = 1",
        "assign-attribute": "obj.x = 1",
        "assign-setattr": 'setattr(obj, "x", 1)',
        "call-def": "call_def()",
        "call-lambda": "call_lambda()",
        "with-nullcontext": "with nullcontext():\n    pass",
    }

    @pytest.mark.parametrize("case", OPERATIONS)
    def test_statement(self, benchmark: BenchmarkFixture, case: str) -> None:
        _measure(
            benchmark,
            self.OPERATIONS[case],
            setup="x = 1\nobj = subject\ncall_def, call_lambda = calls\nnullcontext = manager",
            subject=_AttributeHolder(),
            calls=(_empty_function, lambda: None),
            manager=nullcontext,
        )


@pytest.mark.parametrize("size", SIZES)
class TestShallowCopy:
    r"""Compare shallow copies and conversions on existing built-in values."""

    DICT_COPIES = {
        "constructor": "dict(items)",
        "unpack": "{**items}",
        "method": "items.copy()",
    }
    LIST_COPIES = {
        "constructor": "list(items)",
        "unpack": "[*items]",
        "method": "items.copy()",
        "slice": "items[:]",
    }
    SET_COPIES = {
        "constructor": "set(items)",
        "unpack": "{*items}",
        "method": "items.copy()",
    }
    TUPLE_CONVERSIONS = {
        "constructor": "tuple(items)",
        "unpack": "(*items,)",
    }
    TUPLE_COPIES = {**TUPLE_CONVERSIONS, "slice": "items[:]"}
    STRING_COPIES = {
        "constructor": "str(items)",
        "f-string": 'f"{items}"',
        "slice": "items[:]",
    }

    @_benchmark_group("Dict shallow copies")
    @pytest.mark.parametrize("case", DICT_COPIES)
    def test_dict(self, benchmark: BenchmarkFixture, case: str, *, size: str) -> None:
        data = dict.fromkeys(range(SIZES[size]), 1)
        _measure(benchmark, self.DICT_COPIES[case], setup="items = data", data=data)

    @_benchmark_group("List shallow copies")
    @pytest.mark.parametrize("case", LIST_COPIES)
    def test_list(self, benchmark: BenchmarkFixture, case: str, *, size: str) -> None:
        data = list(range(SIZES[size]))
        _measure(benchmark, self.LIST_COPIES[case], setup="items = data", data=data)

    @_benchmark_group("Set shallow copies")
    @pytest.mark.parametrize("case", SET_COPIES)
    def test_set(self, benchmark: BenchmarkFixture, case: str, *, size: str) -> None:
        data = set(range(SIZES[size]))
        _measure(benchmark, self.SET_COPIES[case], setup="items = data", data=data)

    @_benchmark_group("Tuple operations on tuple input")
    @pytest.mark.parametrize("case", TUPLE_COPIES)
    def test_tuple(self, benchmark: BenchmarkFixture, case: str, *, size: str) -> None:
        data = tuple(range(SIZES[size]))
        _measure(benchmark, self.TUPLE_COPIES[case], setup="items = data", data=data)

    @_benchmark_group("Tuple construction from list")
    @pytest.mark.parametrize("case", TUPLE_CONVERSIONS)
    def test_tuple_from_list(
        self, benchmark: BenchmarkFixture, case: str, *, size: str
    ) -> None:
        data = list(range(SIZES[size]))
        _measure(
            benchmark, self.TUPLE_CONVERSIONS[case], setup="items = data", data=data
        )

    @_benchmark_group("String shallow copies")
    @pytest.mark.parametrize("case", STRING_COPIES)
    def test_string(self, benchmark: BenchmarkFixture, case: str, *, size: str) -> None:
        data = "x" * SIZES[size]
        _measure(benchmark, self.STRING_COPIES[case], setup="items = data", data=data)


def _increment(x: int, /) -> int:
    return x + 1


def _measure_builder(
    benchmark: BenchmarkFixture, statement: str, /, *, size: int
) -> None:
    # Release each result before the next iteration for all variants.
    _measure(
        benchmark,
        f"{statement}\ndel out",
        setup="items, f = data, transform",
        data=list(range(size)),
        transform=_increment,
    )


@pytest.mark.parametrize("size", SIZES)
class TestCollectionBuilding:
    r"""Build equivalent collections by applying the same function to each item."""

    LIST_BUILDERS = {
        "loop": "out = []\nfor x in items:\n    out.append(f(x))",
        "comprehension": "out = [f(x) for x in items]",
        "map": "out = list(map(f, items))",
    }
    SET_BUILDERS = {
        "loop": "out = set()\nfor x in items:\n    out.add(f(x))",
        "comprehension": "out = {f(x) for x in items}",
        "map": "out = set(map(f, items))",
    }
    DICT_BUILDERS = {
        "loop": "out = {}\nfor x in items:\n    out[x] = f(x)",
        "comprehension": "out = {x: f(x) for x in items}",
        "map": "out = dict(zip(items, map(f, items)))",
    }

    @_benchmark_group("List construction")
    @pytest.mark.parametrize("case", LIST_BUILDERS)
    def test_list(self, benchmark: BenchmarkFixture, case: str, *, size: str) -> None:
        _measure_builder(benchmark, self.LIST_BUILDERS[case], size=SIZES[size])

    @_benchmark_group("Set construction")
    @pytest.mark.parametrize("case", SET_BUILDERS)
    def test_set(self, benchmark: BenchmarkFixture, case: str, *, size: str) -> None:
        _measure_builder(benchmark, self.SET_BUILDERS[case], size=SIZES[size])

    @_benchmark_group("Dict construction")
    @pytest.mark.parametrize("case", DICT_BUILDERS)
    def test_dict(self, benchmark: BenchmarkFixture, case: str, *, size: str) -> None:
        _measure_builder(benchmark, self.DICT_BUILDERS[case], size=SIZES[size])
