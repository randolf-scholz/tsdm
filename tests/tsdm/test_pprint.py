r"""Test tsdm.utils.pprint."""

import datetime as dt
import math
from collections import (
    ChainMap,
    Counter,
    OrderedDict,
    UserDict,
    UserList,
    UserString,
    defaultdict,
    deque,
)
from collections.abc import Callable, Iterator, Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass
from types import MappingProxyType, SimpleNamespace
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
import torch
from numpy.typing import NDArray

from tsdm.types import (
    DataclassType,
    HasDTypes,
    NamedTupleType,
    SupportsArray,
    SupportsDataFrame,
)
from tsdm.utils.pprint import (
    INDENT,
    Identifier,
    ReprOptions,
    _repr_array,
    _repr_dataclass,
    _repr_mapping,
    _repr_namedtuple,
    _repr_sequence,
    _repr_set,
    _repr_table,
    pretty_repr,
    repr_compact,
    repr_object,
)

INDENTATION = " " * INDENT


def test_identifier_lookup() -> None:
    r"""Look up labels through the constructor and classify objects through `get`."""
    assert Identifier("mapping") is Identifier.MAPPING
    assert Identifier.get("mapping") is None
    assert Identifier.get("custom label") is None
    assert Identifier.get([1]) is Identifier.SEQUENCE
    assert Identifier.get(object()) is None
    assert repr_compact(object(), recursive=True) == "object()"
    with pytest.raises(ValueError, match="not a valid Identifier"):
        Identifier("<mapping>")
    with pytest.raises(ValueError, match="not a valid Identifier"):
        Identifier([1])


def test_pprint_types_and_functions() -> None:
    r"""Use shared formatters for types and both kinds of functions."""

    def example() -> None:
        pass

    assert Identifier.get(example) is Identifier.FUNCTION
    assert Identifier.get(len) is Identifier.FUNCTION
    for formatter in (repr_compact, repr_object):
        assert formatter(int, identifier="custom") == "int<custom>"
        assert formatter(example) == "example"
        assert formatter(example, identifier="custom") == "example<custom>"
        assert formatter(len) == "<built-in function len>"
        assert formatter(len, identifier="custom") == "<custom><built-in function len>"


def test_identifier_overlapping_categories() -> None:
    r"""Use the first matching category for objects that match several."""

    @dataclass
    class MappingDataclass(dict):
        r"""A mapping that also matches the dataclass protocol."""

    assert Identifier.get(MappingDataclass()) is Identifier.DATACLASS


@pytest.mark.parametrize(
    ("identifier", "label"),
    [
        ("custom", "<custom>"),
        ("déjà_vu", "<déjà_vu>"),
        (" custom label ", "< custom label >"),
        ("<custom>", "<<custom>>"),
        ("2,3", "<2,3>"),
        (Identifier.MAPPING, "<mapping>"),
        ("", ""),
        (None, ""),
    ],
)
def test_custom_identifier(identifier: str | None, label: str) -> None:
    r"""Display custom identifiers with angle brackets and omit empty labels."""
    assert repr_object(1, identifier=identifier) == f"{label}1"
    assert repr_object([1], identifier=identifier, linebreaks=False) == f"{label}[1]"
    assert repr_object(object(), identifier=identifier) == f"object{label}()"
    assert repr_compact(object(), identifier=identifier) == f"object{label}()"
    actual = repr_object(object(), identifier=identifier, fallback=lambda _: "fallback")
    assert actual == f"{label}fallback"


@dataclass
class ExampleDataclass:
    r"""Example Dataclass."""

    a: int
    b: str
    c: float


@pytest.mark.parametrize(
    ("identifier", "expected"),
    [(None, "ExampleDataclass<dataclass>(1)"), ("", "ExampleDataclass(1)")],
)
def test_identifier_for_wrapped_payload(identifier: str | None, expected: str) -> None:
    r"""Infer the label from the wrapper unless the caller supplies one."""
    wrapper = ExampleDataclass(2, "ignored", 3.0)
    actual = repr_object([1], wrapped=wrapper, linebreaks=False, identifier=identifier)
    assert actual == expected


class ExampleNamedTuple(NamedTuple):
    r"""Example NamedTuple."""

    a: int
    b: str
    c: float


class ExampleMapping(Mapping):
    r"""Example Mapping."""

    def __init__(self, data: dict[str, Any]):
        self.data = data

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.data)

    def __len__(self) -> int:
        return len(self.data)


class ExampleSequence(Sequence):
    r"""Example Sequence."""

    def __init__(self, data: list[Any]):
        self.data = data

    def __getitem__(self, index: int | slice) -> Any:
        return self.data[index]

    def __iter__(self) -> Iterator[Any]:
        return iter(self.data)

    def __len__(self) -> int:
        return len(self.data)


class ArrayMapping(dict[str, int]):
    r"""Mapping with an array view of its values."""

    def __array__(self) -> NDArray[np.int64]:
        return np.array(list(self.values()), dtype=np.int64)


class TableMapping(ArrayMapping):
    r"""Mapping that supports both table and array interchange."""

    def __dataframe__(self) -> object:
        return pa.table({"value": list(self.values())}).__dataframe__()


@pytest.mark.parametrize(
    ("base", "args", "formatter"),
    [
        pytest.param(TableMapping, ({"a": 1, "b": 2},), _repr_table, id="table"),
        pytest.param(ArrayMapping, ({"a": 1, "b": 2},), _repr_array, id="array"),
        pytest.param(ExampleDataclass, (1, "a", 1.25), _repr_dataclass, id="dataclass"),
        pytest.param(
            ExampleNamedTuple, (1, "a", 1.25), _repr_namedtuple, id="namedtuple"
        ),
        pytest.param(dict, ({"a": 1},), _repr_mapping, id="mapping"),
        pytest.param(list, ([1, 2],), _repr_sequence, id="sequence"),
        pytest.param(set, ({1, 2},), _repr_set, id="set"),
    ],
)
def test_pretty_repr_dispatch(
    *, base: type, args: tuple[object, ...], formatter: Callable[..., str]
) -> None:
    r"""Use the same formatter for decorated and undecorated representations."""
    cls = pretty_repr(type("Decorated", (base,), {}), linebreaks=False)
    obj = cls(*args)
    expected = formatter(obj, linebreaks=False)
    assert repr(obj) == repr_object(obj, linebreaks=False) == expected
    assert repr_object(cls) == cls.__name__


BUILTIN_SCALARS: dict[str, tuple[object, str]] = {
    "int": (1, "1"),
    "float": (1.25, "1.25"),
    "inf": (math.inf, "inf"),
    "nan": (math.nan, "nan"),
    "complex": (1.0 + 2.0j, "(1+2j)"),
    "str": ("a", "'a'"),
    "bytes": (b"a", "b'a'"),
    "datetime": (dt.datetime(2024, 1, 1), "datetime.datetime(2024, 1, 1, 0, 0)"),
    "timedelta": (dt.timedelta(seconds=1), "datetime.timedelta(seconds=1)"),
    "none": (None, "None"),
    "true": (True, "True"),
    "false": (False, "False"),
    "ellipsis": (Ellipsis, "Ellipsis"),
    "not_implemented": (NotImplemented, "NotImplemented"),
    "sentinel": (sentinel("MISSING"), "MISSING"),
    "sentinel_custom_repr": (sentinel("MISSING", repr="<missing>"), "<missing>"),
    "sentinel_empty_repr": (sentinel("MISSING", repr=""), ""),
}


@pytest.mark.parametrize("case", BUILTIN_SCALARS)
def test_builtins(case: str) -> None:
    r"""Check both representations of supported Python scalars."""
    obj, expected = BUILTIN_SCALARS[case]
    assert repr_object(obj) == expected
    assert repr_compact(obj) == expected


@pytest.mark.parametrize(
    ("obj", "expected", "expected_compact"),
    [
        ([1], "[1]", "[...]"),
        ((1,), "(1,)", "(...)"),
        ((1, 2), "(1, 2)", "(...)"),
        ({"a": 1}, "{a: 1}", "{...}"),
        ({1}, "{1}", "{...}"),
        (frozenset({1}), "frozenset({1})", "frozenset({...})"),
        (frozendict(a=1), "frozendict({a: 1})", "frozendict({...})"),
        (MappingProxyType({"a": 1}), "mappingproxy({a: 1})", "mappingproxy({...})"),
        ({"a": 1}.keys(), "dict_keys(['a'])", "dict_keys([...])"),
        ({"a": 1}.items(), "dict_items([('a', 1)])", "dict_items([...])"),
        (OrderedDict(a=1).keys(), "odict_keys(['a'])", "odict_keys([...])"),
        (OrderedDict(a=1).items(), "odict_items([('a', 1)])", "odict_items([...])"),
        (memoryview(b"ab"), "memoryview(97, 98)", "memoryview()"),
        (OrderedDict(a=1), "OrderedDict({a: 1})", "OrderedDict({...})"),
        (Counter("a"), "Counter({a: 1})", "Counter({...})"),
        (defaultdict(int, a=1), "defaultdict({a: 1})", "defaultdict({...})"),
        (ChainMap({"a": 1}, {"b": 2}), "ChainMap({b: 2, a: 1})", "ChainMap({...})"),
        (UserDict(a=1), "UserDict({a: 1})", "UserDict({...})"),
        (UserList([1]), "UserList([1])", "UserList([...])"),
        (deque([1]), "deque([1])", "deque([...])"),
    ],
)
def test_standard_containers(obj: object, expected: str, expected_compact: str) -> None:
    r"""Use native brackets and no automatic identifier for standard containers."""
    assert repr_object(obj, linebreaks=False, recursive=True) == expected
    assert repr_compact(obj) == expected_compact
    assert repr_compact(obj, recursive=True) == expected_compact


@pytest.mark.parametrize(
    ("obj", "expected"),
    [
        ([], "[]"),
        ((), "()"),
        ({}, "{}"),
        (set(), "set()"),
        (frozenset(), "frozenset()"),
        (frozendict(), "frozendict()"),
        ({}.keys(), "dict_keys()"),
        (OrderedDict(), "OrderedDict()"),
        (UserList(), "UserList()"),
        (deque(), "deque()"),
    ],
)
def test_empty_standard_containers(obj: object, expected: str) -> None:
    r"""Distinguish empty containers from nonempty ones."""
    assert repr_object(obj) == expected
    assert repr_compact(obj) == expected


def test_standard_container_identifier() -> None:
    r"""Place the identifier after the title, if there is one."""
    options: ReprOptions = {"identifier": "custom", "linebreaks": False}
    assert repr_object([1], **options) == "<custom>[1]"
    assert repr_compact([1], **options) == "<custom>[...]"
    assert repr_object(frozenset({1}), **options) == "frozenset<custom>({1})"
    assert repr_compact(frozenset({1}), **options) == "frozenset<custom>({...})"


def test_standard_container_multiline() -> None:
    r"""Keep both brackets on the same line in multiline output."""
    assert repr_object(deque([1, 2])) == "deque([\n    1,\n    2,\n])"
    assert repr_object((1,)) == "(\n    1,\n)"


def test_standard_container_subclass() -> None:
    r"""Label subclasses defined outside of the standard library."""

    class CustomList(UserList):
        r"""A `UserList` subclass."""

    assert repr_object(CustomList([1]), linebreaks=False) == "CustomList<sequence>(1)"


@pytest.mark.parametrize(
    ("obj", "expected"),
    [
        (bytearray(b"ab"), "bytearray(b'ab')"),
        (bytearray(), "bytearray(b'')"),
        (UserString("ab"), "UserString('ab')"),
        (UserString(""), "UserString('')"),
    ],
)
def test_string_like_types(obj: object, expected: str) -> None:
    r"""Show string-like types by value rather than by item."""
    assert repr_object(obj) == expected
    assert repr_compact(obj) == expected


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        (0, "deque()"),
        (3, "deque([0, 1, 2])"),
        (10, "deque([0, 1, ..., 9])"),
    ],
)
def test_sequence_without_slicing(size: int, expected: str) -> None:
    r"""Format and truncate sequences that only support integer indexing."""
    obj = deque(range(size))
    assert repr_object(obj, linebreaks=False, maxitems=3) == expected


@pytest.mark.parametrize("obj", [range(0), range(3), range(1, 100, 2)])
def test_range_native_repr(obj: range) -> None:
    r"""Show ranges by their bounds rather than their items."""
    assert repr_object(obj) == repr(obj)
    assert repr_compact(obj) == repr(obj)
    assert repr_object([obj], linebreaks=False) == f"[{obj!r}]"


@pytest.mark.parametrize("recursive", [True, False])
def test_repr_object_empty_set(recursive: bool) -> None:
    r"""Distinguish empty sets from empty dictionaries."""
    assert repr_object(set(), recursive=recursive) == "set()"
    assert repr_object(frozenset(), recursive=recursive) == "frozenset()"
    assert repr_object({}, recursive=recursive) == "{}"


def test_repr_compact_container_subclass() -> None:
    r"""Show the type name for subclasses of builtin containers."""

    class CustomList(list):
        r"""A list subclass."""

    assert repr_compact(CustomList([1])) == "CustomList()"
    assert repr_compact(CustomList([1]), recursive=True) == "CustomList<sequence>()"


def test_nonrecursive_nested_containers() -> None:
    r"""Abbreviate nested containers in nonrecursive representations."""
    nested = [[1], [], {"a": 1}, {}]
    assert repr_object(nested, recursive=False) == "[[...], [], {...}, {}]"
    mapping = {"x": [1], "y": {}}
    assert repr_object(mapping, recursive=False) == "{x: [...], y: {}}"


@pytest.mark.parametrize(
    ("tup", "expected"),
    [
        (
            ExampleNamedTuple(1, "a", 1.25),
            "ExampleNamedTuple<namedtuple>(\n\ta: 1,\n\tb: 'a',\n\tc: 1.25,\n)",
        ),
    ],
)
def test_pprint_namedtuple(tup: NamedTupleType, expected: str) -> None:
    r"""Test pprint_namedtuple."""
    result = _repr_namedtuple(tup)
    expected = expected.replace("\t", INDENTATION)
    assert result == expected


@pytest.mark.parametrize(
    ("dc", "expected"),
    [
        (
            ExampleDataclass(1, "a", 1.25),
            "ExampleDataclass<dataclass>(\n\ta: 1,\n\tb: 'a',\n\tc: 1.25,\n)",
        ),
    ],
)
def test_pprint_dataclass(dc: DataclassType, expected: str) -> None:
    r"""Test pprint_dataclass."""
    result = _repr_dataclass(dc)
    expected = expected.replace("\t", INDENTATION)
    assert result == expected


@pytest.mark.parametrize(
    ("mapping", "expected"),
    [
        (
            {"foo": 0, "foobar": 1},
            "{\n\tfoo   : 0,\n\tfoobar: 1,\n}",
        ),
        (
            ExampleMapping({"a": 1, "b": "a", "c": 1.25}),
            "ExampleMapping<mapping>(\n\ta: 1,\n\tb: 'a',\n\tc: 1.25,\n)",
        ),
    ],
)
def test_pprint_mapping(mapping: Mapping, expected: str) -> None:
    r"""Test pprint_mapping."""
    result = _repr_mapping(mapping)
    expected = expected.replace("\t", INDENTATION)
    assert result == expected


@pytest.mark.parametrize(
    ("seq", "expected"),
    [
        (
            (1, "a", 1.25),
            "(\n\t1,\n\t'a',\n\t1.25,\n)",
        ),
        (
            [1, "a", 1.25],
            "[\n\t1,\n\t'a',\n\t1.25,\n]",
        ),
        (
            ExampleSequence([1, "a", 1.25]),
            "ExampleSequence<sequence>(\n\t1,\n\t'a',\n\t1.25,\n)",
        ),
    ],
)
def test_pprint_sequence(seq: Sequence, expected: str) -> None:
    r"""Test pprint_sequence."""
    result = _repr_sequence(seq)
    expected = expected.replace("\t", INDENTATION)
    assert result == expected


# NOTE: Order is not guaranteed for sets.
@pytest.mark.parametrize(
    ("obj", "expected"),
    [
        (
            {1, "a"},
            {
                "{\n\t1,\n\t'a',\n}",
                "{\n\t'a',\n\t1,\n}",
            },
        ),
        (
            frozenset({1, "a"}),
            {
                "frozenset({\n\t1,\n\t'a',\n})",
                "frozenset({\n\t'a',\n\t1,\n})",
            },
        ),
    ],
)
def test_pprint_set(obj: AbstractSet, expected: set[str]) -> None:
    r"""Test pprint_set."""
    result = _repr_set(obj)
    expected = {exp.replace("\t", INDENTATION) for exp in expected}
    assert result in expected


@pytest.mark.parametrize(
    ("limit", "sequence", "mapping", "set_items"),
    [
        (0, "[...]", "{...}", "..."),
        (1, "['first', ...]", "{a: 'first', ...}", "'a', ..."),
        (2, "['first', ..., 'last']", "{a: 'first', ..., e: 'last'}", "'a', ..., 'e'"),
        (
            3,
            "['first', 'second', ..., 'last']",
            "{a: 'first', b: 'second', ..., e: 'last'}",
            "'a', 'b', ..., 'e'",
        ),
        (
            5,
            "['first', 'second', 'third', 'fourth', 'last']",
            "{a: 'first', b: 'second', c: 'third', d: 'fourth', e: 'last'}",
            "'a', 'b', 'c', 'd', 'e'",
        ),
    ],
)
def test_pprint_item_limit(
    *, limit: int, sequence: str, mapping: str, set_items: str
) -> None:
    r"""Use the same item budget for sequences, mappings, and sets."""
    data = ["first", "second", "third", "fourth", "last"]
    entries = dict(zip("abcde", data, strict=True))
    assert repr_object(data, maxitems=limit, linebreaks=False) == sequence
    assert repr_object(entries, maxitems=limit, linebreaks=False) == mapping
    actual = repr_object(entries.keys(), maxitems=limit, linebreaks=False)
    assert actual == f"dict_keys([{set_items}])"


def test_pprint_item_limit_multiline() -> None:
    r"""Treat the ellipsis as a single rendered entry in multiline output."""
    assert repr_object([], maxitems=0, linebreaks=True) == "[]"
    assert repr_object([1], maxitems=0, linebreaks=True, padding=2) == "[\n  ...,\n]"
    assert repr_object([list(range(5))], padding=2) == "[\n  [0, 1, 2, 3, 4],\n]"


def test_pprint_recursive_layout() -> None:
    r"""Apply explicit layout options at each expanded level."""
    data = [[0, 1, 2, 3]]
    actual = repr_object(data, recursive=2, linebreaks=False, maxitems=2)
    assert actual == "[[0, ..., 3]]"
    assert repr_object(data, maxitems=2, padding=2) == "[\n  [0, ..., 3],\n]"
    actual = repr_object([[0, 1]], linebreaks=True, padding=2)
    assert actual == "[\n  [\n    0,\n    1,\n  ],\n]"


def test_pprint_recursive_layout_across_containers() -> None:
    r"""Forward layout options when the nested container types differ."""
    data = {"key": {(0, 1, 2, 3)}}
    actual = repr_object(data, recursive=2, linebreaks=False, maxitems=2)
    assert actual == "{key: {(0, ..., 3)}}"


def test_pprint_recursive_layout_defaults() -> None:
    r"""Choose defaults independently for multiline and inline levels."""
    assert repr_object([list(range(6))], padding=2) == "[\n  [0, 1, 2, ..., 4, 5],\n]"


def test_pprint_negative_item_limit() -> None:
    r"""Reject negative item budgets."""
    with pytest.raises(ValueError, match="maxitems must be nonnegative"):
        repr_object([1], maxitems=-1)


DICT_TYPE = pa.dictionary(pa.int32(), pa.string())
TABLE_DATA = {"name": ["foo", "bar"], "value": [0.2, 0.3], "ID": [1, 2]}
ARROW_TABLE = pa.table(TABLE_DATA)


@pytest.mark.parametrize(
    ("obj", "expected"),
    [
        (np.array(1.25)                              , "ndarray(1.25)"                      ),
        (torch.tensor(1.25)                          , "Tensor(1.25)"                       ),
        (np.array([])                                , "ndarray<0>"                         ),
        (np.array([[]])                              , "ndarray<1,0>"                       ),
        (np.empty((0, 0))                            , "ndarray<0,0>"                       ),
        (np.array([1.25])                            , "ndarray<1>(1.25)"                   ),
        (np.array([[1.25]])                          , "ndarray<1,1>(1.25)"                 ),
        (np.array([1, 2, 3])                         , "ndarray<3>[int64]"                  ),
        (np.array([[1.4, 2.3], [3.2, 4.1]])          , "ndarray<2,2>[float64]"              ),
        (torch.tensor([1, 2, 3])                     , "Tensor<3>[int64]"                   ),
        (torch.tensor([[1.4, 2.3], [3.2, 4.1]])      , "Tensor<2,2>[float32]"               ),
        (pd.Series([1, 2, 3])                        , "Series<3>[int64]"                   ),
        (pd.Series([1, 2, 3], dtype="int32[pyarrow]"), "Series<3>[int32]"                   ),
        (pa.array([1, 2, 3], type=pa.int16())        , "Int16Array<3>[int16]"               ),
        (pl.Series([1, 2, 3])                        , "Series<3>[Int64]"                   ),
        (pl.Series(["foo", "bar"])                   , "Series<2>[String]"                  ),
        (pa.array(["foo", "bar"], type=DICT_TYPE)    , "DictionaryArray<2>[dict[int32,string]]"),
    ],
)  # fmt: skip
def test_pprint_array(obj: SupportsArray, expected: str) -> None:
    r"""Test pprint_array."""
    result = _repr_array(obj)
    expected = expected.replace("\t", INDENTATION)
    assert result == expected


def test_pprint_singleton_meta_tensor() -> None:
    r"""Use the dtype when the tensor's only value is unavailable."""
    tensor = torch.empty(1, device="meta", dtype=torch.float32)
    assert repr_object(tensor) == "Tensor<1>[float32]"


@pytest.mark.parametrize(
    ("values", "expected"),
    [([1], "ArrayLike<1>(1)"), ([1, 2], "ArrayLike<2>[int64]")],
)
def test_pprint_array_reuses_conversion(values: Sequence[int], expected: str) -> None:
    r"""Read shape and either value or dtype from one conversion."""

    class ArrayLike:
        r"""An array provider exposing no native metadata."""

        conversions = 0

        def __array__(self) -> NDArray[np.int64]:
            self.conversions += 1
            return np.array(values, dtype=np.int64)

    obj = ArrayLike()
    assert repr_object(obj) == expected
    assert obj.conversions == 1


@pytest.mark.parametrize(
    ("obj", "expected"),
    [
        (pd.DataFrame(TABLE_DATA), "DataFrame<2,3>[str, float64, int64]"),
        (pl.DataFrame(TABLE_DATA), "DataFrame<2,3>[String, Float64, Int64]"),
        (pl.LazyFrame(TABLE_DATA), "LazyFrame<*,3>[String, Float64, Int64]"),
        (ARROW_TABLE, "Table<2,3>[STRING8, FLOAT64, INT64]"),
        (
            SimpleNamespace(__dataframe__=ARROW_TABLE.__dataframe__),
            "SimpleNamespace<*,3>[STRING8, FLOAT64, INT64]",
        ),
        (
            SimpleNamespace(dtypes=pd.DataFrame(TABLE_DATA).dtypes),
            "SimpleNamespace<*,3>[str, float64, int64]",
        ),
        (pa.table({"value": [1]}), "Table<1,1>[INT64]"),
    ],
)
def test_pprint_table(obj: SupportsDataFrame | HasDTypes, expected: str) -> None:
    r"""Format the same data across the supported table interfaces."""
    assert Identifier.get(obj) is Identifier.TABLE
    assert _repr_table(obj) == expected
    assert repr_object(obj) == expected


def test_pprint_table_row_count_from_length() -> None:
    r"""Use the table length as the row count when there is no shape."""

    class SizedTable:
        r"""A table exposing column dtypes and a row count."""

        dtypes = ("int64", "float64")

        def __len__(self) -> int:
            return 3

    assert repr_object(SizedTable()) == "SizedTable<3,2>[int64, float64]"


def test_pprint_table_dtype_limit() -> None:
    r"""Give the head the extra label when a table's dtype budget is odd."""
    table = SimpleNamespace(dtypes=["int8", "int16", "int32", "int64", "float64"])
    actual = repr_object(table, maxitems=3)
    assert actual == "SimpleNamespace<*,5>[int8, int16, ..., float64]"


def test_pprint_lazy_frame_identifier() -> None:
    r"""Display a custom identifier for a lazy frame."""
    frame = pl.LazyFrame(TABLE_DATA)
    actual = repr_object(frame, identifier="sample")
    assert actual == "LazyFrame<sample>[String, Float64, Int64]"


@pytest.mark.parametrize(
    ("obj", "expected_compact", "expected_object"),
    [
        (np.True_, "True", "bool(True)"),
        (np.False_, "False", "bool(False)"),
        (np.int64(1), "1", "int64(1)"),
        (np.float32(1.25), "1.25", "float32(1.25)"),
        (np.complex64(1 + 2j), "(1+2j)", "complex64((1+2j))"),
    ],
)
def test_pprint_numpy_scalar(
    obj: np.generic, expected_compact: str, expected_object: str
) -> None:
    r"""Check compact and full representations of NumPy scalars."""
    assert repr_compact(obj) == expected_compact
    assert repr_object(obj) == expected_object


@pytest.mark.parametrize(
    "obj",
    [
        pd.Timestamp("2024-01-01 00:00:00.123456789"),
        pd.Timestamp("2024-01-01 00:00:00.123456789", tz="UTC"),
        pd.Timedelta("123456789ns"),
    ],
)
def test_pprint_datetime_subclass(obj: object) -> None:
    r"""Preserve precision and timezone information through the native repr."""
    assert repr_object(obj) == repr(obj)
    assert repr_compact(obj) == repr(obj)


@pytest.mark.parametrize(
    ("obj", "expected"),
    [
        (pd.NA, "NAType()"),  # unfortunate.
        (pd.NaT, "NaT"),
    ],
)
def test_pprint_pandas_missing(obj: object, expected: str) -> None:
    r"""Check both representations of pandas missing values."""
    assert repr_object(obj) == expected
    assert repr_compact(obj) == expected
