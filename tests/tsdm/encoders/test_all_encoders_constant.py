r"""Tests for the ENCODERS module constant."""

from collections.abc import Mapping
from dataclasses import fields

import pytest

from tsdm.encoders import ENCODERS, pandas, polars, torch
from tsdm.types.dataclass import DataclassType


@pytest.mark.parametrize("name", ENCODERS)
def test_parameters_match_dataclass_fields(name: str) -> None:
    r"""Check that registered dataclass encoders declare their parameter fields."""
    cls = ENCODERS[name]
    parameter_names = set(cls.PARAMETERS)

    if issubclass(cls, DataclassType):  # type: ignore
        expected_fields = {
            f.name for f in fields(cls) if f.metadata.get("parameter", True)
        }
        assert parameter_names == expected_fields


@pytest.mark.parametrize(
    ("namespace", "registry"),
    [("pandas", pandas.ENCODERS), ("polars", polars.ENCODERS)],
)
def test_backend_registry_is_namespaced(
    namespace: str, registry: Mapping[str, type]
) -> None:
    r"""Check that backend registries use qualified keys in the root registry."""
    for name, cls in registry.items():
        assert ENCODERS[f"{namespace}.{name}"] is cls


def test_root_registry_contains_only_canonical_keys() -> None:
    r"""Check that the root registry has no unqualified backend aliases."""
    expected = {f"pandas.{name}" for name in pandas.ENCODERS}
    expected.update(f"polars.{name}" for name in polars.ENCODERS)
    expected.update(f"torch.{name}" for name in torch.ENCODERS)
    qualified = {name for name in ENCODERS if "." in name}

    assert qualified == expected
    assert not set(pandas.ENCODERS) & ENCODERS.keys()
    assert not set(polars.ENCODERS) & ENCODERS.keys()
