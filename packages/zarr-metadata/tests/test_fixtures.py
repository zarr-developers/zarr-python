"""The package reads every JSON fixture under `tests/v2` and `tests/v3` without problems.

The reader accepts a declaration it does not know, such as a misspelled name,
so those are compared with `UNCLAIMED`. A declaration in a `cases.json` is read
on its own, so rules that depend on the array around it run only on the
documents in `v3/array`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from zarr_metadata.definition import (
    UnclaimedDeclaration,
    fill_value_problems,
    resolve,
)
from zarr_metadata.definition._definition import declarations_of
from zarr_metadata.model import (
    read_array_metadata_v2,
    read_array_metadata_v3,
    read_consolidated_metadata_v2,
    read_consolidated_metadata_v3,
    read_group_metadata_v2,
    read_group_metadata_v3,
)
from zarr_metadata.v3.definition import (
    CORE_AND_EXTENSIONS_CONTEXT,
    ChunkGridDefinition,
    ChunkKeyEncodingDefinition,
    CodecDefinition,
    DataTypeDefinition,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from zarr_metadata.typed_json import JSONValue, Loc
    from zarr_metadata.v3.definition import ZarrV3Kind

TESTS = Path(__file__).parent

# The reader of the documents in each directory, one document per file.
READERS = {
    "v2/array": read_array_metadata_v2,
    "v2/consolidated": read_consolidated_metadata_v2,
    "v2/group": read_group_metadata_v2,
    "v3/array": read_array_metadata_v3,
    "v3/consolidated": read_consolidated_metadata_v3,
    "v3/group": read_group_metadata_v3,
}

# The kind of the declarations in each directory's `*/cases.json`, which maps a case name to a declaration.
KINDS = {
    "v3/chunk_grid": ChunkGridDefinition,
    "v3/chunk_key_encoding": ChunkKeyEncodingDefinition,
    "v3/codec": CodecDefinition,
}

# The declarations no definition claims, in the documents that have any.
UNCLAIMED: dict[str, list[Loc]] = {
    "v3/array/with_extra_field.json": [("my_custom_extension",)],
}

DOCUMENT_FILES = [
    path for directory in READERS for path in sorted((TESTS / directory).glob("*.json"))
]
CASE_FILES = [
    path for directory in KINDS for path in sorted((TESTS / directory).glob("*/cases.json"))
]
FILL_VALUE_FILES = sorted((TESTS / "v3/data_type").glob("*/fill_values.json"))


def _directory(path: Path) -> str:
    return path.parent.relative_to(TESTS).as_posix()


# Each case, by test id: its kind and declaration, or its data type and fill value.
DECLARATIONS = {
    f"{_directory(path)}:{name}": (KINDS[_directory(path.parent)], declaration)
    for path in CASE_FILES
    for name, declaration in json.loads(path.read_text()).items()
}
FILL_VALUES = {
    f"{_directory(path)}:{name}": (case["data_type"], case["fill_value"])
    for path in FILL_VALUE_FILES
    for name, case in json.loads(path.read_text()).items()
}


def _unclaimed(declarations: Iterable[tuple[Loc, object]]) -> list[Loc]:
    return [loc for loc, found in declarations if isinstance(found, UnclaimedDeclaration)]


def test_every_fixture_is_read() -> None:
    assert {*DOCUMENT_FILES, *CASE_FILES, *FILL_VALUE_FILES} == set(TESTS.rglob("*.json"))


@pytest.mark.parametrize(
    "path", DOCUMENT_FILES, ids=[path.relative_to(TESTS).as_posix() for path in DOCUMENT_FILES]
)
def test_document(path: Path) -> None:
    reading = READERS[_directory(path)](json.loads(path.read_text()))
    assert reading.problems == ()
    assert _unclaimed(reading.declarations()) == UNCLAIMED.get(
        path.relative_to(TESTS).as_posix(), []
    )


@pytest.mark.parametrize(("kind", "declaration"), DECLARATIONS.values(), ids=list(DECLARATIONS))
def test_declaration(kind: type[ZarrV3Kind], declaration: JSONValue) -> None:
    resolved, problems = resolve(declaration, kind, CORE_AND_EXTENSIONS_CONTEXT)
    assert problems == ()
    assert _unclaimed(declarations_of(resolved)) == []


@pytest.mark.parametrize(("data_type", "fill_value"), FILL_VALUES.values(), ids=list(FILL_VALUES))
def test_fill_value(data_type: JSONValue, fill_value: JSONValue) -> None:
    resolved, problems = resolve(data_type, DataTypeDefinition, CORE_AND_EXTENSIONS_CONTEXT)
    assert problems == ()
    assert _unclaimed(declarations_of(resolved)) == []
    assert fill_value_problems(resolved, fill_value) == ()
