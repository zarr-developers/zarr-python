"""Repairs for Zarr v2 and v3 metadata that a known writer bug made invalid.

The readers are strict. A document the spec does not allow has problems, whoever
wrote it. Some writers have written documents the spec does not allow but whose
intended meaning is clear. Repair is a separate step that runs before a strict read.
A caller requests it by name:

- `read_repaired_node_metadata_v3` instead of `read_node_metadata_v3`.
- `read_repaired_node_metadata_v2` instead of `read_node_metadata_v2`.
- `read_repaired_consolidated_metadata_v2` instead of
  `read_consolidated_metadata_v2`.

Zarr v3 consolidated metadata is a member of a group document.
`repair_node_metadata_v3` repairs it with the group.

The set of repairs is closed, and each repair targets one writer bug (`RepairKind`).
A `TypedDict` describes the shape of the JSON the buggy writer produced. A repair
applies only to a document that matches its `TypedDict`, and turns it into correct
JSON. Anything else is left as it is, and the strict read reports it. Examples are a
missing `data_type` and a chunk length of 0 along a dimension that is not empty.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypeAlias, TypedDict, cast

from annotated_types import Ge

from zarr_metadata._common import (
    JSONValue,
)
from zarr_metadata._json import (
    JSON_DEPTH,
    is_json_object,
    is_list_or_tuple,
    is_object,
)
from zarr_metadata._sentinel import UNSET
from zarr_metadata._typed_json import Loc, check
from zarr_metadata.definition._context import require_context
from zarr_metadata.definition._definition import (
    ResolvedDeclaration,
    fill_value_problems,
    named_fill_value,
    resolve,
)
from zarr_metadata.model._group_v2 import (
    ZarrV2ConsolidatedMetadataReading,
    ZarrV2NodeMetadataReading,
    read_consolidated_metadata_v2,
    read_node_metadata_v2,
)
from zarr_metadata.model._group_v3 import ZarrV3NodeMetadataReading, read_node_metadata_v3
from zarr_metadata.v2._context import ZarrV2Context
from zarr_metadata.v2._definition import ZarrV2DataTypeDefinition
from zarr_metadata.v2.array import ZARR_V2_ARRAY_METADATA_STORE_KEY
from zarr_metadata.v2.definition import CORE_V2_CONTEXT
from zarr_metadata.v2.group import ZARR_V2_GROUP_METADATA_STORE_KEY
from zarr_metadata.v3._context import ZarrV3Context
from zarr_metadata.v3._core import CORE_AND_EXTENSIONS_CONTEXT
from zarr_metadata.v3._definition import DataTypeDefinition
from zarr_metadata.v3.consolidated import ZARR_V3_CONSOLIDATED_METADATA_KEY

RepairKind: TypeAlias = Literal[
    "zero_chunk_length",
    "null_consolidated_metadata",
    "consolidated_metadata_in_zgroup_entry",
    "non_finite_fill_value",
]
"""The name of the writer bug a repair undoes.

- `zero_chunk_length`: a v3 `regular` chunk grid has a chunk length of 0 along a
  dimension of length 0. The repair writes 1.
- `null_consolidated_metadata`: a v3 group document has
  `"consolidated_metadata": null`. The repair removes the member.
- `consolidated_metadata_in_zgroup_entry`: a `.zgroup` entry below the root of a v2
  `.zmetadata` has a `consolidated_metadata` member. The repair removes the member.
- `non_finite_fill_value`: a fill value holds a bare `NaN`, `Infinity` or
  `-Infinity`. The repair writes the string its data type names the number by.
"""


@dataclass(frozen=True, slots=True)
class Repair:
    """One change a repair made to a document."""

    loc: Loc
    """The location of the value that changed, or of the member that was removed."""
    kind: RepairKind
    """The writer bug the change undoes."""
    message: str
    """A description of what was written and what it was changed to.

    The message names the writer whose bug the repair undoes.
    """


_Length = Annotated[int, Ge(0)]


class ZarrV3ZeroChunkRegularGridConfigurationJSON(TypedDict):
    """The configuration of a `regular` chunk grid whose chunk lengths may be 0.

    zarr-python 3.0 and 3.1 wrote such a configuration.
    """

    chunk_shape: tuple[_Length, ...]


class ZarrV3ZeroChunkRegularGridJSON(TypedDict):
    """A `regular` chunk grid declaration whose chunk lengths may be 0."""

    name: Literal["regular"]
    configuration: ZarrV3ZeroChunkRegularGridConfigurationJSON


class ZarrV3ZeroChunkArrayMetadataJSON(TypedDict):
    """The members of a v3 array that the `zero_chunk_length` repair reads.

    zarr-python 3.0 and 3.1 wrote a chunk length of 0 along a dimension of length 0.
    The regular grid refuses it: "Chunk sizes must be greater than zero". A chunk
    along an empty dimension holds nothing at any length. The repair writes 1 there.
    zarr-python writes 1 since
    https://github.com/zarr-developers/zarr-python/pull/4328.
    """

    node_type: Literal["array"]
    shape: tuple[_Length, ...]
    chunk_grid: ZarrV3ZeroChunkRegularGridJSON


class ZarrV3NullConsolidatedGroupMetadataJSON(TypedDict):
    """The members of a v3 group that the `null_consolidated_metadata` repair reads.

    zarr-python 3.0 and 3.1 wrote `"consolidated_metadata": null` on a group they
    had not consolidated. The convention requires the member to be an object or
    absent. The repair removes the member.
    """

    node_type: Literal["group"]
    consolidated_metadata: None


class ZarrV3NonFiniteFillValueArrayMetadataJSON(TypedDict):
    """The members of a v3 array that the `non_finite_fill_value` repair reads.

    zarr-python 3.0.0 to 3.0.6 wrote the fill value of a float64 array as a bare
    `NaN`, `Infinity` or `-Infinity`. They did so only in the documents a group's
    consolidated metadata lists. The spec writes these values as the strings
    `"NaN"`, `"Infinity"` and `"-Infinity"`.

    The repair asks the data type, read in the context, to write each number it
    names by that name (`named_fill_value`). A float's fill value and each component
    of a complex one are written by name.
    """

    node_type: Literal["array"]
    data_type: JSONValue


def repair_node_metadata_v3(
    value: object, *, context: ZarrV3Context = CORE_AND_EXTENSIONS_CONTEXT
) -> tuple[object, tuple[Repair, ...]]:
    """Undo each known writer bug in a Zarr v3 `zarr.json` document.

    The repairs are:

    - `zero_chunk_length`: a `regular` chunk grid's chunk length of 0 along a
      dimension of length 0 is written as 1.
    - `null_consolidated_metadata`: a group's `"consolidated_metadata": null` is
      removed.
    - `non_finite_fill_value`: a bare `NaN`, `Infinity` or `-Infinity` in an array's
      fill value is written as the string its data type names it by. This repair
      applies only to the documents that consolidated metadata lists, not to
      `value` itself. The affected writers wrote a node's own `zarr.json`
      correctly.

    Each document that consolidated metadata lists is repaired too. A group model
    does not read those documents. `ZarrV3ConsolidatedMetadata` reads them from the
    repaired group's `consolidated_metadata` member. Content that no repair applies
    to is left as it is.

    Parameters
    ----------
    value : object
        The decoded `zarr.json`. It is not modified. A value that is not a JSON
        object is returned unchanged.
    context : ZarrV3Context, optional
        The context the fill value repair reads a data type in. Defaults to
        `CORE_AND_EXTENSIONS_CONTEXT`.

    Returns
    -------
    tuple of (object, tuple of Repair)
        The repaired document and the changes made. A repaired document is a new
        object that shares its unchanged parts with `value`. When nothing is
        repaired, the result is `value` itself and `()`.

    Raises
    ------
    TypeError
        If `context` is not a `ZarrV3Context`.

    Notes
    -----
    The fill value repair runs the data type's definition. It reads the data type
    in `context` and checks the fill value against it.
    `read_consolidated_metadata_v3` does the same, and an error in an extension's
    code is raised here as that read raises it. This happens only for a fill value
    that is a non-finite number, an array or an object, because no other fill value
    is repaired.

    No read runs the data type's `fill_value_named`. The repair runs it only when
    that check refuses the fill value.
    """
    require_context(context, ZarrV3Context)
    return _repaired(value, (), context)


def _repaired(value: object, at: Loc, context: ZarrV3Context) -> tuple[object, tuple[Repair, ...]]:
    if not is_json_object(value) or len(at) >= JSON_DEPTH:
        # Not a document, or nested deeper than a reader walks. The strict
        # read reports both.
        return value, ()
    original = value
    repairs: list[Repair] = []
    document = _zero_chunk_length(original, at, repairs)
    if len(at) != 0:
        # The writer bug is in the documents a listing holds only. Those
        # versions wrote a node's own `zarr.json` correctly.
        document = _non_finite_fill_value_v3(document, at, repairs, context)
    document = _null_consolidated_metadata(document, at, repairs)
    document = _consolidated(document, at, repairs, context)
    return (original if len(repairs) == 0 else dict(document)), tuple(repairs)


def _non_finite_fill_value_v3(
    document: Mapping[str, object], at: Loc, repairs: list[Repair], context: ZarrV3Context
) -> Mapping[str, object]:
    """Return `document` with each number its data type names written by name.

    Only numbers in the fill value change.
    """
    array, problems = check(
        _members(document, ("node_type", "data_type")), ZarrV3NonFiniteFillValueArrayMetadataJSON
    )
    if array is None or len(problems) != 0 or not _may_be_written_by_name(document):
        return document
    data_type, _ = resolve(array["data_type"], DataTypeDefinition, context)
    return _named(document, data_type, at, repairs)


def _members(document: Mapping[str, object], keys: tuple[str, ...]) -> dict[str, object]:
    """Return the members of `document` named in `keys`.

    A repair checks these members alone, and the rest of the document is not walked.
    """
    return {key: document[key] for key in keys if key in document}


def _inner_chunk_shape(document: Mapping[str, object]) -> tuple[int, ...] | None:
    """Return the inner chunk shape of a `sharding_indexed` codec, `()` if none, or None if invalid."""
    codecs = document.get("codecs")
    if not isinstance(codecs, (list, tuple)):
        return ()
    for codec in cast("list[object] | tuple[object, ...]", codecs):
        if not is_object(codec) or codec.get("name") != "sharding_indexed":
            continue
        configuration = codec.get("configuration")
        if not is_object(configuration):
            return None
        inner = configuration.get("chunk_shape")
        if not isinstance(inner, (list, tuple)):
            return None
        sizes: list[int] = []
        for size in cast("list[object] | tuple[object, ...]", inner):
            if not isinstance(size, int) or isinstance(size, bool) or size < 1:
                return None
            sizes.append(size)
        return tuple(sizes)
    return ()


def _zero_chunk_length(
    document: Mapping[str, object], at: Loc, repairs: list[Repair]
) -> Mapping[str, object]:
    array, problems = check(
        _members(document, ("node_type", "shape", "chunk_grid")), ZarrV3ZeroChunkArrayMetadataJSON
    )
    if array is None or len(problems) != 0:
        return document
    shape = array["shape"]
    chunk_shape = array["chunk_grid"]["configuration"]["chunk_shape"]
    zeros = [axis for axis, length in enumerate(chunk_shape) if length == 0]
    if len(zeros) == 0 or len(chunk_shape) != len(shape) or any(shape[a] != 0 for a in zeros):
        # Nothing to repair, or a 0 that is not a known writer bug. The
        # strict read reports the latter.
        return document
    units = _inner_chunk_shape(document)
    if units is None or (len(units) != 0 and len(units) != len(shape)):
        return document
    axis_units = units if len(units) != 0 else (1,) * len(shape)
    repairs.extend(
        Repair(
            (*at, "chunk_grid", "configuration", "chunk_shape", axis),
            "zero_chunk_length",
            "a regular grid's chunk length of 0 along a dimension of length 0, as zarr-python "
            f"3.0 and 3.1 wrote it, written as {axis_units[axis]}",
        )
        for axis in zeros
    )
    grid = cast("Mapping[str, object]", document["chunk_grid"])
    configuration = cast("Mapping[str, object]", grid["configuration"])
    repaired = tuple(
        axis_units[axis] if length == 0 else length for axis, length in enumerate(chunk_shape)
    )
    return {
        **document,
        "chunk_grid": {**grid, "configuration": {**configuration, "chunk_shape": repaired}},
    }


def _null_consolidated_metadata(
    document: Mapping[str, object], at: Loc, repairs: list[Repair]
) -> Mapping[str, object]:
    group, problems = check(
        _members(document, ("node_type", ZARR_V3_CONSOLIDATED_METADATA_KEY)),
        ZarrV3NullConsolidatedGroupMetadataJSON,
    )
    if group is None or len(problems) != 0:
        return document
    repairs.append(
        Repair(
            (*at, ZARR_V3_CONSOLIDATED_METADATA_KEY),
            "null_consolidated_metadata",
            "a consolidated_metadata of null, as zarr-python 3.0 and 3.1 wrote it, removed",
        )
    )
    return {key: item for key, item in document.items() if key != ZARR_V3_CONSOLIDATED_METADATA_KEY}


def _consolidated(
    document: Mapping[str, object], at: Loc, repairs: list[Repair], context: ZarrV3Context
) -> Mapping[str, object]:
    """Return `document` with each document in its consolidated metadata repaired.

    A document without consolidated metadata is returned as it is.
    """
    member = document.get(ZARR_V3_CONSOLIDATED_METADATA_KEY)
    if not is_object(member):
        return document
    envelope = member
    entries = envelope.get("metadata")
    if not is_object(entries):
        return document
    held: dict[object, object] = {}
    found = len(repairs)
    for key, entry in entries.items():
        if isinstance(key, str):
            entry, inside = _repaired(
                entry, (*at, ZARR_V3_CONSOLIDATED_METADATA_KEY, "metadata", key), context
            )
            repairs.extend(inside)
        held[key] = entry
    if len(repairs) == found:
        return document
    return {**document, ZARR_V3_CONSOLIDATED_METADATA_KEY: {**envelope, "metadata": held}}


@dataclass(frozen=True, slots=True)
class ZarrV3RepairedNodeMetadataReading:
    """A v3 `zarr.json` document read after its known writer bugs were undone."""

    reading: ZarrV3NodeMetadataReading
    """The reading of the repaired document, from `read_node_metadata_v3`.

    Its problems are those of the repaired document. Its model is present when
    there are no problems.
    """
    repairs: tuple[Repair, ...]
    """The changes that produced the document that was read."""


def read_repaired_node_metadata_v3(
    value: object, *, context: ZarrV3Context = CORE_AND_EXTENSIONS_CONTEXT
) -> ZarrV3RepairedNodeMetadataReading:
    """Read a Zarr v3 `zarr.json` document after undoing each known writer bug in it.

    `repair_node_metadata_v3` repairs `value`, and `read_node_metadata_v3` reads the
    result. Use this function to read stores that other writers made. Content that
    no repair applies to is read and reported as `read_node_metadata_v3` reports it.

    Parameters
    ----------
    value : object
        The decoded `zarr.json`.
    context : ZarrV3Context, optional
        The context to repair and read in. Defaults to
        `CORE_AND_EXTENSIONS_CONTEXT`.

    Returns
    -------
    ZarrV3RepairedNodeMetadataReading
        The strict reading of the repaired document, and the repairs.

    Raises
    ------
    TypeError
        If `context` is not a `ZarrV3Context`.
    """
    require_context(context, ZarrV3Context)
    repaired, repairs = repair_node_metadata_v3(value, context=context)
    return ZarrV3RepairedNodeMetadataReading(
        read_node_metadata_v3(repaired, context=context), repairs
    )


class ZarrV2ZGroupWithConsolidatedMetadataJSON(TypedDict):
    """A `.zgroup` entry of a `.zmetadata` that has a `consolidated_metadata` member.

    zarr-python 3.x writes the member into each `.zgroup` entry below the root. A
    Zarr v2 group document does not allow it.
    """

    zarr_format: Literal[2]
    consolidated_metadata: Mapping[str, JSONValue] | None


def repair_consolidated_metadata_v2(
    value: object, *, context: ZarrV2Context = CORE_V2_CONTEXT
) -> tuple[object, tuple[Repair, ...]]:
    """Undo each known writer bug in a Zarr v2 `.zmetadata` document.

    The repairs are:

    - `consolidated_metadata_in_zgroup_entry`: zarr-python 3.x writes a
      `consolidated_metadata` member into each `.zgroup` entry below the root. The
      member is removed when it is an object and the entry has `"zarr_format": 2`.
      The root's entry is left alone, since no writer puts the member there.
    - `non_finite_fill_value`: each `.zarray` entry is repaired as
      `repair_node_metadata_v2` repairs a `.zarray`.

    Content that no repair applies to is left as it is.

    Parameters
    ----------
    value : object
        The decoded `.zmetadata`. It is not modified. A value that is not a JSON
        object, or whose `metadata` member is not an object, is returned unchanged.
    context : ZarrV2Context, optional
        The context each dtype is read in. Defaults to `CORE_V2_CONTEXT`.

    Returns
    -------
    tuple of (object, tuple of Repair)
        The repaired document and the changes made. A repaired document is a new
        object. When nothing is repaired, the result is `value` itself and `()`.

    Raises
    ------
    TypeError
        If `context` is not a `ZarrV2Context`.
    """
    require_context(context, ZarrV2Context)
    if not is_json_object(value):
        return value, ()
    document = value
    entries = document.get("metadata")
    if not is_object(entries):
        return value, ()
    repairs: list[Repair] = []
    held: dict[object, object] = {}
    for key, entry in entries.items():
        if isinstance(key, str):
            path, _, name = key.rpartition("/")
            # Below the root only: no writer puts the member in the root's .zgroup.
            if name == ZARR_V2_GROUP_METADATA_STORE_KEY and path.strip("/") != "":
                entry = _without_consolidated_metadata(entry, ("metadata", key), repairs)
            if name == ZARR_V2_ARRAY_METADATA_STORE_KEY:
                entry = _repaired_zarray(entry, ("metadata", key), repairs, context)
        held[key] = entry
    if len(repairs) == 0:
        return value, ()
    return {**document, "metadata": held}, tuple(repairs)


def _without_consolidated_metadata(entry: object, at: Loc, repairs: list[Repair]) -> object:
    """Return `entry`, a `.zgroup` entry, without its `consolidated_metadata` member.

    An entry that does not match `ZarrV2ZGroupWithConsolidatedMetadataJSON` is
    returned as it is.
    """
    if not is_json_object(entry):
        return entry
    group = entry
    shaped, problems = check(
        _members(group, ("zarr_format", ZARR_V3_CONSOLIDATED_METADATA_KEY)),
        ZarrV2ZGroupWithConsolidatedMetadataJSON,
    )
    if shaped is None or len(problems) != 0:
        return entry
    repairs.append(
        Repair(
            (*at, ZARR_V3_CONSOLIDATED_METADATA_KEY),
            "consolidated_metadata_in_zgroup_entry",
            "a consolidated_metadata, as zarr-python 3.x writes into a .zgroup entry of a "
            ".zmetadata, removed",
        )
    )
    kept: dict[str, object] = {
        key: item for key, item in group.items() if key != ZARR_V3_CONSOLIDATED_METADATA_KEY
    }
    return kept


class ZarrV2NonFiniteFillValueArrayMetadataJSON(TypedDict):
    """The members of a `.zarray` that the v2 `non_finite_fill_value` repair reads.

    zarr-python 3.0.0 to 3.0.6 wrote a non-finite fill value of a float array as a
    bare token, `"fill_value": NaN`. They wrote each non-finite component of a
    complex fill value the same way, `[NaN, Infinity]`. Python's `json` module reads
    the tokens as floats. The v2 spec writes these values as the strings `"NaN"`,
    `"Infinity"` and `"-Infinity"`
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L178-L190).
    zarr-python writes the strings since 3.0.7.

    The repair reads the `dtype` in its context and asks it to write each number it
    names by that name (`named_fill_value`). The fill value is not a member here
    because its type depends on the dtype. The repair reads it separately.
    """

    zarr_format: Literal[2]
    dtype: JSONValue


def repair_node_metadata_v2(
    files: Mapping[str, object], *, context: ZarrV2Context = CORE_V2_CONTEXT
) -> tuple[Mapping[str, object], tuple[Repair, ...]]:
    """Undo each known writer bug in the files of a Zarr v2 node.

    Only `.zarray` is repaired, by the `non_finite_fill_value` repair. zarr-python
    3.0.0 to 3.0.6 wrote a non-finite fill value as a bare token such as `NaN`.
    Python's `json` module reads the token as a float. The repair asks the dtype to
    write each number it names by that name. A float's `NaN` becomes `"NaN"`, the
    string the v2 spec uses. Each component of a complex fill value is written the
    same way. A fill value the dtype accepts is left alone. Content that no repair
    applies to is left as it is.

    Parameters
    ----------
    files : Mapping of str to object
        The node's files. See `read_node_metadata_v2`. The mapping is not modified.
        Without a `.zarray`, it is returned unchanged.
    context : ZarrV2Context, optional
        The context the dtype is read in. Defaults to `CORE_V2_CONTEXT`.

    Returns
    -------
    tuple of (Mapping of str to object, tuple of Repair)
        The repaired files and the changes made. Each change is located in
        `files`, under the name of its file. When nothing is repaired, the result
        is `files` itself and `()`.

    Raises
    ------
    TypeError
        If `context` is not a `ZarrV2Context`.

    Notes
    -----
    The repair runs the dtype's definition. It reads the dtype in `context` and
    checks the fill value against it. The strict read does the same, and an error
    in an extension's code is raised here as that read raises it. This happens only
    for a fill value that is a non-finite number, an array or an object, because no
    other fill value is repaired.

    No read runs the dtype's `fill_value_named`. The repair runs it only when
    that check refuses the fill value.
    """
    require_context(context, ZarrV2Context)
    if ZARR_V2_ARRAY_METADATA_STORE_KEY not in files:
        return files, ()
    repairs: list[Repair] = []
    zarray = _repaired_zarray(
        files[ZARR_V2_ARRAY_METADATA_STORE_KEY],
        (ZARR_V2_ARRAY_METADATA_STORE_KEY,),
        repairs,
        context,
    )
    if len(repairs) == 0:
        return files, ()
    return {**files, ZARR_V2_ARRAY_METADATA_STORE_KEY: zarray}, tuple(repairs)


def _repaired_zarray(
    entry: object, at: Loc, repairs: list[Repair], context: ZarrV2Context
) -> object:
    """Return `entry`, a `.zarray` document, with each known writer bug in it undone."""
    if not is_json_object(entry):
        return entry
    return _non_finite_fill_value(entry, at, repairs, context)


def _non_finite_fill_value(
    document: Mapping[str, object], at: Loc, repairs: list[Repair], context: ZarrV2Context
) -> Mapping[str, object]:
    """Return `document` with each number its dtype names written by name.

    Only numbers in the fill value change.
    """
    array, problems = check(
        _members(document, ("zarr_format", "dtype")), ZarrV2NonFiniteFillValueArrayMetadataJSON
    )
    if array is None or len(problems) != 0 or not _may_be_written_by_name(document):
        return document
    data_type, _ = resolve(array["dtype"], ZarrV2DataTypeDefinition, context)
    return _named(document, data_type, at, repairs)


def _may_be_written_by_name(document: Mapping[str, object]) -> bool:
    """Return whether a repair could change the fill value of `document`.

    `document` is an array document of either format. A repair could change a fill
    value that is a non-finite number, a list, a tuple or an object. Only these are
    ever changed (`_written_by_name`), and no data type is resolved for any other
    fill value. A list, a tuple or an object is not looked into here. The data
    type's rules read it.
    """
    if "fill_value" not in document:
        return False
    fill_value = document["fill_value"]
    return (
        (isinstance(fill_value, float) and not math.isfinite(fill_value))
        or is_list_or_tuple(fill_value)
        or is_object(fill_value)
    )


def _named(
    document: Mapping[str, object],
    data_type: ResolvedDeclaration[Any],
    at: Loc,
    repairs: list[Repair],
) -> Mapping[str, object]:
    """Return `document` with each non-finite number in its fill value written by name.

    The fill value changes only when the data type's rules refuse it. Each
    non-finite number is then written as the data type names it
    (`named_fill_value`). Nothing else changes.

    Parameters
    ----------
    document : Mapping of str to object
        An array document of either format that has a fill value.
    data_type : ResolvedDeclaration
        The data type declaration of `document`.
    at : Loc
        The location of `document`.
    repairs : list of Repair
        The list each change is added to, located under `at`.

    Returns
    -------
    Mapping of str to object
        The repaired document, or `document` itself when nothing changes.
    """
    fill_value = document["fill_value"]
    if len(fill_value_problems(data_type, fill_value, (*at, "fill_value"))) == 0:
        # A fill value the strict read accepts is left alone, and the data
        # type's `fill_value_named`, which the strict read never runs, is not run.
        return document
    named = named_fill_value(data_type, fill_value)
    if named is UNSET:
        return document
    found: list[Repair] = []
    written = _written_by_name(fill_value, named, (*at, "fill_value"), found)
    if len(found) == 0:
        return document
    repairs.extend(found)
    return {**document, "fill_value": written}


def _written_by_name(before: object, after: object, loc: Loc, found: list[Repair]) -> object:
    """Return `before` with each non-finite number written as the string `after` holds.

    A number changes only when `after` holds a string at the same place. Everything
    else is kept as `before` holds it.

    Parameters
    ----------
    before : object
        A fill value, or part of one.
    after : object
        The same part with its non-finite numbers written by name.
    loc : Loc
        The location of `before`.
    found : list of Repair
        The list each number written is added to.

    Returns
    -------
    object
        The rewritten value, or `before` itself when nothing in it changes.
    """
    if isinstance(before, float) and not math.isfinite(before):
        if not isinstance(after, str):
            return before
        found.append(
            Repair(
                loc,
                "non_finite_fill_value",
                f"{json.dumps(before)} as a bare token in a fill value, as zarr-python 3.0.0 to "
                f'3.0.6 wrote it, written as "{after}"',
            )
        )
        return after
    count = len(found)
    if is_list_or_tuple(before) and is_list_or_tuple(after) and len(before) == len(after):
        items = tuple(
            _written_by_name(old, new, (*loc, index), found)
            for index, (old, new) in enumerate(zip(before, after, strict=True))
        )
        return before if len(found) == count else items
    if is_object(before) and is_object(after):
        fields = {
            key: (
                _written_by_name(old, after[key], (*loc, key), found)
                if isinstance(key, str) and key in after
                else old
            )
            for key, old in before.items()
        }
        return before if len(found) == count else fields
    return before


@dataclass(frozen=True, slots=True)
class ZarrV2RepairedNodeMetadataReading:
    """The files of a v2 node read after their known writer bugs were undone."""

    reading: ZarrV2NodeMetadataReading
    """The reading of the repaired files, from `read_node_metadata_v2`.

    Its problems are those of the repaired files. Its model is present when there
    are no problems.
    """
    repairs: tuple[Repair, ...]
    """The changes that produced the files that were read."""


def read_repaired_node_metadata_v2(
    files: Mapping[str, object], *, context: ZarrV2Context = CORE_V2_CONTEXT
) -> ZarrV2RepairedNodeMetadataReading:
    """Read the files of a Zarr v2 node after undoing each known writer bug in them.

    `repair_node_metadata_v2` repairs `files`, and `read_node_metadata_v2` reads the
    result. Use this function to read stores that other writers made. Content that
    no repair applies to is read and reported as `read_node_metadata_v2` reports it.

    Parameters
    ----------
    files : Mapping of str to object
        The node's files. See `read_node_metadata_v2`.
    context : ZarrV2Context, optional
        The context to repair and read in. Defaults to `CORE_V2_CONTEXT`.

    Returns
    -------
    ZarrV2RepairedNodeMetadataReading
        The strict reading of the repaired files, and the repairs.

    Raises
    ------
    TypeError
        If `context` is not a `ZarrV2Context`.
    """
    require_context(context, ZarrV2Context)
    repaired, repairs = repair_node_metadata_v2(files, context=context)
    return ZarrV2RepairedNodeMetadataReading(
        read_node_metadata_v2(repaired, context=context), repairs
    )


@dataclass(frozen=True, slots=True)
class ZarrV2RepairedConsolidatedMetadataReading:
    """A v2 `.zmetadata` document read after its known writer bugs were undone."""

    reading: ZarrV2ConsolidatedMetadataReading
    """The reading of the repaired document, from `read_consolidated_metadata_v2`.

    Its problems are those of the repaired document. Its model is present when
    there are no problems.
    """
    repairs: tuple[Repair, ...]
    """The changes that produced the document that was read."""


def read_repaired_consolidated_metadata_v2(
    value: object, *, context: ZarrV2Context = CORE_V2_CONTEXT
) -> ZarrV2RepairedConsolidatedMetadataReading:
    """Read a Zarr v2 `.zmetadata` document after undoing each known writer bug in it.

    `repair_consolidated_metadata_v2` repairs `value`, and
    `read_consolidated_metadata_v2` reads the result. Use this function to read
    stores that other writers made. Content that no repair applies to is read and
    reported as `read_consolidated_metadata_v2` reports it.

    Zarr v3 has no counterpart. `read_repaired_node_metadata_v3` repairs a group's
    `consolidated_metadata` member with the group document.

    Parameters
    ----------
    value : object
        The decoded `.zmetadata`.
    context : ZarrV2Context, optional
        The context to repair and read in. Defaults to `CORE_V2_CONTEXT`.

    Returns
    -------
    ZarrV2RepairedConsolidatedMetadataReading
        The strict reading of the repaired document, and the repairs.

    Raises
    ------
    TypeError
        If `context` is not a `ZarrV2Context`.
    """
    require_context(context, ZarrV2Context)
    repaired, repairs = repair_consolidated_metadata_v2(value, context=context)
    return ZarrV2RepairedConsolidatedMetadataReading(
        read_consolidated_metadata_v2(repaired, context=context), repairs
    )


__all__ = [
    "Repair",
    "RepairKind",
    "ZarrV2NonFiniteFillValueArrayMetadataJSON",
    "ZarrV2RepairedConsolidatedMetadataReading",
    "ZarrV2RepairedNodeMetadataReading",
    "ZarrV2ZGroupWithConsolidatedMetadataJSON",
    "ZarrV3NonFiniteFillValueArrayMetadataJSON",
    "ZarrV3NullConsolidatedGroupMetadataJSON",
    "ZarrV3RepairedNodeMetadataReading",
    "ZarrV3ZeroChunkArrayMetadataJSON",
    "ZarrV3ZeroChunkRegularGridConfigurationJSON",
    "ZarrV3ZeroChunkRegularGridJSON",
    "read_repaired_consolidated_metadata_v2",
    "read_repaired_node_metadata_v2",
    "read_repaired_node_metadata_v3",
    "repair_consolidated_metadata_v2",
    "repair_node_metadata_v2",
    "repair_node_metadata_v3",
]
