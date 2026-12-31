"""Tests for repairing v2 and v3 metadata that a known writer bug made invalid, before a strict read."""

from __future__ import annotations

import copy
import dataclasses
import json
import math
from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, Any, cast

import pytest

from zarr_metadata import ValidationProblem
from zarr_metadata.definition import EmptyConfiguration
from zarr_metadata.definition._definition import no_rules
from zarr_metadata.model import (
    ZarrV2ArrayMetadata,
    ZarrV2ConsolidatedMetadata,
    ZarrV2GroupMetadata,
    ZarrV3ArrayMetadata,
    ZarrV3GroupMetadata,
    read_consolidated_metadata_v2,
    read_node_metadata_v2,
    read_node_metadata_v3,
    read_repaired_consolidated_metadata_v2,
    read_repaired_node_metadata_v2,
    read_repaired_node_metadata_v3,
    repair_consolidated_metadata_v2,
    repair_node_metadata_v2,
    repair_node_metadata_v3,
)
from zarr_metadata.problems import MetadataValidationError
from zarr_metadata.v2.data_type.scalar import FLOAT_DATA_TYPE_V2
from zarr_metadata.v2.definition import ZarrV2Context
from zarr_metadata.v3.data_type._float import float_fill_value_named
from zarr_metadata.v3.definition import (
    CORE_AND_EXTENSIONS_CONTEXT,
    DataTypeDefinition,
    ZarrV3Context,
)

if TYPE_CHECKING:
    from zarr_metadata import JSONValue

ARRAY: dict[str, Any] = dict(ZarrV3ArrayMetadata.create_default(shape=(0, 3)).to_json())
GROUP: dict[str, Any] = {"zarr_format": 3, "node_type": "group"}


def _grid(*chunk_shape: int) -> dict[str, Any]:
    return {"name": "regular", "configuration": {"chunk_shape": chunk_shape}}


def _consolidated(**metadata: object) -> dict[str, Any]:
    envelope = {"kind": "inline", "must_understand": False, "metadata": metadata}
    return {**GROUP, "consolidated_metadata": envelope}


ZERO_CHUNK = {**ARRAY, "chunk_grid": _grid(0, 3)}
NULL_CONSOLIDATED = {**GROUP, "consolidated_metadata": None}
FLOAT64: dict[str, Any] = {**ARRAY, "data_type": "float64", "fill_value": 0.0}
COMPLEX128: dict[str, Any] = {**ARRAY, "data_type": "complex128", "fill_value": (0.0, 0.0)}
NAN_INT: dict[str, Any] = {**ARRAY, "fill_value": math.nan}
NAN_FLOAT64: dict[str, Any] = {**FLOAT64, "fill_value": math.nan}


@pytest.mark.parametrize(
    ("value", "repaired", "repairs"),
    [
        (
            ZERO_CHUNK,
            {**ARRAY, "chunk_grid": _grid(1, 3)},
            [(("chunk_grid", "configuration", "chunk_shape", 0), "zero_chunk_length")],
        ),
        (
            {**ARRAY, "shape": (0, 0), "chunk_grid": _grid(0, 0)},
            {**ARRAY, "shape": (0, 0), "chunk_grid": _grid(1, 1)},
            [
                (("chunk_grid", "configuration", "chunk_shape", 0), "zero_chunk_length"),
                (("chunk_grid", "configuration", "chunk_shape", 1), "zero_chunk_length"),
            ],
        ),
        (NULL_CONSOLIDATED, GROUP, [(("consolidated_metadata",), "null_consolidated_metadata")]),
        (
            _consolidated(a=ZERO_CHUNK, b=NULL_CONSOLIDATED),
            _consolidated(a={**ARRAY, "chunk_grid": _grid(1, 3)}, b=GROUP),
            [
                (
                    ("consolidated_metadata", "metadata", "a", "chunk_grid", "configuration")
                    + ("chunk_shape", 0),
                    "zero_chunk_length",
                ),
                (
                    ("consolidated_metadata", "metadata", "b", "consolidated_metadata"),
                    "null_consolidated_metadata",
                ),
            ],
        ),
        (
            _consolidated(a={**FLOAT64, "fill_value": math.nan}),
            _consolidated(a={**FLOAT64, "fill_value": "NaN"}),
            [(("consolidated_metadata", "metadata", "a", "fill_value"), "non_finite_fill_value")],
        ),
        (
            _consolidated(a={**COMPLEX128, "fill_value": (math.inf, 0.0)}),
            _consolidated(a={**COMPLEX128, "fill_value": ("Infinity", 0.0)}),
            [
                (
                    ("consolidated_metadata", "metadata", "a", "fill_value", 0),
                    "non_finite_fill_value",
                )
            ],
        ),
        (
            _consolidated(b={**FLOAT64, "fill_value": -math.inf}),
            _consolidated(b={**FLOAT64, "fill_value": "-Infinity"}),
            [
                (
                    ("consolidated_metadata", "metadata", "b", "fill_value"),
                    "non_finite_fill_value",
                )
            ],
        ),
        (
            _consolidated(a={**COMPLEX128, "fill_value": (math.nan, -math.inf)}),
            _consolidated(a={**COMPLEX128, "fill_value": ("NaN", "-Infinity")}),
            [
                (
                    ("consolidated_metadata", "metadata", "a", "fill_value", 0),
                    "non_finite_fill_value",
                ),
                (
                    ("consolidated_metadata", "metadata", "a", "fill_value", 1),
                    "non_finite_fill_value",
                ),
            ],
        ),
        (
            _consolidated(a={**COMPLEX128, "fill_value": [math.nan, 0.0]}),
            _consolidated(a={**COMPLEX128, "fill_value": ("NaN", 0.0)}),
            [
                (
                    ("consolidated_metadata", "metadata", "a", "fill_value", 0),
                    "non_finite_fill_value",
                )
            ],
        ),
        # Not a known writer bug: left for the strict read to check.
        (ARRAY, ARRAY, []),
        (
            _consolidated(a={**FLOAT64, "fill_value": "NaN"}),
            _consolidated(a={**FLOAT64, "fill_value": "NaN"}),
            [],
        ),
        (NAN_INT, NAN_INT, []),
        (NAN_FLOAT64, NAN_FLOAT64, []),
        ({**ARRAY, "chunk_grid": _grid(3, 0)}, {**ARRAY, "chunk_grid": _grid(3, 0)}, []),
        ({**ARRAY, "chunk_grid": _grid(0)}, {**ARRAY, "chunk_grid": _grid(0)}, []),
        (
            {key: item for key, item in ZERO_CHUNK.items() if key != "data_type"},
            {key: item for key, item in ARRAY.items() if key != "data_type"}
            | {"chunk_grid": _grid(1, 3)},
            [(("chunk_grid", "configuration", "chunk_shape", 0), "zero_chunk_length")],
        ),
        ({**GROUP, "consolidated_metadata": 0}, {**GROUP, "consolidated_metadata": 0}, []),
        ([ZERO_CHUNK], [ZERO_CHUNK], []),
    ],
    ids=[
        "zero-chunk",
        "zero-chunks",
        "null-consolidated",
        "inside-consolidated",
        "non-finite-float-fill",
        "non-finite-complex-fill",
        "non-finite-fill-inside-consolidated",
        "non-finite-complex-fill-in-both-parts",
        "non-finite-complex-fill-as-a-list",
        "valid",
        "named-non-finite-fill",
        "non-finite-fill-of-an-integer-type",
        "non-finite-fill-outside-a-listing",
        "zero-chunk-on-a-full-dimension",
        "zero-chunk-of-another-rank",
        "zero-chunk-without-a-data-type",
        "consolidated-of-another-type",
        "not-a-document",
    ],
)
def test_repair_undoes_each_known_writer_bug(
    value: object, repaired: object, repairs: list[tuple[tuple[str | int, ...], str]]
) -> None:
    """Each known writer bug in a document, including in its consolidated documents, is undone, and each repair reports its location: a zero chunk length along an empty dimension, a null `consolidated_metadata`, and a float or complex fill value that zarr-python 3.0.0 to 3.0.6 wrote as a bare `NaN` or infinity in a listing. Each non-finite part of a complex fill value is its own repair, and the repaired fill value is a tuple, as a JSON array is. Those versions wrote a node's own `zarr.json` correctly, so such a fill value there is no known writer bug, nor is a fill value already written by name, such as `"NaN"`. Anything else is left unchanged for the strict read to report. The input document is not modified."""
    before = copy.deepcopy(value)
    document, made = repair_node_metadata_v3(value)
    assert document == repaired
    assert [(repair.loc, repair.kind) for repair in made] == repairs
    assert all("zarr-python 3." in repair.message for repair in made)
    assert value == before
    if len(repairs) == 0:
        assert document is value


@pytest.mark.parametrize(
    ("value", "model"),
    [
        (ZERO_CHUNK, ZarrV3ArrayMetadata.from_json({**ARRAY, "chunk_grid": _grid(1, 3)})),
        (NULL_CONSOLIDATED, ZarrV3GroupMetadata.from_json(GROUP)),
        (ARRAY, ZarrV3ArrayMetadata.from_json(ARRAY)),
    ],
    ids=["zero-chunk", "null-consolidated", "valid"],
)
def test_read_repaired_reads_what_the_strict_read_refuses(value: object, model: object) -> None:
    """A document made invalid by a writer bug is refused by `read_node_metadata_v3`. `read_repaired_node_metadata_v3` reads it, with the same result as a strict read of the repaired document. A valid document reads the same either way."""
    repaired = read_repaired_node_metadata_v3(value)
    assert repaired.reading.problems == ()
    assert repaired.reading.metadata == model
    assert (len(read_node_metadata_v3(value).problems) == 0) is (len(repaired.repairs) == 0)


def test_read_repaired_reports_what_no_repair_applies_to() -> None:
    """A problem that no repair fixes is reported the same way the strict read reports it, alongside the repairs that were made."""
    value = {key: item for key, item in ZERO_CHUNK.items() if key != "data_type"}
    repaired = read_repaired_node_metadata_v3(value)
    assert [repair.kind for repair in repaired.repairs] == ["zero_chunk_length"]
    assert [(problem.loc, problem.kind) for problem in repaired.reading.problems] == [
        (("data_type",), "missing_key")
    ]
    assert repaired.reading.metadata is None


# --- v2 ---------------------------------------------------------------------

# The `.zarray` that zarr-python 3.0.0 to 3.0.6 wrote for a `<f4` array whose fill value is NaN.
NAN_ZARRAY_BYTES = (
    b'{"shape": [2], "chunks": [2], "fill_value": NaN, "order": "C", "filters": null, '
    b'"dimension_separator": ".", "compressor": {"id": "zstd", "level": 0}, '
    b'"zarr_format": 2, "dtype": "<f4"}'
)
NAN_ZARRAY: dict[str, Any] = json.loads(NAN_ZARRAY_BYTES)
NAMED_ZARRAY: dict[str, Any] = {**NAN_ZARRAY, "fill_value": "NaN"}
COMPLEX_ZARRAY: dict[str, Any] = {**NAN_ZARRAY, "dtype": "<c8"}


def _with_fill(zarray: dict[str, Any], fill_value: object) -> dict[str, object]:
    return {".zarray": {**zarray, "fill_value": fill_value}, ".zattrs": {}}


@pytest.mark.parametrize(
    ("files", "repaired", "repairs"),
    [
        (
            _with_fill(NAN_ZARRAY, math.nan),
            _with_fill(NAN_ZARRAY, "NaN"),
            [((".zarray", "fill_value"), "non_finite_fill_value")],
        ),
        (
            _with_fill({**NAN_ZARRAY, "dtype": ">f8"}, -math.inf),
            _with_fill({**NAN_ZARRAY, "dtype": ">f8"}, "-Infinity"),
            [((".zarray", "fill_value"), "non_finite_fill_value")],
        ),
        (
            _with_fill(COMPLEX_ZARRAY, [math.nan, math.inf]),
            _with_fill(COMPLEX_ZARRAY, ("NaN", "Infinity")),
            [
                ((".zarray", "fill_value", 0), "non_finite_fill_value"),
                ((".zarray", "fill_value", 1), "non_finite_fill_value"),
            ],
        ),
        (
            _with_fill(COMPLEX_ZARRAY, [1.5, -math.inf]),
            _with_fill(COMPLEX_ZARRAY, (1.5, "-Infinity")),
            [((".zarray", "fill_value", 1), "non_finite_fill_value")],
        ),
        # Not a known writer bug: left for the strict read to check.
        (_with_fill(NAN_ZARRAY, "NaN"), _with_fill(NAN_ZARRAY, "NaN"), []),
        (_with_fill(NAN_ZARRAY, 0.5), _with_fill(NAN_ZARRAY, 0.5), []),
        (
            _with_fill({**NAN_ZARRAY, "dtype": "<i4"}, math.nan),
            _with_fill({**NAN_ZARRAY, "dtype": "<i4"}, math.nan),
            [],
        ),
        (
            _with_fill({**NAN_ZARRAY, "zarr_format": 3}, math.nan),
            _with_fill({**NAN_ZARRAY, "zarr_format": 3}, math.nan),
            [],
        ),
        (
            _with_fill(COMPLEX_ZARRAY, [math.nan]),
            _with_fill(COMPLEX_ZARRAY, [math.nan]),
            [],
        ),
        ({".zgroup": {"zarr_format": 2}}, {".zgroup": {"zarr_format": 2}}, []),
        ({".zarray": 3}, {".zarray": 3}, []),
    ],
    ids=[
        "bare-nan",
        "bare-negative-infinity",
        "complex",
        "complex-one-component",
        "named",
        "finite",
        "int-dtype",
        "not-v2",
        "complex-of-another-length",
        "group",
        "not-a-document",
    ],
)
def test_repair_v2_node_writes_a_bare_non_finite_fill_value_by_name(
    files: dict[str, object], repaired: object, repairs: list[tuple[tuple[str | int, ...], str]]
) -> None:
    """zarr-python 3.0.0 to 3.0.6 wrote a non-finite fill value of a float or complex `.zarray` as a bare token, `NaN`. Python's `json` module reads it as a float. `repair_node_metadata_v2` writes each one as the string the v2 spec uses, and reports its location. Anything else is left unchanged, and the input files are not modified."""
    before = copy.deepcopy(files)
    document, made = repair_node_metadata_v2(files)
    # `==` cannot compare NaN, which is never equal to itself, so compare the JSON text.
    assert json.dumps(document) == json.dumps(repaired)
    assert [(repair.loc, repair.kind) for repair in made] == repairs
    assert all("zarr-python 3." in repair.message for repair in made)
    assert json.dumps(files) == json.dumps(before)
    if len(repairs) == 0:
        assert document is files


def _refuses_non_finite(
    configuration: object, nested: object, value: object
) -> Iterator[ValidationProblem]:
    """Refuse each non-finite number in `value`, a number or an object of numbers, as the float types do."""
    items = list(value.items()) if isinstance(value, Mapping) else [(None, value)]
    for key, item in items:
        if isinstance(item, float) and not math.isfinite(item):
            loc = () if key is None else (key,)
            yield ValidationProblem(loc, "expected the name", "invalid_value")


ACME_HALF = DataTypeDefinition(
    name="acme.half",
    configuration=EmptyConfiguration,
    fill_value=float | str,
    fill_value_rules=_refuses_non_finite,
    fill_value_named=float_fill_value_named,
)
"""An extension data type that writes a non-finite fill value by name, as the float types do."""


def _pair_named(configuration: object, nested: object, value: Mapping[str, object]) -> JSONValue:
    """Write each non-finite entry as `"NaN"`, and also, beyond the hook's contract, a finite `1.0` as `"one"`."""
    return {
        key: "NaN"
        if isinstance(item, float) and math.isnan(item)
        else "one"
        if item == 1.0
        else cast("JSONValue", item)
        for key, item in value.items()
    }


ACME_PAIR = DataTypeDefinition(
    name="acme.pair",
    configuration=EmptyConfiguration,
    fill_value=Mapping[str, float | str],
    fill_value_rules=_refuses_non_finite,
    fill_value_named=_pair_named,
)
"""An extension data type whose fill value is an object."""

ACME_LAX = dataclasses.replace(ACME_HALF, name="acme.lax", fill_value_rules=no_rules)
"""An extension data type whose rules accept a bare `NaN`."""

STRUCT_LAX: dict[str, Any] = {
    "name": "struct",
    "configuration": {
        "fields": [
            {"name": "h", "data_type": "acme.lax"},
            {"name": "x", "data_type": "float64"},
        ]
    },
}

STRUCT_FLOAT: dict[str, Any] = {
    "name": "struct",
    "configuration": {
        "fields": [
            {"name": "a", "data_type": "int8"},
            {"name": "b", "data_type": "float32"},
        ]
    },
}


@pytest.mark.parametrize(
    ("data_type", "fill_value", "written", "at"),
    [
        ("acme.half", math.nan, "NaN", [()]),
        ("acme.half", math.inf, "Infinity", [()]),
        # Only a non-finite number changes, inside an object too.
        ("acme.pair", {"x": math.nan, "y": 1.0}, {"x": "NaN", "y": 1.0}, [("x",)]),
        (STRUCT_FLOAT, {"a": 1, "b": -math.inf}, {"a": 1, "b": "-Infinity"}, [("b",)]),
        # A field whose own type accepts a bare `NaN` keeps it.
        (STRUCT_LAX, {"h": math.nan, "x": math.nan}, {"h": math.nan, "x": "NaN"}, [("x",)]),
        # Nothing is written by name for a type nothing in the context reads.
        ("acme.unread", math.nan, math.nan, []),
    ],
    ids=[
        "extension",
        "extension-infinity",
        "object-shaped-extension",
        "struct-field",
        "struct-lax-field",
        "unread",
    ],
)
def test_repair_writes_what_the_data_type_in_its_context_names(
    data_type: JSONValue, fill_value: object, written: object, at: list[tuple[str, ...]]
) -> None:
    """The `non_finite_fill_value` repair asks the data type, read in the repair's context, how to write each non-finite number, so an extension data type and a struct's fields take part."""
    acme = CORE_AND_EXTENSIONS_CONTEXT.union(
        ZarrV3Context(data_types=[ACME_HALF, ACME_PAIR, ACME_LAX])
    )
    value = _consolidated(a={**ARRAY, "data_type": data_type, "fill_value": fill_value})
    document, made = repair_node_metadata_v3(value, context=acme)
    expected = _consolidated(a={**ARRAY, "data_type": data_type, "fill_value": written})
    assert json.dumps(document) == json.dumps(expected)
    root = ("consolidated_metadata", "metadata", "a", "fill_value")
    assert [(repair.loc, repair.kind) for repair in made] == [
        ((*root, *loc), "non_finite_fill_value") for loc in at
    ]
    assert read_repaired_node_metadata_v3(value, context=acme).repairs == made


def _named_raising(configuration: object, nested: object, value: object) -> JSONValue:
    raise ValueError("hook bug")


def test_repair_runs_no_named_spelling_for_a_fill_value_the_strict_read_accepts() -> None:
    """The strict read never runs `fill_value_named`, so the repair runs it only for a fill value the data type's rules refuse, and reads any other document as the strict read does. A data type whose rules allow a bare `NaN` keeps it."""
    raising = dataclasses.replace(ACME_HALF, fill_value_named=_named_raising)
    allowing = dataclasses.replace(raising, fill_value_rules=no_rules)
    for definition, fill_value in ((raising, 1.0), (allowing, math.nan)):
        acme = CORE_AND_EXTENSIONS_CONTEXT.union(ZarrV3Context(data_types=[definition]))
        value = _consolidated(a={**ARRAY, "data_type": "acme.half", "fill_value": fill_value})
        assert read_node_metadata_v3(value, context=acme).problems == ()
        assert read_repaired_node_metadata_v3(value, context=acme).repairs == ()


def _rules_raising(configuration: object, nested: object, value: object) -> Iterator[Any]:
    raise ValueError("rules bug")


def _configuration_rules_raising(configuration: object, nested: object) -> Iterator[Any]:
    raise ValueError("configuration rules bug")


@pytest.mark.parametrize(
    "members",
    [
        {"fill_value": "x"},
        {"fill_value": 1},
        {"fill_value": 1.0},
        {"fill_value": None},
        {"fill_value": True},
        {},
    ],
    ids=["a-string", "an-integer", "a-finite-float", "null", "a-boolean", "no-fill-value"],
)
def test_repair_reads_no_data_type_for_a_fill_value_it_cannot_change(
    members: dict[str, object],
) -> None:
    """A repair changes only a fill value that is a non-finite number, a list or an object. An array with any other fill value, or with none, is left alone, and its data type is not read: a data type whose configuration rules raise is not reached, in either format."""
    raising = dataclasses.replace(ACME_HALF, rules=_configuration_rules_raising)
    acme = CORE_AND_EXTENSIONS_CONTEXT.union(ZarrV3Context(data_types=[raising]))
    array = {key: member for key, member in ARRAY.items() if key != "fill_value"}
    value = _consolidated(a={**array, "data_type": "acme.half", **members})
    assert repair_node_metadata_v3(value, context=acme) == (value, ())
    floats = ZarrV2Context(
        data_types=[dataclasses.replace(FLOAT_DATA_TYPE_V2, rules=_configuration_rules_raising)]
    )
    zarray = {key: member for key, member in NAN_ZARRAY.items() if key != "fill_value"}
    files = {".zarray": {**zarray, **members}}
    assert repair_node_metadata_v2(files, context=floats) == (files, ())
    listing = {"zarr_consolidated_format": 1, "metadata": {"a/.zarray": files[".zarray"]}}
    assert repair_consolidated_metadata_v2(listing, context=floats) == (listing, ())


def test_error_repair_passes_on_what_fill_value_rules_raise() -> None:
    """For a fill value it could change, the repair checks the fill value against its data type as the strict read does, so an error in an extension's rules reaches the caller, in either format."""
    raising = dataclasses.replace(ACME_HALF, fill_value_rules=_rules_raising)
    acme = CORE_AND_EXTENSIONS_CONTEXT.union(ZarrV3Context(data_types=[raising]))
    value = _consolidated(a={**ARRAY, "data_type": "acme.half", "fill_value": math.nan})
    with pytest.raises(ValueError, match="rules bug"):
        repair_node_metadata_v3(value, context=acme)
    floats = ZarrV2Context(
        data_types=[dataclasses.replace(FLOAT_DATA_TYPE_V2, fill_value_rules=_rules_raising)]
    )
    with pytest.raises(ValueError, match="rules bug"):
        repair_node_metadata_v2({".zarray": NAN_ZARRAY}, context=floats)


def test_repair_leaves_a_fill_value_that_contains_itself() -> None:
    """A fill value built in memory may contain itself. The repair does not look into a list. The data type's check reads it as every reader reads JSON, which stops at the depth limit, and refuses it, and nothing is written."""
    cyclic: list[object] = []
    cyclic.append(cyclic)
    value = _consolidated(a={**ARRAY, "fill_value": cyclic})
    assert repair_node_metadata_v3(value) == (value, ())
    files = {".zarray": {**NAN_ZARRAY, "fill_value": cyclic}}
    assert repair_node_metadata_v2(files) == (files, ())
    listing = {"zarr_consolidated_format": 1, "metadata": {"a/.zarray": files[".zarray"]}}
    assert repair_consolidated_metadata_v2(listing) == (listing, ())


def test_error_repair_passes_on_what_a_named_spelling_raises() -> None:
    """A data type's `fill_value_named` is the extension author's code. The repair runs it for a fill value that the data type's check refuses and that is a non-finite number, a list or an object, and an error it raises reaches the caller."""
    raising = dataclasses.replace(ACME_HALF, fill_value_named=_named_raising)
    acme = CORE_AND_EXTENSIONS_CONTEXT.union(ZarrV3Context(data_types=[raising]))
    named = _consolidated(a={**ARRAY, "data_type": "acme.half", "fill_value": math.nan})
    with pytest.raises(ValueError, match="hook bug"):
        repair_node_metadata_v3(named, context=acme)


def test_repair_reads_the_dtype_in_the_context_it_is_given() -> None:
    """Each v2 repair entry point, and each repaired reader, reads the dtype in its context: one that reads no float dtype leaves a bare NaN for the strict read."""
    no_floats = ZarrV2Context(data_types=[])
    files = {".zarray": NAN_ZARRAY}
    zmetadata = {"zarr_consolidated_format": 1, "metadata": {"a/.zarray": NAN_ZARRAY}}
    assert repair_node_metadata_v2(files)[1] != ()
    assert repair_node_metadata_v2(files, context=no_floats)[1] == ()
    assert read_repaired_node_metadata_v2(files, context=no_floats).repairs == ()
    assert repair_consolidated_metadata_v2(zmetadata)[1] != ()
    assert repair_consolidated_metadata_v2(zmetadata, context=no_floats)[1] == ()
    assert read_repaired_consolidated_metadata_v2(zmetadata, context=no_floats).repairs == ()
    acme = _consolidated(a={**ARRAY, "data_type": "acme.half", "fill_value": math.nan})
    assert repair_node_metadata_v3(acme) == (acme, ())


@pytest.mark.parametrize(
    ("files", "model", "repaired_at"),
    [
        ({".zarray": NAN_ZARRAY}, ZarrV2ArrayMetadata(NAMED_ZARRAY), [("fill_value",)]),
        (
            {".zarray": {**COMPLEX_ZARRAY, "fill_value": [math.nan, math.inf]}},
            ZarrV2ArrayMetadata({**COMPLEX_ZARRAY, "fill_value": ("NaN", "Infinity")}),
            [("fill_value", 0), ("fill_value", 1)],
        ),
        (
            {".zarray": {**COMPLEX_ZARRAY, "fill_value": [1.5, -math.inf]}},
            ZarrV2ArrayMetadata({**COMPLEX_ZARRAY, "fill_value": (1.5, "-Infinity")}),
            [("fill_value", 1)],
        ),
        ({".zgroup": {"zarr_format": 2}}, ZarrV2GroupMetadata({"zarr_format": 2}), []),
    ],
    ids=["float", "complex", "complex-one-component", "valid-group"],
)
def test_read_repaired_v2_node_reads_what_the_strict_read_refuses(
    files: dict[str, object], model: object, repaired_at: list[tuple[str | int, ...]]
) -> None:
    """The strict `read_node_metadata_v2` refuses the `.zarray` that zarr-python 3.0.0 to 3.0.6 wrote for a non-finite float or complex fill value, at each non-finite number. `read_repaired_node_metadata_v2` reads the repaired files, with the same result as a strict read of them, and lists a repair at each place the strict read refused. A valid node reads the same either way."""
    at = [(".zarray", *loc) for loc in repaired_at]
    assert [p.loc for p in read_node_metadata_v2(files).problems] == at
    repaired = read_repaired_node_metadata_v2(files)
    assert repaired.reading.problems == ()
    assert repaired.reading.metadata == model
    assert [(r.loc, r.kind) for r in repaired.repairs] == [
        (loc, "non_finite_fill_value") for loc in at
    ]


def test_read_repaired_v2_node_reports_what_no_repair_applies_to() -> None:
    """A problem that no repair fixes is reported the same way the strict read reports it, alongside the repairs that were made."""
    files = {".zarray": {**NAN_ZARRAY, "order": "X"}}
    repaired = read_repaired_node_metadata_v2(files)
    assert [r.kind for r in repaired.repairs] == ["non_finite_fill_value"]
    assert [(p.loc, p.kind) for p in repaired.reading.problems] == [
        ((".zarray", "order"), "invalid_value")
    ]
    assert repaired.reading.metadata is None


ZGROUP_FROM_ZARR3: dict[str, Any] = {
    "zarr_format": 2,
    "consolidated_metadata": {"metadata": {}, "must_understand": False, "kind": "inline"},
}
ZMETADATA_FROM_ZARR3: dict[str, Any] = {
    "zarr_consolidated_format": 1,
    "metadata": {
        ".zgroup": {"zarr_format": 2},
        "b/.zgroup": ZGROUP_FROM_ZARR3,
        "b/.zattrs": {"x": 1},
    },
}
ZMETADATA_CLEAN: dict[str, Any] = {
    "zarr_consolidated_format": 1,
    "metadata": {
        ".zgroup": {"zarr_format": 2},
        "b/.zgroup": {"zarr_format": 2},
        "b/.zattrs": {"x": 1},
    },
}


@pytest.mark.parametrize(
    ("value", "repaired", "repairs"),
    [
        (
            ZMETADATA_FROM_ZARR3,
            ZMETADATA_CLEAN,
            [
                (
                    ("metadata", "b/.zgroup", "consolidated_metadata"),
                    "consolidated_metadata_in_zgroup_entry",
                )
            ],
        ),
        (ZMETADATA_CLEAN, ZMETADATA_CLEAN, []),
        # The root's .zgroup: no zarr-python version writes the member there.
        (
            {"zarr_consolidated_format": 1, "metadata": {".zgroup": ZGROUP_FROM_ZARR3}},
            {"zarr_consolidated_format": 1, "metadata": {".zgroup": ZGROUP_FROM_ZARR3}},
            [],
        ),
        (
            {
                "zarr_consolidated_format": 1,
                "metadata": {"b/.zgroup": {"zarr_format": 2, "consolidated_metadata": 3}},
            },
            {
                "zarr_consolidated_format": 1,
                "metadata": {"b/.zgroup": {"zarr_format": 2, "consolidated_metadata": 3}},
            },
            [],
        ),
        (3, 3, []),
        (
            {"zarr_consolidated_format": 1, "metadata": {"a/.zarray": NAN_ZARRAY}},
            {"zarr_consolidated_format": 1, "metadata": {"a/.zarray": NAMED_ZARRAY}},
            [(("metadata", "a/.zarray", "fill_value"), "non_finite_fill_value")],
        ),
    ],
    ids=[
        "zarr-3-zgroup-entry",
        "clean",
        "root",
        "not-the-bug",
        "not-a-document",
        "bare-nan-in-zarray-entry",
    ],
)
def test_repair_v2_undoes_the_consolidated_metadata_zarr_3_writes_into_a_zgroup_entry(
    value: object, repaired: object, repairs: list[tuple[tuple[str | int, ...], str]]
) -> None:
    """zarr-python 3.x writes a `consolidated_metadata` member into each non-root `.zgroup` entry of a `.zmetadata`, but the v2 group document does not allow that member. `repair_consolidated_metadata_v2` removes it and reports its location. Anything else is left unchanged, and the input document is not modified."""
    before = copy.deepcopy(value)
    document, made = repair_consolidated_metadata_v2(value)
    assert document == repaired
    assert [(repair.loc, repair.kind) for repair in made] == repairs
    assert all("zarr-python 3." in repair.message for repair in made)
    assert value == before
    if len(repairs) == 0:
        assert document is value


def test_read_repaired_consolidated_v2_reads_what_the_strict_read_refuses() -> None:
    """The strict `ZarrV2ConsolidatedMetadata` refuses the `.zmetadata` that zarr-python 3.x writes, reporting the problem at the entry's member. `read_repaired_consolidated_metadata_v2` returns the strict reading of the repaired document, as `read_consolidated_metadata_v2` reads it, and the repairs, as the node repair readers do. A problem that no repair fixes is in that reading, which then holds no model."""
    with pytest.raises(MetadataValidationError) as raised:
        ZarrV2ConsolidatedMetadata(ZMETADATA_FROM_ZARR3)
    assert [p.loc for p in raised.value.problems] == [
        ("metadata", "b/.zgroup", "consolidated_metadata")
    ]
    repaired = read_repaired_consolidated_metadata_v2(ZMETADATA_FROM_ZARR3)
    assert repaired.reading == read_consolidated_metadata_v2(ZMETADATA_CLEAN)
    assert repaired.reading.problems == ()
    assert repaired.reading.metadata == ZarrV2ConsolidatedMetadata(ZMETADATA_CLEAN)
    assert [r.kind for r in repaired.repairs] == ["consolidated_metadata_in_zgroup_entry"]
    broken = read_repaired_consolidated_metadata_v2(
        {
            **ZMETADATA_FROM_ZARR3,
            "metadata": {**ZMETADATA_FROM_ZARR3["metadata"], "b/.zattrs": {1: "x"}},
        }
    )
    assert broken.reading.metadata is None
    assert [p.loc for p in broken.reading.problems] == [("metadata", "b/.zattrs")]
    assert [r.kind for r in broken.repairs] == ["consolidated_metadata_in_zgroup_entry"]


def test_read_repaired_consolidated_v2_writes_a_bare_non_finite_fill_value_by_name() -> None:
    """A `.zarray` entry of a `.zmetadata` with a bare NaN fill value, as zarr-python 3.0.0 to 3.0.6 wrote it, is refused by the strict read and read by `read_repaired_consolidated_metadata_v2`, after the same repair as for a `.zarray` file."""
    value = {
        **ZMETADATA_CLEAN,
        "metadata": {**ZMETADATA_CLEAN["metadata"], "b/a/.zarray": NAN_ZARRAY},
    }
    with pytest.raises(MetadataValidationError) as raised:
        ZarrV2ConsolidatedMetadata(value)
    assert [p.loc for p in raised.value.problems] == [("metadata", "b/a/.zarray", "fill_value")]
    repaired = read_repaired_consolidated_metadata_v2(value)
    assert repaired.reading.problems == ()
    assert repaired.reading.metadata is not None
    assert repaired.reading.metadata.metadata["b/a"] == ZarrV2ArrayMetadata(NAMED_ZARRAY)
    assert [(r.loc, r.kind) for r in repaired.repairs] == [
        (("metadata", "b/a/.zarray", "fill_value"), "non_finite_fill_value")
    ]


def test_repair_v3_zero_chunk_length_respects_sharding_inner_chunk_shape() -> None:
    """Repairing a zero chunk length on a sharded v3 array uses the sharding codec's inner chunk size so shard divisibility holds."""
    sharded = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": [0, 8],
        "data_type": "int32",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [0, 8]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 0,
        "codecs": [
            {
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [4, 2],
                    "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                    "index_codecs": [
                        {"name": "bytes", "configuration": {"endian": "little"}},
                        {"name": "crc32c"},
                    ],
                    "index_location": "end",
                },
            }
        ],
    }
    repaired = read_repaired_node_metadata_v3(sharded)
    assert repaired.reading.problems == ()
    assert isinstance(repaired.reading.metadata, ZarrV3ArrayMetadata)
    assert repaired.reading.metadata.to_json()["chunk_grid"] == {
        "name": "regular",
        "configuration": {"chunk_shape": (4, 8)},
    }
    assert [(r.loc, r.kind) for r in repaired.repairs] == [
        (("chunk_grid", "configuration", "chunk_shape", 0), "zero_chunk_length")
    ]


def test_repair_consolidated_v2_removes_null_consolidated_metadata() -> None:
    """`repair_consolidated_metadata_v2` also removes `"consolidated_metadata": null` from non-root `.zgroup` entries."""
    with_null = {
        "zarr_consolidated_format": 1,
        "metadata": {
            ".zgroup": {"zarr_format": 2},
            "b/.zgroup": {"zarr_format": 2, "consolidated_metadata": None},
        },
    }
    repaired = read_repaired_consolidated_metadata_v2(with_null)
    assert repaired.reading.problems == ()
    assert [(r.loc, r.kind) for r in repaired.repairs] == [
        (
            ("metadata", "b/.zgroup", "consolidated_metadata"),
            "consolidated_metadata_in_zgroup_entry",
        )
    ]
