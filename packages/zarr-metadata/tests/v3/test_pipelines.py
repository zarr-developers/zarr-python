"""Reading codec pipelines: each codec together with the chunk it receives.

`read_pipeline` checks a pipeline's order, and checks each codec against
the chunk it receives. The v3 array validators read a document's
`codecs` as the pipeline that the chunks of its grid, with its data
type, pass through.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any, NotRequired, cast

import pytest
from typing_extensions import TypedDict

from zarr_metadata._json import json_text
from zarr_metadata.definition import (
    AcceptedDeclaration,
    EmptyConfiguration,
    Nested,
    ResolvedDeclaration,
    canonical_of,
    resolve,
)
from zarr_metadata.model import (
    ZarrV3ArrayMetadata,
    read_array_metadata_v3,
)
from zarr_metadata.v3._definition import unchanged_for_chunk
from zarr_metadata.v3._pipeline import (
    read_pipeline,
)
from zarr_metadata.v3.codec.bytes import BYTES_CODEC, BytesCodecConfiguration
from zarr_metadata.v3.codec.sharding_indexed import (
    SHARDING_INDEXED_CODEC,
    ShardingIndexedCodecConfiguration,
)
from zarr_metadata.v3.definition import (
    CORE_AND_EXTENSIONS_CONTEXT,
    ArrayArrayCodecDefinition,
    ArrayBytesCodecDefinition,
    BytesBytesCodecDefinition,
    Chunk,
    CodecDefinition,
    DataTypeDefinition,
    ZarrV3CodecDeclaration,
    ZarrV3Context,
    ZarrV3DataTypeDeclaration,
    codec_for_chunk,
)

if TYPE_CHECKING:
    from zarr_metadata import JSONValue, ValidationProblem
    from zarr_metadata.v3.definition import Stage


def _tiled(configuration: EmptyConfiguration, nested: Nested, chunk: Chunk) -> Chunk:
    """Each chunk twice as long along every axis, of the same data type."""
    if chunk.lengths is None:
        return Chunk(None, chunk.data_type)
    doubled = tuple(
        None if axis is None else frozenset(2 * length for length in axis) for axis in chunk.lengths
    )
    return Chunk(doubled, chunk.data_type)


ACME_TILE = ArrayArrayCodecDefinition(
    name="acme.tile",
    configuration=EmptyConfiguration,
    size="static",
    transition=_tiled,
)
"""An array -> array codec that declares its output chunk."""

ACME_SHUFFLE = ArrayArrayCodecDefinition(
    name="acme.shuffle", configuration=EmptyConfiguration, size="static"
)
"""An array -> array codec that does not declare its output chunk."""


class AcmePackConfiguration(TypedDict, closed=True):
    mode: NotRequired[str]


def _lower_mode(configuration: AcmePackConfiguration) -> AcmePackConfiguration:
    """`mode` in lower case, since `acme.pack` reads it whatever its case."""
    if "mode" not in configuration:
        return configuration
    return {"mode": configuration["mode"].lower()}


def _mode_for_chunk(
    configuration: AcmePackConfiguration, nested: Nested, chunk: Chunk
) -> AcmePackConfiguration:
    """Without a `mode` of `"auto"`, which is what `acme.pack` does without a `mode` for a data type the scope read."""
    if isinstance(chunk.data_type, AcceptedDeclaration) and configuration.get("mode") == "auto":
        return {}
    return configuration


ACME_PACK = ArrayBytesCodecDefinition(
    name="acme.pack",
    configuration=AcmePackConfiguration,
    size="static",
    canonical=_lower_mode,
    chunk_canonical=_mode_for_chunk,
)
"""An array -> bytes codec with both a `canonical` and a `chunk_canonical`: the second simplifies what the first writes."""

CONTEXT = CORE_AND_EXTENSIONS_CONTEXT.union(
    ZarrV3Context(codecs=[ACME_TILE, ACME_SHUFFLE, ACME_PACK])
)

UINT8 = resolve("uint8", DataTypeDefinition, CONTEXT)[0]

CHUNK = Chunk((frozenset({4}), frozenset({2})), UINT8)
"""Chunks of 4 by 2 `uint8` values."""

GZIP: JSONValue = {"name": "gzip", "configuration": {"level": 1}}

LITTLE: JSONValue = {"name": "bytes", "configuration": {"endian": "little"}}


def _transpose(*order: int) -> JSONValue:
    return {"name": "transpose", "configuration": {"order": list(order)}}


def _cast(data_type: JSONValue, **members: JSONValue) -> JSONValue:
    return {"name": "cast_value", "configuration": {"data_type": data_type, **members}}


def _scale(**members: JSONValue) -> JSONValue:
    return {"name": "scale_offset", "configuration": members}


def _of(data_type: JSONValue) -> Chunk:
    """Chunks of 4 by 2 values of `data_type`."""
    return Chunk(CHUNK.lengths, resolve(data_type, DataTypeDefinition, CONTEXT)[0])


def _struct(*field_types: JSONValue) -> JSONValue:
    fields: list[JSONValue] = [
        {"name": f"f{index}", "data_type": dt} for index, dt in enumerate(field_types)
    ]
    return {"name": "struct", "configuration": {"fields": fields}}


def _read(
    codecs: list[JSONValue], chunk: Chunk
) -> tuple[tuple[Stage, ...], tuple[ValidationProblem, ...]]:
    """The stages, and every problem: first each codec's own problems at its location, then the pipeline's."""
    read = [
        resolve(codec, CodecDefinition, CONTEXT, (index,)) for index, codec in enumerate(codecs)
    ]
    stages, found = read_pipeline([resolved for resolved, _ in read], chunk)
    return stages, (*(problem for _, own in read for problem in own), *found)


def _problems(
    codecs: list[JSONValue], chunk: Chunk = CHUNK
) -> list[tuple[tuple[str | int, ...], str]]:
    return [(problem.loc, problem.kind) for problem in _read(codecs, chunk)[1]]


def _lengths(*axes: set[int]) -> tuple[frozenset[int], ...]:
    return tuple(frozenset(axis) for axis in axes)


@pytest.mark.parametrize(
    ("codecs", "chunk", "incoming"),
    [
        (["bytes"], CHUNK, [CHUNK]),
        # Each array -> array codec outputs the chunk its transition gives.
        # transpose permutes the axes; two transposes restore them.
        (
            [_transpose(1, 0), "bytes"],
            CHUNK,
            [CHUNK, Chunk(_lengths({2}, {4}), UINT8)],
        ),
        (
            [_transpose(1, 0), _transpose(1, 0), "bytes"],
            CHUNK,
            [CHUNK, Chunk(_lengths({2}, {4}), UINT8), CHUNK],
        ),
        (["acme.tile", "bytes"], CHUNK, [CHUNK, Chunk(_lengths({8}, {4}), UINT8)]),
        # After the array -> bytes codec, each codec receives bytes.
        (["bytes", GZIP, "crc32c"], CHUNK, [CHUNK, None, None]),
        # A codec that does not declare its output gives the next codec a
        # chunk with unknown shape and data type.
        (["acme.shuffle", "bytes"], CHUNK, [CHUNK, Chunk()]),
        # So does a codec that nothing in scope claims, which might be of any
        # kind.
        (["zfpy", "bytes"], CHUNK, [CHUNK, Chunk()]),
        (["bytes", "zfpy"], CHUNK, [CHUNK, None]),
        (["zfpy", "bytes", "acme.vlen"], CHUNK, [CHUNK, Chunk(), None]),
        # A pipeline with no claimed array -> bytes codec may have an unclaimed
        # codec as its array -> bytes codec: one with only array -> array
        # codecs claimed before it, and only bytes -> bytes codecs claimed
        # after it.
        (["zfpy"], CHUNK, [CHUNK]),
        (["zfpy", GZIP], CHUNK, [CHUNK, None]),
        ([_transpose(1, 0), "zfpy"], CHUNK, [CHUNK, Chunk(_lengths({2}, {4}), UINT8)]),
        (
            [_transpose(1, 0), "zfpy", GZIP, "crc32c"],
            CHUNK,
            [CHUNK, Chunk(_lengths({2}, {4}), UINT8), None, None],
        ),
        # Either of two unclaimed codecs may be it.
        (["zfpy", "acme.vlen"], CHUNK, [CHUNK, None]),
        (
            [_transpose(1, 0), "zfpy", "acme.vlen", GZIP],
            CHUNK,
            [CHUNK, Chunk(_lengths({2}, {4}), UINT8), None, None],
        ),
        # One unclaimed codec that may be it is enough, whatever the others
        # must be.
        (
            ["zfpy", _transpose(1, 0), "acme.vlen", GZIP, "acme.sum"],
            CHUNK,
            [CHUNK, Chunk(), Chunk(), None, None],
        ),
        # A chunk with unknown properties stays unknown, and no codec rejects it.
        ([_transpose(1, 0, 2), "bytes"], Chunk(), [Chunk(), Chunk()]),
        # `bytes` requires an `endian` for values of several bytes, and accepts
        # any for single-byte values. The spec says nothing about wider raw bits.
        ([LITTLE], _of("float32"), [_of("float32")]),
        ([LITTLE], _of("uint8"), [_of("uint8")]),
        (["bytes"], _of(_struct("int8", "uint8")), [_of(_struct("int8", "uint8"))]),
        (["bytes"], _of("r16"), [_of("r16")]),
        # cast_value outputs its data type, and the next codec is checked
        # against it. scale_offset outputs the same chunk it receives.
        ([_cast("float32"), LITTLE], _of("int16"), [_of("int16"), _of("float32")]),
        (
            [_cast("uint8", out_of_range="wrap"), "bytes"],
            _of("float32"),
            [_of("float32"), _of("uint8")],
        ),
        (
            [_cast("float32"), _scale(offset=0.5, scale=2), _cast("int8"), "bytes"],
            _of("int8"),
            [_of("int8"), _of("float32"), _of("float32"), _of("int8")],
        ),
        (
            [_cast("uint8", scalar_map={"encode": [["NaN", 0]], "decode": [[0, "NaN"]]}), "bytes"],
            _of("float32"),
            [_of("float32"), _of("uint8")],
        ),
        # A cast to a data type that nothing in scope claims outputs that
        # declaration, which says nothing about the values.
        ([_cast("acme.decimal"), "bytes"], _of("float32"), [_of("float32"), _of("acme.decimal")]),
        # After a codec that nothing in scope claims, a cast still declares the
        # data type it outputs. An arithmetic codec that receives an unknown
        # chunk is not rejected.
        (
            ["zfpy", _cast("float32"), LITTLE],
            CHUNK,
            [CHUNK, Chunk(), Chunk(None, _of("float32").data_type)],
        ),
        ([_scale(offset=1), "acme.vlen"], Chunk(), [Chunk(), Chunk()]),
    ],
)
def test_every_pipeline_hands_each_codec_the_chunk_the_one_before_hands_on(
    codecs: list[JSONValue], chunk: Chunk, incoming: list[Chunk | None]
) -> None:
    stages, problems = _read(codecs, chunk)
    assert problems == ()
    assert [stage.incoming for stage in stages] == incoming


@pytest.mark.parametrize(
    ("codecs", "index"),
    [
        ([GZIP, "bytes"], 1),
        (["bytes", _transpose(0, 1)], 1),
        (["bytes", "crc32c", _transpose(0, 1)], 2),
        (["bytes", GZIP, "bytes"], 2),
    ],
)
def test_error_a_codec_out_of_order(codecs: list[JSONValue], index: int) -> None:
    # The problem is located at the codec.
    assert _problems(codecs) == [((index,), "invalid_value")]


def test_error_a_codec_out_of_order_whose_configuration_is_not_an_object() -> None:
    # Its name still identifies the codec.
    assert _problems([{"name": "gzip", "configuration": 5}, "bytes"]) == [
        ((0, "configuration"), "invalid_type"),
        ((1,), "invalid_value"),
    ]


def test_error_a_second_array_to_bytes_codec() -> None:
    assert _problems(["bytes", "bytes"]) == [((1,), "invalid_value")]


@pytest.mark.parametrize("codecs", [[], [GZIP], [_transpose(0, 1)]])
def test_error_a_pipeline_without_an_array_to_bytes_codec(codecs: list[JSONValue]) -> None:
    assert _problems(codecs) == [((), "invalid_value")]


@pytest.mark.parametrize(
    "codecs",
    [
        # After gzip, the unclaimed codec would have to take bytes.
        [GZIP, "zfpy"],
        [GZIP, "zfpy", "crc32c"],
        [_transpose(0, 1), GZIP, "zfpy"],
        # Before transpose, the unclaimed codec would have to return an array.
        ["zfpy", _transpose(0, 1)],
        ["zfpy", _transpose(0, 1), GZIP],
        [_transpose(0, 1), "zfpy", _transpose(0, 1)],
        # Neither of two unclaimed codecs can be it, whether or not the claimed
        # codec that rules one out is next to it.
        ["zfpy", _transpose(0, 1), GZIP, "acme.vlen"],
        [GZIP, "zfpy", "acme.vlen"],
        ["zfpy", "acme.vlen", _transpose(0, 1)],
    ],
)
def test_error_a_pipeline_whose_unclaimed_codecs_cannot_be_its_array_to_bytes_codec(
    codecs: list[JSONValue],
) -> None:
    # Report the missing encoder at the pipeline location.
    assert [(p.loc, p.kind, p.message) for p in _read(codecs, CHUNK)[1]] == [
        ((), "invalid_value", "expected an array -> bytes codec, got none")
    ]


@pytest.mark.parametrize(
    ("codecs", "other"),
    [
        # A codec whose configuration has a problem is still claimed, so its
        # kind is known.
        (
            [{"name": "gzip", "configuration": {"level": 99}}, "zfpy"],
            ((0, "configuration", "level"), "invalid_value"),
        ),
        # A codec out of order is reported too.
        ([GZIP, _transpose(0, 1), "zfpy"], ((1,), "invalid_value")),
        ([GZIP, "zfpy", _transpose(0, 1)], ((2,), "invalid_value")),
    ],
)
def test_error_an_unclaimed_codec_that_cannot_be_the_array_to_bytes_codec_beside_another_problem(
    codecs: list[JSONValue], other: tuple[tuple[str | int, ...], str]
) -> None:
    # The pipeline is reported for having no array -> bytes codec, after the
    # other problem.
    assert _problems(codecs) == [other, ((), "invalid_value")]


def test_error_a_transpose_order_with_another_number_of_axes_than_its_chunk() -> None:
    # The problem is located in the codec's configuration.
    assert _problems([_transpose(1, 0, 2), "bytes"]) == [
        ((0, "configuration", "order"), "invalid_value")
    ]
    # It is checked against the chunk it receives from the codec before it,
    # which here still has two axes.
    assert _problems([_transpose(1, 0), _transpose(0), "bytes"]) == [
        ((1, "configuration", "order"), "invalid_value")
    ]


def test_error_a_codec_with_a_problem_of_its_own_hands_on_a_chunk_nothing_is_known_of() -> None:
    # The reader does not guess what such a codec does, so the next codec
    # receives an unknown chunk and is not checked against it.
    stages, problems = _read([_transpose(0, 0), "bytes"], CHUNK)
    assert [(problem.loc, problem.kind) for problem in problems] == [
        ((0, "configuration", "order"), "invalid_value")
    ]
    assert [stage.incoming for stage in stages] == [CHUNK, Chunk()]


@pytest.mark.parametrize(
    "data_type",
    [
        "float32",
        "int16",
        _struct("int8", "float32"),
        {"name": "numpy.datetime64", "configuration": {"unit": "s", "scale_factor": 1}},
    ],
)
def test_error_a_bytes_codec_without_endian_handed_values_of_several_bytes(
    data_type: JSONValue,
) -> None:
    assert _problems(["bytes"], _of(data_type)) == [((0, "configuration"), "missing_key")]


@pytest.mark.parametrize(
    ("codec", "no_endian"),
    [
        ("bytes", (0, "configuration")),
        ({"name": "bytes"}, (0, "configuration")),
        ({"name": "bytes", "configuration": {}}, (0, "configuration", "endian")),
    ],
    ids=["name", "object", "empty-configuration"],
)
def test_error_a_bytes_codec_s_problems_are_located_where_its_document_writes(
    codec: JSONValue, no_endian: tuple[str | int, ...]
) -> None:
    """A codec's chunk rules are located in its document. A missing `endian` is a member of the configuration the codec writes, or the configuration itself when it writes none, as for a codec that requires one. A codec handed values it cannot encode is the codec's problem, however it is spelled."""
    assert _problems([codec], _of("int16")) == [(no_endian, "missing_key")]
    assert _problems([codec], _of("string")) == [((0,), "invalid_value")]


def test_error_a_bytes_codec_without_endian_after_a_cast_past_a_codec_nothing_claims() -> None:
    # The cast declares the data type it outputs, whatever it receives.
    assert _problems(["zfpy", _cast("float32"), "bytes"]) == [((2, "configuration"), "missing_key")]


@pytest.mark.parametrize("data_type", ["string", "bytes"])
def test_error_a_bytes_codec_handed_values_that_vary_in_size(data_type: JSONValue) -> None:
    assert _problems([LITTLE], _of(data_type)) == [((0,), "invalid_value")]


@pytest.mark.parametrize(
    ("scalar_map", "loc"),
    [
        # The input of encoding and the output of decoding are values of the
        # data type the cast receives.
        ({"encode": [[300, 0]]}, ("scalar_map", "encode", 0, 0)),
        ({"decode": [[0, -129]]}, ("scalar_map", "decode", 0, 1)),
    ],
)
def test_error_a_scalar_the_cast_maps_from_that_is_not_of_the_data_type_it_is_handed(
    scalar_map: JSONValue, loc: tuple[str | int, ...]
) -> None:
    codecs = [_cast("uint8", scalar_map=scalar_map), "bytes"]
    assert _problems(codecs, _of("int8")) == [((0, "configuration", *loc), "invalid_value")]


@pytest.mark.parametrize("codec", [_cast("float32"), _scale()])
@pytest.mark.parametrize(
    "data_type",
    [
        "bool",
        "string",
        _struct("int8"),
        # Each codec's spec lists the integer and floating-point types among
        # the data types of its repository that it supports, which leaves out
        # the complex types and the numpy time types.
        "complex64",
        {"name": "numpy.datetime64", "configuration": {"unit": "s", "scale_factor": 1}},
        {"name": "numpy.timedelta64", "configuration": {"unit": "s", "scale_factor": 1}},
    ],
)
def test_error_an_arithmetic_codec_handed_a_data_type_its_spec_does_not_list(
    codec: JSONValue, data_type: JSONValue
) -> None:
    # The codec comes before an array -> bytes codec that nothing in scope
    # claims, which is not checked.
    assert _problems([codec, "acme.vlen"], _of(data_type)) == [((0,), "invalid_value")]


def test_error_a_codec_handed_on_what_another_could_not_take_is_judged_too() -> None:
    # scale_offset outputs the chunk it receives, which the bytes codec
    # after it cannot accept either.
    assert _problems([_scale(), LITTLE], _of("string")) == [
        ((0,), "invalid_value"),
        ((1,), "invalid_value"),
    ]


@pytest.mark.parametrize(
    ("members", "data_type", "found"),
    [
        ({"offset": 0.5}, "int16", [((0, "configuration", "offset"), "invalid_type")]),
        ({"scale": 70000}, "int16", [((0, "configuration", "scale"), "invalid_value")]),
        ({"offset": "nan"}, "float32", [((0, "configuration", "offset"), "invalid_value")]),
    ],
)
def test_error_a_scale_or_offset_that_is_not_a_value_of_the_data_type_it_is_handed(
    members: dict[str, JSONValue], data_type: str, found: list[tuple[tuple[str | int, ...], str]]
) -> None:
    assert _problems([_scale(**members), LITTLE], _of(data_type)) == found


def test_error_a_transition_that_gives_something_else() -> None:
    lying = ArrayArrayCodecDefinition(
        name="acme.lying",
        configuration=EmptyConfiguration,
        size="static",
        transition=lambda configuration, nested, chunk: "a chunk",  # pyright: ignore[reportArgumentType]
    )
    codec = resolve("acme.lying", CodecDefinition, CONTEXT.union(ZarrV3Context(codecs=[lying])))[0]
    with pytest.raises(TypeError, match="'acme.lying': its transition gives a Chunk"):
        read_pipeline([codec], CHUNK)


def test_error_a_transition_that_raises_says_whose_it_is() -> None:
    def transition(configuration: EmptyConfiguration, nested: Nested, chunk: Chunk) -> Chunk:
        raise KeyError("axis")

    raising = ArrayArrayCodecDefinition(
        name="acme.raising",
        configuration=EmptyConfiguration,
        size="static",
        transition=transition,
    )
    codec = resolve(
        "acme.raising", CodecDefinition, CONTEXT.union(ZarrV3Context(codecs=[raising]))
    )[0]
    with pytest.raises(KeyError) as raised:
        read_pipeline([codec], CHUNK, ("codecs",))
    assert raised.value.__notes__ == [
        "raised by the transition of 'acme.raising', reading ('codecs', 0, 'configuration')"
    ]


@pytest.mark.parametrize(
    ("lengths", "data_type", "match"),
    [
        ((4, 2), None, "a chunk's lengths are"),
        (None, "float32", "a chunk's data type is"),
        # A declaration read as a codec, though nothing claims it.
        (None, resolve("acme.t", CodecDefinition, CONTEXT)[0], "a chunk's data type is"),
    ],
)
def test_error_a_transition_that_builds_a_chunk_of_something_else(
    lengths: object, data_type: object, match: str
) -> None:
    # A chunk checks its own contents, so the bug is in the transition.
    def transition(configuration: EmptyConfiguration, nested: Nested, chunk: Chunk) -> Chunk:
        return Chunk(lengths, data_type)  # pyright: ignore[reportArgumentType]

    odd = ArrayArrayCodecDefinition(
        name="acme.odd",
        configuration=EmptyConfiguration,
        size="static",
        transition=transition,
    )
    codec = resolve("acme.odd", CodecDefinition, CONTEXT.union(ZarrV3Context(codecs=[odd])))[0]
    with pytest.raises(TypeError, match=match) as raised:
        read_pipeline([codec], CHUNK, ("codecs",))
    assert raised.value.__notes__ == [
        "raised by the transition of 'acme.odd', reading ('codecs', 0, 'configuration')"
    ]


@pytest.mark.parametrize(
    ("kind", "attribute"),
    [
        (BytesBytesCodecDefinition, "chunk_rules"),
        (BytesBytesCodecDefinition, "chunk_canonical"),
        (BytesBytesCodecDefinition, "transition"),
        (BytesBytesCodecDefinition, "pipelines"),
        (ArrayBytesCodecDefinition, "transition"),
    ],
)
def test_error_a_codec_hook_nothing_would_ask(
    kind: type[CodecDefinition[Any]], attribute: str
) -> None:
    # A bytes -> bytes codec receives bytes, and only an array -> array
    # codec outputs a chunk, so their kinds have no such hooks.
    hook = {attribute: lambda configuration, nested, chunk: ()}
    with pytest.raises(TypeError, match=f"unexpected keyword argument '{attribute}'"):
        kind(name="acme.x", configuration=EmptyConfiguration, size="static", **hook)  # pyright: ignore[reportArgumentType]


def test_an_array_document_s_codecs_are_each_judged_against_the_chunk_they_are_handed() -> None:
    # scale_offset's offset is checked against the float32 that the first
    # cast outputs, not against the array's int8.
    document = dict(ZarrV3ArrayMetadata.create_default(shape=(4,)).to_json())
    document["data_type"] = "int8"
    document["codecs"] = [_cast("float32"), _scale(offset=0.5), _cast("int8"), "bytes"]
    assert read_array_metadata_v3(document).problems == ()


def test_error_a_transpose_of_another_rank_than_the_array_under_a_grid_nothing_claims() -> None:
    # A chunk has an extent for each dimension of the array, whatever the
    # grid says about the lengths.
    document = dict(ZarrV3ArrayMetadata.create_default(shape=(4, 4)).to_json())
    document["chunk_grid"] = {"name": "acme.grid", "configuration": {}}
    document["codecs"] = [_transpose(0), "bytes"]
    assert [(p.loc, p.kind) for p in read_array_metadata_v3(document).problems] == [
        (("codecs", 0, "configuration", "order"), "invalid_value")
    ]


def test_error_an_array_document_s_codecs_out_of_order_or_not_fitting_its_chunks() -> None:
    # The problems are located in the document's codecs. The chunks come
    # from the grid, with the document's shape and data type.
    document = dict(ZarrV3ArrayMetadata.create_default(shape=(4, 4)).to_json())
    document["data_type"] = "int16"
    document["codecs"] = [_transpose(0), "bytes", "crc32c", _transpose(0, 1)]
    assert [(p.loc, p.kind) for p in read_array_metadata_v3(document).problems] == [
        (("codecs", 3), "invalid_value"),
        (("codecs", 0, "configuration", "order"), "invalid_value"),
        (("codecs", 1, "configuration"), "missing_key"),
    ]


def test_error_an_array_document_s_unclaimed_codec_that_cannot_be_its_array_to_bytes_codec() -> (
    None
):
    # The problem is located at the document's codecs, and the document
    # has no model.
    document = dict(ZarrV3ArrayMetadata.create_default(shape=(4, 4)).to_json())
    document["codecs"] = [GZIP, "acme.codec"]
    reading = read_array_metadata_v3(document)
    assert [(p.loc, p.kind) for p in reading.problems] == [(("codecs",), "invalid_value")]
    assert reading.metadata is None


class AcmeHolderConfiguration(TypedDict, closed=True):
    codecs: tuple[ZarrV3CodecDeclaration, ...]
    types: tuple[ZarrV3DataTypeDeclaration, ...]


def _holder(
    pipelines: object, types: JSONValue = ("uint8",)
) -> ResolvedDeclaration[CodecDefinition[Any]]:
    """A codec that holds a pipeline of codecs and a list of data types, `types`, and whose `pipelines` hook is `pipelines`."""
    holder = ArrayBytesCodecDefinition(
        name="acme.holder",
        configuration=AcmeHolderConfiguration,
        size="dynamic",
        pipelines=pipelines,  # pyright: ignore[reportArgumentType]
    )
    declaration = {"name": "acme.holder", "configuration": {"codecs": [LITTLE], "types": types}}
    return resolve(declaration, CodecDefinition, CONTEXT.union(ZarrV3Context(codecs=[holder])))[0]


@pytest.mark.parametrize("given", ["a chunk", {"codecs": "a chunk"}, {("codecs",): Chunk()}])
def test_error_pipelines_that_give_something_else(given: object) -> None:
    with pytest.raises(TypeError, match="'acme.holder': its pipelines give a mapping of members"):
        read_pipeline([_holder(lambda configuration, nested, chunk: given)], CHUNK)


@pytest.mark.parametrize(
    ("member", "types"),
    [
        ("nowhere", ("uint8",)),
        ("types", ("uint8",)),
        # Data types that nothing in scope claims are still read as data types.
        ("types", ("acme.t",)),
    ],
)
def test_error_pipelines_that_name_a_member_holding_no_codecs(
    member: str, types: JSONValue
) -> None:
    holder = _holder(lambda configuration, nested, chunk: {member: Chunk()}, types)
    with pytest.raises(TypeError, match=f"its pipelines name {member!r}, which holds no list"):
        read_pipeline([holder], CHUNK)


def test_error_pipelines_that_raise_say_whose_they_are() -> None:
    holder = _holder(lambda configuration, nested, chunk: {}["codecs"])
    with pytest.raises(KeyError) as raised:
        read_pipeline([holder], CHUNK, ("codecs",))
    assert raised.value.__notes__ == [
        "raised by the pipelines of 'acme.holder', reading ('codecs', 0, 'configuration')"
    ]


def test_error_a_stage_s_inner_pipelines_are_read_only() -> None:
    """The pipelines of a shard's inner codecs held by a stage cannot be changed in place. A reading that holds them stays equal to itself after pickling and deep-copying."""
    import copy
    import pickle

    shard: JSONValue = {
        "name": "sharding_indexed",
        "configuration": {
            "chunk_shape": [2],
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "index_codecs": [
                {"name": "bytes", "configuration": {"endian": "little"}},
                {"name": "crc32c"},
            ],
            "index_location": "end",
        },
    }
    stages, _ = _read([shard], CHUNK)
    stage = stages[0]
    assert "codecs" in stage.inner
    with pytest.raises(TypeError):
        stage.inner["codecs"] = ()  # pyright: ignore[reportIndexIssue]
    for again in (pickle.loads(pickle.dumps(stages)), copy.deepcopy(stages)):
        assert again == stages


BIG: JSONValue = {"name": "bytes", "configuration": {"endian": "big"}}

BARE: JSONValue = {"name": "bytes"}

CRC32C: JSONValue = {"name": "crc32c"}


def _shard(*codecs: JSONValue, index_codecs: tuple[JSONValue, ...] = (LITTLE, CRC32C)) -> JSONValue:
    """A shard of inner chunks of 2 by 1 that encodes them with `codecs`, and its index with `index_codecs`."""
    return {
        "name": "sharding_indexed",
        "configuration": {
            "chunk_shape": [2, 1],
            "codecs": list(codecs),
            "index_codecs": list(index_codecs),
        },
    }


def _pack(mode: str) -> JSONValue:
    return {"name": "acme.pack", "configuration": {"mode": mode}}


def _simplest(codecs: list[JSONValue], chunk: Chunk) -> list[JSONValue]:
    """Each codec of a pipeline that receives `chunk`, in its simplest spelling for the chunk it receives."""
    stages, problems = _read(codecs, chunk)
    assert problems == ()
    return [codec_for_chunk(stage) for stage in stages]


@pytest.mark.parametrize(
    ("data_type", "codecs", "simplest"),
    [
        # Each value takes one byte, so `endian` means nothing.
        ("uint8", [LITTLE], [BARE]),
        ("int8", [BIG], [BARE]),
        ("bool", [LITTLE], [BARE]),
        ("r8", [LITTLE], [BARE]),
        ("uint8", [BARE], [BARE]),
        ("uint8", [_transpose(1, 0), LITTLE, GZIP], [_transpose(1, 0), BARE, GZIP]),
        # Each value takes several bytes, so `endian` says how they are ordered.
        ("uint16", [LITTLE], [LITTLE]),
        ("float32", [BIG], [BIG]),
        ("r16", [LITTLE], [LITTLE]),
        # The codec is simplified for the chunk it receives, not for the array's data type.
        ("uint8", [_cast("float32"), LITTLE], [_cast("float32"), LITTLE]),
        ("uint16", [_cast("uint8"), BIG], [_cast("uint8"), BARE]),
        # A shard's inner codecs receive the shard's data type, and its index codecs `uint64`.
        ("uint8", [_shard(LITTLE)], [_shard(BARE)]),
        ("uint16", [_shard(LITTLE)], [_shard(LITTLE)]),
        ("uint8", [_shard(_shard(BIG))], [_shard(_shard(BARE))]),
        ("uint8", [_cast("uint16"), _shard(LITTLE)], [_cast("uint16"), _shard(LITTLE)]),
        ("uint16", [_shard(_cast("uint8"), LITTLE)], [_shard(_cast("uint8"), BARE)]),
        # Nothing is known of the values, so nothing is simplified.
        ("acme.t", [LITTLE], [LITTLE]),
        ("uint8", ["acme.shuffle", LITTLE], [{"name": "acme.shuffle"}, LITTLE]),
        ("uint8", ["acme.unclaimed", LITTLE], [{"name": "acme.unclaimed"}, LITTLE]),
        # A codec is simplified for its chunk in the spelling its `canonical` gives it.
        ("uint8", [_pack("auto")], [{"name": "acme.pack"}]),
        ("uint8", [_pack("AUTO")], [{"name": "acme.pack"}]),
        ("uint8", [_pack("FAST")], [_pack("fast")]),
        ("acme.t", [_pack("AUTO")], [_pack("auto")]),
    ],
)
def test_a_codec_is_written_in_the_simplest_spelling_for_the_chunk_it_receives(
    data_type: JSONValue, codecs: list[JSONValue], simplest: list[JSONValue]
) -> None:
    """`codec_for_chunk` writes each codec as its `chunk_canonical` simplifies it for the chunk it receives, and each codec of a pipeline it contains for the chunk that one receives. A codec with nothing to simplify is written as `canonical_of` writes it."""
    found = _simplest(codecs, _of(data_type))
    assert json_text(found) == json_text(simplest)
    # The simplest spelling reads without a problem, and has nothing left to simplify.
    assert json_text(_simplest(found, _of(data_type))) == json_text(simplest)
    stages, _ = _read(simplest, _of(data_type))
    assert [codec_for_chunk(stage) for stage in stages] == [
        canonical_of(stage.codec, ()) for stage in stages
    ]


def test_a_codec_with_a_problem_for_its_chunk_is_not_simplified() -> None:
    """A codec the chunk rules find a problem with keeps its own configuration, and its `chunk_canonical` is not asked. A codec the scope refused has no simplest spelling."""
    # `bytes` does not encode values that vary in size, and `gzip` requires a level.
    stages, problems = _read([LITTLE, {"name": "gzip", "configuration": {}}], _of("string"))
    assert [problem.loc for problem in problems] == [(1, "configuration", "level"), (0,)]
    assert [codec_for_chunk(stage) for stage in stages] == [LITTLE, None]
    # A `chunk_canonical` that would drop the `endian` whatever the chunk is not asked either.
    eager = _bytes_with(lambda configuration, nested, chunk: {})
    stages, problems = read_pipeline([eager], _of("string"))
    assert [problem.loc for problem in problems] == [(0,)]
    assert codec_for_chunk(stages[0]) == {
        "name": "acme.bytes",
        "configuration": {"endian": "little"},
    }


class AcmeLeveledConfiguration(TypedDict, closed=True):
    codecs: tuple[ZarrV3CodecDeclaration, ...]
    level: NotRequired[int]


def _leveled(chunk_canonical: object, *codecs: JSONValue) -> Stage:
    """The stage, for `CHUNK`, of a codec `acme.leveled` that holds `codecs` and a `level` of 3, and whose `chunk_canonical` is `chunk_canonical`. It declares no pipelines, so the codecs it holds are left as they are."""
    leveled = ArrayBytesCodecDefinition(
        name="acme.leveled",
        configuration=AcmeLeveledConfiguration,
        size="dynamic",
        chunk_canonical=chunk_canonical,  # pyright: ignore[reportArgumentType]
    )
    declaration = {"name": "acme.leveled", "configuration": {"codecs": list(codecs), "level": 3}}
    codec = resolve(declaration, CodecDefinition, CONTEXT.union(ZarrV3Context(codecs=[leveled])))[0]
    return read_pipeline([codec], CHUNK)[0][0]


REFUSED_GZIP: JSONValue = {"name": "gzip", "configuration": {"level": 99}, "must_understand": False}
"""A codec with problems of its own: no such level, and a codec may not waive `must_understand`. A codec that holds it has no simplest spelling."""


def test_a_chunk_canonical_that_simplifies_its_own_members_is_taken_at_its_word() -> None:
    """A result that drops the codec's own `level` and keeps each nested declaration as it was given passes every check, though it spells an array as a list."""
    stage = _leveled(
        lambda configuration, nested, chunk: {"codecs": list(configuration["codecs"])},
        LITTLE,
        GZIP,
    )
    assert codec_for_chunk(stage) == {
        "name": "acme.leveled",
        "configuration": {"codecs": (LITTLE, GZIP)},
    }


@pytest.mark.parametrize(
    "held",
    [
        REFUSED_GZIP,
        # A declaration refused inside one the codec holds.
        {
            "name": "sharding_indexed",
            "configuration": {
                "chunk_shape": [2, 1],
                "codecs": [LITTLE, REFUSED_GZIP],
                "index_codecs": [LITTLE],
            },
        },
    ],
    ids=["held", "held-inside"],
)
def test_a_codec_that_holds_a_refused_declaration_has_no_simplest_spelling(
    held: JSONValue,
) -> None:
    """A codec that holds a declaration its definition refused, at any depth, has no simplest spelling, and its `chunk_canonical` is not asked."""
    asked: list[object] = []
    stage = _leveled(lambda configuration, nested, chunk: asked.append(configuration), LITTLE, held)
    assert codec_for_chunk(stage) is None
    assert asked == []


def test_a_codec_with_the_default_chunk_canonical_is_written_as_canonical_of_writes_it() -> None:
    """A codec whose definition keeps the default `chunk_canonical` is simplified for no chunk: it is written as `canonical_of` writes it, though a `bytes` codec drops its `endian` for the same chunk."""
    plain = dataclasses.replace(BYTES_CODEC, name="acme.bytes", chunk_canonical=unchanged_for_chunk)
    declaration = {"name": "acme.bytes", "configuration": {"endian": "little"}}
    codec = resolve(declaration, CodecDefinition, CONTEXT.union(ZarrV3Context(codecs=[plain])))[0]
    assert codec_for_chunk(_stage(codec, CHUNK)) == declaration == canonical_of(codec, ())


def _bytes_with(chunk_canonical: object) -> ResolvedDeclaration[CodecDefinition[Any]]:
    """A `bytes` codec with `endian`, read by a definition whose `chunk_canonical` is `chunk_canonical`."""
    lying = dataclasses.replace(BYTES_CODEC, name="acme.bytes", chunk_canonical=chunk_canonical)
    declaration = {"name": "acme.bytes", "configuration": {"endian": "little"}}
    return resolve(declaration, CodecDefinition, CONTEXT.union(ZarrV3Context(codecs=[lying])))[0]


def _stage(codec: ResolvedDeclaration[CodecDefinition[Any]], chunk: Chunk) -> Stage:
    stages, problems = read_pipeline([codec], chunk)
    assert problems == ()
    return stages[0]


def test_error_a_chunk_canonical_the_definition_does_not_allow() -> None:
    stage = _stage(_bytes_with(lambda configuration, nested, chunk: {"endian": "middle"}), CHUNK)
    with pytest.raises(ValueError, match="'acme.bytes': its chunk_canonical gave"):
        codec_for_chunk(stage)


def test_error_a_chunk_canonical_the_chunk_rules_do_not_allow() -> None:
    # A value of `uint16` takes two bytes, so the chunk rules require `endian`.
    stage = _stage(_bytes_with(lambda configuration, nested, chunk: {}), _of("uint16"))
    with pytest.raises(ValueError, match="'acme.bytes': its chunk_canonical gave {}, which"):
        codec_for_chunk(stage)


def test_error_a_chunk_canonical_with_something_left_to_simplify() -> None:
    # Asked about `little` it gives `big`, and asked about `big` it gives `little`.
    def chunk_canonical(
        configuration: BytesCodecConfiguration, nested: Nested, chunk: Chunk
    ) -> BytesCodecConfiguration:
        return {"endian": "big" if configuration.get("endian") == "little" else "little"}

    stage = _stage(_bytes_with(chunk_canonical), CHUNK)
    with pytest.raises(
        ValueError, match="'acme.bytes': its chunk_canonical gave .* not the simplest"
    ):
        codec_for_chunk(stage)


@pytest.mark.parametrize(
    "given", ["little", {"endian": {"little"}}, {1: "little"}], ids=["a-string", "a-set", "a-key"]
)
def test_error_a_chunk_canonical_that_gives_something_else(given: object) -> None:
    """A result that is not an object of JSON is refused by name, before anything reads it."""
    stage = _stage(_bytes_with(lambda configuration, nested, chunk: given), CHUNK)
    with pytest.raises(TypeError, match="'acme.bytes': its chunk_canonical gives a configuration"):
        codec_for_chunk(stage)


def test_error_a_chunk_canonical_that_adds_a_nested_declaration() -> None:
    # The codec it adds is one no scope read, so the result would hold a
    # declaration that its `nested` does not.
    def chunk_canonical(
        configuration: AcmeLeveledConfiguration, nested: Nested, chunk: Chunk
    ) -> AcmeLeveledConfiguration:
        added = cast("ZarrV3CodecDeclaration", {"name": "crc32c"})
        return {"codecs": (*configuration["codecs"], added)}

    with pytest.raises(ValueError, match="expected no declaration that the codec did not hold"):
        codec_for_chunk(_leveled(chunk_canonical, LITTLE, GZIP))


def test_error_a_chunk_canonical_that_raises_says_whose_it_is() -> None:
    def chunk_canonical(
        configuration: BytesCodecConfiguration, nested: Nested, chunk: Chunk
    ) -> BytesCodecConfiguration:
        raise KeyError("endian")

    with pytest.raises(KeyError) as raised:
        codec_for_chunk(_stage(_bytes_with(chunk_canonical), CHUNK))
    assert raised.value.__notes__ == ["raised by the chunk_canonical of 'acme.bytes'"]


def test_error_a_chunk_canonical_that_writes_to_the_configuration() -> None:
    def chunk_canonical(
        configuration: BytesCodecConfiguration, nested: Nested, chunk: Chunk
    ) -> BytesCodecConfiguration:
        del configuration["endian"]
        return configuration

    with pytest.raises(TypeError, match="does not support item deletion"):
        codec_for_chunk(_stage(_bytes_with(chunk_canonical), CHUNK))


def test_error_a_chunk_canonical_that_changes_a_nested_declaration() -> None:
    # Each codec of a pipeline the codec contains is simplified for the
    # chunk it receives, so the codec's own `chunk_canonical` leaves it alone.
    def chunk_canonical(
        configuration: AcmeHolderConfiguration, nested: Nested, chunk: Chunk
    ) -> AcmeHolderConfiguration:
        return {"codecs": (cast("ZarrV3CodecDeclaration", BARE),), "types": configuration["types"]}

    holder = ArrayBytesCodecDefinition(
        name="acme.holder",
        configuration=AcmeHolderConfiguration,
        size="dynamic",
        chunk_canonical=chunk_canonical,
    )
    declaration = {"name": "acme.holder", "configuration": {"codecs": [LITTLE], "types": ["uint8"]}}
    codec = resolve(declaration, CodecDefinition, CONTEXT.union(ZarrV3Context(codecs=[holder])))[0]
    assert isinstance(codec, AcceptedDeclaration)
    with pytest.raises(ValueError, match="expected the nested declaration to stay as it is"):
        codec_for_chunk(_stage(codec, CHUNK))


def test_a_chunk_canonical_receives_the_configuration_in_its_simplest_spelling() -> None:
    """`chunk_canonical` is asked after everything else is simplified: the codec's own members are as `canonical` spells them, and each codec of a pipeline it contains is already written for the chunk that one receives."""
    seen: list[str] = []

    def chunk_canonical(
        configuration: ShardingIndexedCodecConfiguration, nested: Nested, chunk: Chunk
    ) -> ShardingIndexedCodecConfiguration:
        seen.append(json_text(cast("JSONValue", configuration)))
        return configuration

    shard = dataclasses.replace(
        SHARDING_INDEXED_CODEC, name="acme.shard", chunk_canonical=chunk_canonical
    )
    declaration = {
        "name": "acme.shard",
        "configuration": {
            "chunk_shape": [2, 1],
            "codecs": [LITTLE],
            "index_codecs": [LITTLE, "crc32c"],
            "index_location": "end",
        },
    }
    codec = resolve(declaration, CodecDefinition, CONTEXT.union(ZarrV3Context(codecs=[shard])))[0]
    written = codec_for_chunk(_stage(codec, _of("uint8")))
    # Each inner value takes one byte, an index value eight, and `end` is the default location.
    simplest: JSONValue = {
        "chunk_shape": [2, 1],
        "codecs": [BARE],
        "index_codecs": [LITTLE, CRC32C],
    }
    assert seen == [json_text(simplest)]
    assert json_text(written) == json_text({"name": "acme.shard", "configuration": simplest})
