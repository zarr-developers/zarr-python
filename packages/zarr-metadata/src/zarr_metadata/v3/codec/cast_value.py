"""Types and definition of the `cast_value` codec.

See https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/codecs/cast_value/README.md
"""

from collections.abc import Iterator
from typing import Final, Literal

from zarr_metadata._common import JSONValue
from zarr_metadata._json import ValidationProblem, shown
from zarr_metadata.definition._definition import (
    AcceptedDeclaration,
    Nested,
    fill_value_problems,
    without_defaults,
)
from zarr_metadata.v3._definition import (
    ArrayArrayCodecDefinition,
    Chunk,
    NumberClass,
)
from zarr_metadata.v3._types.codec import (
    CAST_OUT_OF_RANGE_MODE,
    CAST_ROUNDING_MODE,
    CAST_VALUE_CODEC_NAME,
    CastOutOfRangeMode,
    CastRoundingMode,
    CastValueCodecConfiguration,
    CastValueCodecMetadata,
    CastValueCodecName,
    CastValueCodecObject,
    ScalarMap,
    ScalarMapEntry,
)
from zarr_metadata.v3.codec._arithmetic import NO_REAL_NUMBERS


def _scalars(
    configuration: CastValueCodecConfiguration, side: Literal["source", "target"]
) -> Iterator[tuple[tuple[str | int, ...], JSONValue]]:
    """Yield each `scalar_map` scalar of one side of the cast, with its location.

    `side` is `"source"` for the data type of the chunk before the cast, and
    `"target"` for the codec's `data_type`. An encode entry maps a source scalar to a
    target scalar. A decode entry maps a target scalar to a source scalar.
    "For encode, the input data type is the array data type before
    casting and the output data type is the target data_type. For decode,
    the input data type is the target data_type and the output data type
    is the array data type before casting"
    (https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/codecs/cast_value/README.md?plain=1#L107-L109).
    """
    scalar_map = configuration.get("scalar_map")
    if scalar_map is None:
        return
    for direction, entries in (
        ("encode", scalar_map.get("encode", ())),
        ("decode", scalar_map.get("decode", ())),
    ):
        at = int((direction == "encode") == (side == "target"))
        for index, entry in enumerate(entries):
            yield ("scalar_map", direction, index, at), entry[at]


def _rules(
    configuration: CastValueCodecConfiguration, nested: Nested
) -> Iterator[ValidationProblem]:
    """Check the target data type, `wrap`, and the target scalars of `scalar_map`.

    The codec "is only defined for data types that model real numbers"
    (https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/codecs/cast_value/README.md?plain=1#L5-L9).
    `wrap` is "Only permitted when data_type is an integral type"
    (https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/codecs/cast_value/README.md?plain=1#L84).
    A scalar of the target type is encoded with its fill value encoding. These rules
    check the target data type as the context read it, by the number class its
    definition declares. The chunk rules check the input data type. If the target
    does not model real numbers, that is the only problem reported for it. A target
    that does not declare its number class is accepted. Nothing is checked when the
    context did not read the target.
    """
    target = nested.get(("data_type",))
    if not isinstance(target, AcceptedDeclaration):
        return
    number_class: NumberClass | None = target.definition.number_class
    written = target.name
    if number_class in NO_REAL_NUMBERS:
        yield ValidationProblem(
            ("data_type",),
            f"expected a data type that models real numbers, got {shown(written)}",
            "invalid_value",
        )
        return
    if configuration.get("out_of_range") == "wrap" and number_class == "floating_point":
        yield ValidationProblem(
            ("out_of_range",),
            f"expected an integral data_type to wrap to, got {shown(written)}",
            "invalid_value",
        )
    for at, scalar in _scalars(configuration, "target"):
        yield from fill_value_problems(target, scalar, at)


def _chunk_rules(
    configuration: CastValueCodecConfiguration, nested: Nested, chunk: Chunk
) -> Iterator[ValidationProblem]:
    """Check the input data type and the source scalars of `scalar_map`.

    "The same ordered procedure applies during decoding, with input and
    output data types swapped"
    (https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/codecs/cast_value/README.md?plain=1#L13).
    The input data type must therefore meet the same requirements as the target data
    type. Nothing is checked when the context did not read the input data type.
    """
    source = chunk.data_type
    if not isinstance(source, AcceptedDeclaration):
        return
    if source.definition.number_class in NO_REAL_NUMBERS:
        yield ValidationProblem(
            (),
            f"expected a chunk of a data type that models real numbers, got {shown(source.name)}",
            "invalid_value",
        )
        return
    for at, scalar in _scalars(configuration, "source"):
        yield from fill_value_problems(source, scalar, at)


def _transition(configuration: CastValueCodecConfiguration, nested: Nested, chunk: Chunk) -> Chunk:
    """Return the chunk with its values cast to the target data type.

    Nothing else changes. The codec "converts (casts) the values of the input array
    to a new data type ... and it leaves all other array properties intact"
    (https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/codecs/cast_value/README.md?plain=1#L3).
    The output data type is the `data_type` declaration as the context read it. If the
    context did not read that declaration, the output data type is unknown.
    """
    return Chunk(chunk.lengths, nested.get(("data_type",)))


CAST_VALUE_CODEC: Final = ArrayArrayCodecDefinition(
    name=CAST_VALUE_CODEC_NAME,
    configuration=CastValueCodecConfiguration,
    canonical=without_defaults(rounding="nearest-even"),
    size="static",
    rules=_rules,
    chunk_rules=_chunk_rules,
    transition=_transition,
)
"""The definition of the `cast_value` codec, an array -> array codec of static size.

The target `data_type` is a nested declaration. It is read in the same context as
the codec, and it becomes the data type of the output chunk.

The target data type and the data type of the chunk the codec encodes must both
model real numbers. `out_of_range: "wrap"` is a problem when the target is a
floating-point type. Each scalar of `scalar_map` must be a valid fill value of the
data type of its side, the source or the target. A data type that the context did
not read, or that does not declare its number class, is not checked against the
first two rules.

Canonical form omits a `rounding` of `nearest-even`. An absent `rounding` describes
the same codec: "If this field is not present, implementations MUST use
`"nearest-even"`"
(https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/codecs/cast_value/README.md?plain=1#L73).
An absent `out_of_range` has a meaning of its own. It has no default.
"""


__all__ = [
    "CAST_OUT_OF_RANGE_MODE",
    "CAST_ROUNDING_MODE",
    "CAST_VALUE_CODEC",
    "CAST_VALUE_CODEC_NAME",
    "CastOutOfRangeMode",
    "CastRoundingMode",
    "CastValueCodecConfiguration",
    "CastValueCodecMetadata",
    "CastValueCodecName",
    "CastValueCodecObject",
    "ScalarMap",
    "ScalarMapEntry",
]
