"""The types of the v3 chunk key encodings.

For each chunk key encoding: the value and `Literal` type of its name, its configuration
and object forms, the JSON forms its declaration may take, and the constants that spell
its permitted separators.

The module holds types only and imports no definition. Each chunk key encoding's
submodule of `zarr_metadata.v3.chunk_key_encoding` re-exports its names, and holds the
chunk key encoding's definition.
"""

from typing import Final, Literal, NotRequired

from typing_extensions import TypedDict

# default: https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html#chunk-key-encoding

DEFAULT_CHUNK_KEY_ENCODING_NAME: Final = "default"
"""The value of the `name` member of the default chunk key encoding, `"default"`."""

DefaultChunkKeyEncodingName = Literal["default"]
"""Literal type of the `name` member of the default chunk key encoding."""

DefaultChunkKeyEncodingSeparator = Literal["/", "."]
"""Literal type of the `separator` member of the default chunk key encoding.

It permits the same values as `V2ChunkKeyEncodingSeparator`.
"""

DEFAULT_CHUNK_KEY_ENCODING_SEPARATOR: Final = ("/", ".")
"""The permitted values of the `separator` member of the default chunk key encoding.

A tuple of every permitted value. `DEFAULT_CHUNK_KEY_ENCODING_DEFAULT_SEPARATOR` is the
one value that an absent member means.
"""

DEFAULT_CHUNK_KEY_ENCODING_DEFAULT_SEPARATOR: Final[DefaultChunkKeyEncodingSeparator] = "/"
"""The `separator` of a default chunk key encoding whose configuration has none.

"If not specified, `separator` defaults to `/`"
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/chunk-key-encodings/default/index.rst#L27-L29).
"""


class DefaultChunkKeyEncodingConfiguration(TypedDict, closed=True):
    """Configuration for the default chunk key encoding."""

    separator: NotRequired[DefaultChunkKeyEncodingSeparator]
    """The character between the parts of a chunk key: `c/1/23/45` or `c.1.23.45`.

    Absent means `"/"`, the value of `DEFAULT_CHUNK_KEY_ENCODING_DEFAULT_SEPARATOR`.
    """


class DefaultChunkKeyEncodingObject(TypedDict, closed=True):
    """A default chunk key encoding declaration in object form."""

    name: DefaultChunkKeyEncodingName
    """The chunk key encoding's name, `"default"`."""
    configuration: NotRequired[DefaultChunkKeyEncodingConfiguration]
    """The chunk key encoding's parameters.

    Absent means a `separator` of `"/"`.
    """
    must_understand: NotRequired[Literal[True]]
    """Whether a reader that does not know this encoding must refuse the document.

    Absent means `true`, and `true` is the only value. The spec does not permit `false`
    for a chunk key encoding
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1580-L1581).
    """


DefaultChunkKeyEncodingMetadata = DefaultChunkKeyEncodingObject | DefaultChunkKeyEncodingName
"""Every permitted form of a default chunk key encoding declaration.

The alias is `DefaultChunkKeyEncodingObject` or `DefaultChunkKeyEncodingName`. The bare name is
valid because the configuration has no required members.
"""


# v2: https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html#chunk-key-encoding

V2_CHUNK_KEY_ENCODING_NAME: Final = "v2"
"""The value of the `name` member of the v2 chunk key encoding, `"v2"`."""

V2ChunkKeyEncodingName = Literal["v2"]
"""Literal type of the `name` member of the v2 chunk key encoding."""

V2ChunkKeyEncodingSeparator = Literal["/", "."]
"""Literal type of the `separator` member of the v2 chunk key encoding.

It permits the same values as `DefaultChunkKeyEncodingSeparator`.
"""

V2_CHUNK_KEY_ENCODING_SEPARATOR: Final = ("/", ".")
"""The permitted values of the `separator` member of the v2 chunk key encoding.

A tuple of every permitted value. `V2_CHUNK_KEY_ENCODING_DEFAULT_SEPARATOR` is the one
value that an absent member means.
"""

V2_CHUNK_KEY_ENCODING_DEFAULT_SEPARATOR: Final[V2ChunkKeyEncodingSeparator] = "."
"""The `separator` of a v2 chunk key encoding whose configuration has none.

"If not specified, `separator` defaults to `.`"
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/chunk-key-encodings/v2/index.rst#L27-L29).
"""


class V2ChunkKeyEncodingConfiguration(TypedDict, closed=True):
    """Configuration for the v2 chunk key encoding."""

    separator: NotRequired[V2ChunkKeyEncodingSeparator]
    """The character between the parts of a chunk key: `1.23.45` or `1/23/45`.

    Absent means `"."`, the value of `V2_CHUNK_KEY_ENCODING_DEFAULT_SEPARATOR`.
    """


class V2ChunkKeyEncodingObject(TypedDict, closed=True):
    """A v2 chunk key encoding declaration in object form."""

    name: V2ChunkKeyEncodingName
    """The chunk key encoding's name, `"v2"`."""
    configuration: NotRequired[V2ChunkKeyEncodingConfiguration]
    """The chunk key encoding's parameters.

    Absent means a `separator` of `"."`.
    """
    must_understand: NotRequired[Literal[True]]
    """Whether a reader that does not know this encoding must refuse the document.

    Absent means `true`, and `true` is the only value. The spec does not permit `false`
    for a chunk key encoding
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1580-L1581).
    """


V2ChunkKeyEncodingMetadata = V2ChunkKeyEncodingObject | V2ChunkKeyEncodingName
"""Every permitted form of a v2 chunk key encoding declaration.

The alias is `V2ChunkKeyEncodingObject` or `V2ChunkKeyEncodingName`. The bare name is
valid because the configuration has no required members.
"""


__all__ = [
    "DEFAULT_CHUNK_KEY_ENCODING_DEFAULT_SEPARATOR",
    "DEFAULT_CHUNK_KEY_ENCODING_NAME",
    "DEFAULT_CHUNK_KEY_ENCODING_SEPARATOR",
    "V2_CHUNK_KEY_ENCODING_DEFAULT_SEPARATOR",
    "V2_CHUNK_KEY_ENCODING_NAME",
    "V2_CHUNK_KEY_ENCODING_SEPARATOR",
    "DefaultChunkKeyEncodingConfiguration",
    "DefaultChunkKeyEncodingMetadata",
    "DefaultChunkKeyEncodingName",
    "DefaultChunkKeyEncodingObject",
    "DefaultChunkKeyEncodingSeparator",
    "V2ChunkKeyEncodingConfiguration",
    "V2ChunkKeyEncodingMetadata",
    "V2ChunkKeyEncodingName",
    "V2ChunkKeyEncodingObject",
    "V2ChunkKeyEncodingSeparator",
]
