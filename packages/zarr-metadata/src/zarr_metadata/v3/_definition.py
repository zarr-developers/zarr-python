"""The kinds of definition for Zarr v3 documents, and what reading one needs in v3.

The kinds at the spec's five extension points are:

- `DataTypeDefinition`
- `ChunkGridDefinition`
- `ChunkKeyEncodingDefinition`
- `CodecDefinition`
- `StorageTransformerDefinition`

`ArrayExtraFieldDefinition` and `GroupExtraFieldDefinition` read members the spec does
not define. This module also holds `Chunk`, which describes the chunks a codec receives,
`StorageClass`, which says how a data type's values are stored, and the raw bits name
`r*`. The reading itself is in `zarr_metadata.definition`, which both formats share.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Final,
    Literal,
    NewType,
    TypeAlias,
    TypeGuard,
    cast,
    get_args,
    get_origin,
)

from typing_extensions import TypeAliasType, is_typeddict

from zarr_metadata._json import (
    ValidationProblem,
    is_object,
    is_tuple,
    refine_json,
    with_input,
)
from zarr_metadata._sentinel import UNSET
from zarr_metadata._typed_json import (
    Loc,
    alias_value,
    is_alias,
    is_union,
    problem,
    strip_annotation,
    typeddict_keys,
)
from zarr_metadata.definition._definition import (
    AcceptedDeclaration,
    C,
    Definition,
    Nested,
    Problems,
    ResolvedDeclaration,
    T,
    WithFillValue,
    asked,
    is_declaration,
    no_rules,
    read_only,
    ruled,
)
from zarr_metadata.definition._envelope import Envelope
from zarr_metadata.v3._common import (
    ZarrV3ChunkGridDeclaration,
    ZarrV3ChunkKeyEncodingDeclaration,
    ZarrV3CodecDeclaration,
    ZarrV3DataTypeDeclaration,
    ZarrV3StaticCodecDeclaration,
    ZarrV3StorageTransformerDeclaration,
)
from zarr_metadata.v3._envelope import ZarrV3Envelope
from zarr_metadata.v3._types.codec import BYTES_CODEC_NAME, BytesCodecObject
from zarr_metadata.v3.array import ZarrV3ArrayMetadataJSON
from zarr_metadata.v3.group import ZarrV3GroupMetadataJSON

if TYPE_CHECKING:
    from zarr_metadata._common import JSONValue


def unknown_lengths(configuration: object, nested: object, shape: tuple[int, ...]) -> Lengths:
    """Return unknown chunk lengths along each axis of an array.

    This is the default `chunk_lengths` of a `ChunkGridDefinition`, for a grid that does
    not declare its chunk lengths.

    Parameters
    ----------
    configuration : object
        Ignored.
    nested : object
        Ignored.
    shape : tuple of int
        The shape of the array.

    Returns
    -------
    Lengths
        None for each axis of `shape`.
    """
    return (None,) * len(shape)


def unknown_chunk(*_: object) -> Chunk:
    """Return a chunk with nothing known about it.

    This is the default `transition` of an `ArrayArrayCodecDefinition`, for a codec that
    does not declare its output.

    Parameters
    ----------
    *_ : object
        Ignored.

    Returns
    -------
    Chunk
        `Chunk()`.
    """
    return Chunk()


def no_pipelines(*_: object) -> Mapping[str, Chunk]:
    """Return an empty mapping, the pipelines of a codec that contains none.

    This is the default `pipelines` of an `ArrayCodecDefinition`.

    Parameters
    ----------
    *_ : object
        Ignored.

    Returns
    -------
    Mapping of str to Chunk
        An empty mapping.
    """
    return {}


def unchanged_for_chunk(configuration: T, nested: object, chunk: object) -> T:
    """Return `configuration` itself.

    This is the default `chunk_canonical` of an `ArrayCodecDefinition`, for a codec
    whose configuration means the same for every chunk it receives.

    Parameters
    ----------
    configuration : T
        The configuration of the codec.
    nested : object
        Ignored.
    chunk : object
        Ignored.

    Returns
    -------
    T
        `configuration`, the same object.
    """
    return configuration


StorageClass = Literal["single_byte", "multi_byte", "variable_length"]
"""How a data type's values are stored.

- `single_byte`: in single bytes. A value is one byte or several (a `uint8`, a struct of
  `int8` fields, a byte string of fixed length) and has no byte order.
- `multi_byte`: in several bytes at a time. Such a number is stored in a byte order, set
  by the `endian` of the `bytes` codec.
- `variable_length`: each value in as many bytes as it needs. Such a data type needs its
  own codec.
"""


STORAGE_CLASSES: Final[tuple[StorageClass, ...]] = get_args(StorageClass)
"""The values of `StorageClass`.

`storage_of` checks the result of a definition's `storage` against them.
"""


def single_byte(*_: object) -> StorageClass:
    """Return `"single_byte"`, the storage of a data type made of single bytes.

    Byte order does not apply to such a data type. `uint8` is one. Use this function as
    the `storage` of a `DataTypeDefinition`.

    Parameters
    ----------
    *_ : object
        Ignored.

    Returns
    -------
    StorageClass
        `"single_byte"`.
    """
    return "single_byte"


def multi_byte(*_: object) -> StorageClass:
    """Return `"multi_byte"`, the storage of a data type with multi-byte numbers.

    Byte order applies to such a data type. `int16` is one. Use this function as the
    `storage` of a `DataTypeDefinition`.

    Parameters
    ----------
    *_ : object
        Ignored.

    Returns
    -------
    StorageClass
        `"multi_byte"`.
    """
    return "multi_byte"


def variable_length(*_: object) -> StorageClass:
    """Return `"variable_length"`, the storage of a data type whose values vary in size.

    `string` is such a data type. Use this function as the `storage` of a
    `DataTypeDefinition`.

    Parameters
    ----------
    *_ : object
        Ignored.

    Returns
    -------
    StorageClass
        `"variable_length"`.
    """
    return "variable_length"


def unknown_storage(*_: object) -> None:
    """Return None, the storage of a data type that does not declare it.

    This is the default `storage` of a `DataTypeDefinition`.

    Parameters
    ----------
    *_ : object
        Ignored.
    """


NumberClass = Literal["integral", "floating_point", "complex", "non_numeric"]
"""The kind of numbers a data type's values are.

- `integral`: integers.
- `floating_point`: floating-point numbers.
- `complex`: complex numbers.
- `non_numeric`: every other kind of value. These are truth values, times, text, byte
  strings, records and lists, and a value that may be missing, such as an optional
  integer.

A record or a list of numbers, or an optional number, holds numbers but is not one. The
codecs that read the number class treat it as they treat text.

A codec that is defined only for some kinds of numbers reads this. For example,
`cast_value` "is only defined for data types that model real numbers: floating-point and
integral data types"
(https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/codecs/cast_value/README.md?plain=1#L5-L9),
and its `wrap` mode is "Only permitted when data_type is an integral type"
(https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/codecs/cast_value/README.md?plain=1#L84).
"""


def little_endian_bytes_codec(*_: object) -> BytesCodecObject:
    """Return the `bytes` codec with little `endian`.

    This is the default `array_bytes_codec_default` of a `DataTypeDefinition`. The codec
    encodes values of any fixed size.

    Parameters
    ----------
    *_ : object
        Ignored.

    Returns
    -------
    BytesCodecObject
        The declaration `{"name": "bytes", "configuration": {"endian": "little"}}`.
    """
    return {"name": BYTES_CODEC_NAME, "configuration": {"endian": "little"}}


RAW_BYTES_NAME: Final = "r*"
"""The name raw bits are filed under, `r*`.

A document writes `r` followed by the size in bits (`r8`, `r16`). Raw bits are the only
data type whose name encodes its configuration. `filed_under` reads such a name as `r*`
with the size as its configuration. `r*` is the notation of the spec's table of data
types, and no document uses it as a name
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/data-types/index.rst#L46-L47).
"""


RAW_BYTES_NAME_PATTERN: Final = re.compile(r"r([0-9]{1,100})")
"""A pattern for a raw bits name, which is `r` followed by a size in bits.

Match it against the whole name. The size has up to a hundred digits, whether or not the
spec allows the size. A size the spec does not allow (`r0`, `r12`) is still raw bits. It
is reported as a bad size, not treated as an unclaimed extension.

Only ASCII digits match. `\\d` would also match every other Unicode decimal digit. Then
`r\uff11\uff16` would be read as sixteen bits, and a third-party name spelled that way
would be mistaken for raw bits.

A hundred digits is more than any real size. `r` followed by more digits than that is an
ordinary name. The spec allows such a name, and raw bits do not claim it.
"""


@dataclass(frozen=True, slots=True, kw_only=True)
class ZarrV3DataTypeEnvelope(ZarrV3Envelope):
    """The envelope of a Zarr v3 data type, whose raw bits names encode the size."""

    def filed_under(self, name: str) -> tuple[str | None, dict[str, JSONValue] | None]:
        if name == RAW_BYTES_NAME:
            return None, None
        written = RAW_BYTES_NAME_PATTERN.fullmatch(name)
        if written is not None:
            return RAW_BYTES_NAME, {"bits": int(written.group(1))}
        return name, None

    def declaration_json(self, name: str, configuration: Mapping[str, JSONValue]) -> JSONValue:
        # A data type with nothing to configure is written as its bare name,
        # which is how core data types have been written since Zarr v3.0.
        if len(configuration) != 0:
            return {"name": name, "configuration": configuration}
        return name


@dataclass(frozen=True, kw_only=True, slots=True, repr=False)
class DataTypeDefinition(WithFillValue[C], kind=True, format=3):
    """The definition of a Zarr v3 data type, and of the fill value of its arrays.

    The fill value attributes are those of `WithFillValue`. A data type that does not
    declare `fill_value` accepts any JSON as a fill value.

    `fill_value_canonical` decides which fill values are the same value. For example,
    `"NaN"` and `"0x7fc00000"` are the same `float32`, and `0.0` and `-0.0` are two
    different values. A data type that does not declare it has one spelling per value,
    the value as written.

    The `non_finite_fill_value` repair of `repair_node_metadata_v3` calls
    `fill_value_named` on a fill value the rules refuse. It undoes a writer that wrote a
    non-finite number as a bare token. A data type that does not declare it gives a
    non-finite number no other spelling.

    A declaration with an empty configuration is written as its bare name, such as
    `"int8"`.

    Raises
    ------
    TypeError
        If `number_class` is not a `NumberClass` or None. If `name` is how a document
        writes raw bits of one size, such as `r16`. That name is read as `r*`, and the
        definition would never be used. Also in every case `WithFillValue` lists.
    """

    _envelope: ClassVar[Envelope] = ZarrV3DataTypeEnvelope(may_be_ignored=False)
    label: ClassVar[str] = "data type"
    """The name of the kind in error messages, `"data type"`."""
    declaration_aliases: ClassVar[tuple[TypeAliasType, ...]] = (ZarrV3DataTypeDeclaration,)
    """The declaration alias for a member that holds a data type.

    `ZarrV3DataTypeDeclaration` annotates such a member of a configuration.
    """

    def _carrying_name(self, configuration: Mapping[str, JSONValue]) -> str | None:
        if self.name != RAW_BYTES_NAME or "bits" not in configuration:
            return None
        return f"r{configuration['bits']}"

    storage: Callable[[C, Nested], StorageClass | None] = unknown_storage
    """A function that returns how the values are stored, or None when unknown.

    It is called with the configuration and the nested declarations as the context read
    them. A struct's storage depends on its field types. The `bytes` codec reads the
    storage to decide whether the data type needs an `endian`. Multi-byte numbers need
    one. Defaults to `unknown_storage`, which returns None. Read it with `storage_of`,
    which checks the result.
    """
    array_bytes_codec_default: Callable[[C, Nested], ZarrV3CodecDeclaration] = (
        little_endian_bytes_codec
    )
    """A function that returns the array -> bytes codec of an array built without one.

    It is called with the same arguments as `storage`. A model's `create_default` uses
    the codec for a document built without codecs. For example, `string` gives
    `vlen-utf8`. Defaults to `little_endian_bytes_codec`, which encodes values of any
    fixed size. A data type whose values vary in size declares its own. Read it with
    `default_array_bytes_codec`, which checks that the result is JSON.
    """
    number_class: NumberClass | None = None
    """The kind of numbers the values are, such as `"integral"` for `int8`.

    None when unknown, which is the default. It is a plain value, the same for every
    configuration of the data type. A codec that is defined only for some kinds of
    numbers reads it. For example, `cast_value` accepts only data types that model real
    numbers. Such a codec accepts a data type whose number class is unknown.
    """

    def _refusal(self) -> str | None:
        number_class = cast("object", self.number_class)
        if number_class is not None and number_class not in get_args(NumberClass):
            return (
                f"{self.name!r}: number_class is one of {get_args(NumberClass)!r} or None, "
                f"got {number_class!r}"
            )
        if RAW_BYTES_NAME_PATTERN.fullmatch(self.name) is not None:
            return (
                f"{self.name!r} is how a document writes raw bits of one size, which read as "
                f"{RAW_BYTES_NAME!r}; to read raw bits your own way, define {RAW_BYTES_NAME!r}"
            )
        # Use the explicit form, not bare `super()`, because a dataclass
        # with slots is rebuilt.
        return super(DataTypeDefinition, self)._refusal()


@dataclass(frozen=True, kw_only=True, slots=True, repr=False)
class ChunkGridDefinition(Definition[C], kind=True, format=3):
    """The definition of a chunk grid, and the array shapes it fits.

    `shape_rules` checks the grid against the shape of an array. `chunk_lengths` gives
    the lengths of the grid's chunks. `chunk_grid_lengths` calls both.
    """

    _envelope: ClassVar[Envelope] = ZarrV3Envelope(may_be_ignored=False)
    label: ClassVar[str] = "chunk grid"
    """The name of the kind in error messages, `"chunk grid"`."""
    declaration_aliases: ClassVar[tuple[TypeAliasType, ...]] = (ZarrV3ChunkGridDeclaration,)
    """The declaration alias for a member that holds a chunk grid.

    `ZarrV3ChunkGridDeclaration` annotates such a member of a configuration.
    """

    shape_rules: Callable[[C, Nested, tuple[int, ...]], Iterable[ValidationProblem]] = no_rules
    """A function that yields each problem with this grid over an array's shape.

    It is called with the configuration, the nested declarations as the context read
    them, and the shape of the array. Each problem is located in the configuration.
    Examples are a dimension with no chunk length, and chunks that do not cover the
    dimension. Defaults to `no_rules`, for a grid that fits every shape.
    """
    chunk_lengths: Callable[[C, Nested, tuple[int, ...]], Lengths] = unknown_lengths
    """A function that returns the lengths of the grid's chunks along each axis.

    It is called with the same arguments as `shape_rules`, and only for a grid that the
    shape rules accept. The first codec of the array's pipeline receives chunks of these
    lengths. A regular grid has one length per axis. A rectilinear grid has every length
    it lists. An axis whose lengths are unknown is None. Defaults to `unknown_lengths`,
    which returns None for every axis. Read it with `chunk_grid_lengths`, which checks
    the result.
    """


@dataclass(frozen=True, kw_only=True, slots=True, repr=False)
class ChunkKeyEncodingDefinition(Definition[C], kind=True, format=3):
    """The definition of a chunk key encoding, such as `default` or `v2`.

    It adds no fields to `Definition`.
    """

    _envelope: ClassVar[Envelope] = ZarrV3Envelope(may_be_ignored=False)
    label: ClassVar[str] = "chunk key encoding"
    """The name of the kind in error messages, `"chunk key encoding"`."""
    declaration_aliases: ClassVar[tuple[TypeAliasType, ...]] = (ZarrV3ChunkKeyEncodingDeclaration,)
    """The declaration alias for a member that holds a chunk key encoding.

    `ZarrV3ChunkKeyEncodingDeclaration` annotates such a member of a configuration.
    """


CodecKind = Literal["array_array", "array_bytes", "bytes_bytes"]
"""Where a codec sits in a pipeline, by what it receives and returns.

One of `array_array`, `array_bytes` and `bytes_bytes`. A pipeline puts its codecs in
that order.
"""


CodecSize = Literal["static", "dynamic"]
"""Whether the size of a codec's output is determined by the size of its input.

- `static`: it is. For example, `bytes` writes each element at its width, and `crc32c`
  adds four bytes.
- `dynamic`: the size depends on the values. Every compressor is dynamic.
"""


@dataclass(frozen=True, kw_only=True, slots=True, repr=False)
class CodecDefinition(Definition[C], ABC, kind=True, format=3):
    """The definition of a codec, with its place in a pipeline and its output size.

    This class holds what every codec declares, and is not built itself. Build a codec
    from one of its three subclasses: `ArrayArrayCodecDefinition`,
    `ArrayBytesCodecDefinition` or `BytesBytesCodecDefinition`. The subclass fixes
    `kind`, which decides where the codec may sit in a pipeline. An
    `ArrayCodecDefinition` receives an array and declares rules for the chunk it
    receives. A bytes -> bytes codec receives bytes and declares nothing about them.

    Raises
    ------
    TypeError
        If `size` is not a `CodecSize`. Also in every case `Definition` lists.
    """

    _envelope: ClassVar[Envelope] = ZarrV3Envelope(may_be_ignored=True)
    label: ClassVar[str] = "codec"
    """The name of the kind in error messages, `"codec"`."""
    declaration_aliases: ClassVar[tuple[TypeAliasType, ...]] = (
        ZarrV3CodecDeclaration,
        ZarrV3StaticCodecDeclaration,
    )
    """The declaration aliases for a member that holds a codec.

    They annotate such a member of a configuration. `ZarrV3CodecDeclaration` admits any
    codec. `ZarrV3StaticCodecDeclaration` admits only codecs of static size.
    """

    size: CodecSize
    """Whether the size of the codec's output is determined by the size of its input.

    See `CodecSize`. It is required. A codec of dynamic size is a problem in a member
    that takes only codecs of static size.
    """

    @property
    @abstractmethod
    def kind(self) -> CodecKind:
        """What the codec receives and returns, one of `CodecKind`.

        Each subclass fixes it. It decides where the codec may sit in a pipeline.
        """

    def _refusal(self) -> str | None:
        size: object = self.size
        if size not in get_args(CodecSize):
            return f"{self.name!r}: size is one of {get_args(CodecSize)!r}, got {size!r}"
        return None

    @classmethod
    def _alias_problems(
        cls, alias: TypeAliasType, definition: Definition[Any], loc: Loc
    ) -> Problems:
        """Return the problem with a codec of dynamic size in a static-size member.

        Parameters
        ----------
        alias : TypeAliasType
            The declaration alias that annotates the member holding the declaration.
        definition : Definition
            The definition that claims the declaration.
        loc : Loc
            The location of the declaration.

        Returns
        -------
        Problems
            One `invalid_value` problem at `loc` when `alias` is
            `ZarrV3StaticCodecDeclaration` and `definition` is a codec of dynamic size.
            Empty otherwise.
        """
        if alias not in STATIC_SIZE_ALIASES:
            return ()
        if not isinstance(definition, CodecDefinition) or definition.size == "static":
            return ()
        return problem(
            loc,
            f"{definition.name!r} is a codec of dynamic size, and only codecs of static size "
            "may be used here",
            "invalid_value",
        )


@dataclass(frozen=True, kw_only=True, slots=True, repr=False)
class ArrayCodecDefinition(CodecDefinition[C]):
    """The definition of a codec that receives an array.

    This is the base of the array -> array and array -> bytes codecs, and is not built
    itself. Build a codec from `ArrayArrayCodecDefinition` or
    `ArrayBytesCodecDefinition`.

    Each function attribute is called with the configuration, the nested declarations as
    the context read them, and a `Chunk` that describes the codec's input. `chunk_rules`
    checks only the parts of a chunk that are known, and `chunk_canonical` simplifies
    only by them. A chunk with nothing known about it, `Chunk()`, causes no problem and
    leaves every configuration as it is.
    """

    chunk_rules: Callable[[C, Nested, Chunk], Iterable[ValidationProblem]] = no_rules
    """A function that yields each problem with this codec for a given input chunk.

    Each problem is located in the configuration. A problem at `()` is about the codec
    as a whole, such as an input it cannot encode, and is reported at the codec. For
    example, a `bytes` codec without `endian` that receives a multi-byte data type is a
    problem. Defaults to `no_rules`.

    The spec says that a codec computes its output from the shape and data type of its
    input, and "If the decoded_representation_type is not supported, this algorithm must
    fail with an error"
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L987-L994).
    """
    chunk_canonical: Callable[[C, Nested, Chunk], C] = unchanged_for_chunk
    """A function that returns the simplest equivalent configuration for a chunk.

    Two spellings of a configuration can mean the same thing for one chunk and different
    things for another. For example, the `endian` of a `bytes` codec changes nothing
    when each value takes one byte, and is required when a value takes several.
    `canonical` receives the configuration alone and cannot reduce such spellings to
    one.

    The function is called only for a codec that the chunk rules find no problem with,
    and that holds no refused declaration at any depth. The simplest spelling for a
    chunk is computed in this order:

    1. Each nested declaration is written in its simplest spelling. Each codec of a
       contained pipeline is simplified for the chunk it receives.
    2. `canonical` simplifies the codec's own members.
    3. `chunk_canonical` receives that configuration. It simplifies only the codec's own
       members, and must keep each nested declaration as given.
    4. `canonical` simplifies the result.

    The function returns its argument when there is nothing to simplify. Its result must
    be the simplest spelling. Called with its own result as `canonical` spells it, the
    function must change nothing. A result that is not a configuration raises
    `TypeError`. A result that the definition or the chunk rules do not accept, or that
    changes or adds a nested declaration, raises `ValueError`. Defaults to
    `unchanged_for_chunk`. `codec_for_chunk` writes the codec of a `Stage` in this
    spelling.
    """
    pipelines: Callable[[C, Nested, Chunk], Mapping[str, Chunk]] = no_pipelines
    """A function that returns the chunk each contained pipeline receives.

    Given the codec's input chunk, it returns the chunk that the first codec of each
    pipeline receives, keyed by the configuration member that holds the pipeline. For
    example, a shard's inner codecs receive its inner chunks, and its index codecs
    receive the shard index. It is called whatever the chunk rules found, and must
    return only what is true in either case.

    The result must map member names to `Chunk` instances, and each named member must
    hold a list of codec declarations. Otherwise reading the pipeline raises
    `TypeError`. Defaults to `no_pipelines`, for a codec that contains no pipeline.
    """


@dataclass(frozen=True, kw_only=True, slots=True, repr=False)
class ArrayArrayCodecDefinition(ArrayCodecDefinition[C]):
    """The definition of an array -> array codec, such as `transpose`.

    It declares its output with `transition`.
    """

    transition: Callable[[C, Nested, Chunk], Chunk] = unknown_chunk
    """A function that returns the chunk the next codec receives.

    It is called with the configuration, the nested declarations as the context read
    them, and the chunk this codec receives. For example, `transpose` permutes the axes,
    and `cast_value` changes the data type. It is called for every input chunk, whatever
    the chunk rules found, and must return only what is true in either case. For
    example, a `transpose` whose `order` has the wrong number of axes passes on unknown
    lengths. Defaults to `unknown_chunk`, which returns a chunk with nothing known about
    it.
    """

    @property
    def kind(self) -> CodecKind:
        """The kind `"array_array"`.

        The codec sits before the array -> bytes codec, and passes an array on.
        """
        return "array_array"


@dataclass(frozen=True, kw_only=True, slots=True, repr=False)
class ArrayBytesCodecDefinition(ArrayCodecDefinition[C]):
    """The definition of an array -> bytes codec, such as `bytes`.

    It is the one codec of a pipeline that turns the array into bytes.
    """

    @property
    def kind(self) -> CodecKind:
        """The kind `"array_bytes"`.

        The codec turns the array into bytes, exactly once in a pipeline.
        """
        return "array_bytes"


@dataclass(frozen=True, kw_only=True, slots=True, repr=False)
class BytesBytesCodecDefinition(CodecDefinition[C]):
    """The definition of a bytes -> bytes codec, such as `gzip`.

    It receives bytes, which have no shape or data type. It declares nothing about its
    input.
    """

    @property
    def kind(self) -> CodecKind:
        """The kind `"bytes_bytes"`.

        The codec sits after the array -> bytes codec.
        """
        return "bytes_bytes"


@dataclass(frozen=True, kw_only=True, slots=True, repr=False)
class StorageTransformerDefinition(Definition[C], kind=True, format=3):
    """The definition of a storage transformer.

    It adds no fields to `Definition`.
    """

    _envelope: ClassVar[Envelope] = ZarrV3Envelope(may_be_ignored=True)
    label: ClassVar[str] = "storage transformer"
    """The name of the kind in error messages, `"storage transformer"`."""
    declaration_aliases: ClassVar[tuple[TypeAliasType, ...]] = (
        ZarrV3StorageTransformerDeclaration,
    )
    """The declaration alias for a member that holds a storage transformer.

    `ZarrV3StorageTransformerDeclaration` annotates such a member of a configuration.
    """


@dataclass(frozen=True, slots=True)
class ExtraFieldEnvelope(Envelope):
    """The envelope of a v3 extra field: the member alone, `{name: value}`.

    The name is the member's name and the configuration is the member's value. The
    declaration is located at the member, where the value is.
    """

    spec_members: frozenset[str]
    """The names of the members the spec defines in the document."""

    def name_problem(self, name: str, at: Loc) -> ValidationProblem | None:
        # No registry names extra fields, so any key the spec does not
        # define may name one.
        if name in self.spec_members:
            return ValidationProblem(
                at, f"{name!r} is a member the spec defines, not an extra field", "invalid_value"
            )
        return None

    def named_configuration(
        self, value: object
    ) -> tuple[str | None, Mapping[str, object] | None, Problems]:
        # A member whose value is not an object has no configuration. Only
        # a definition that claims the member reads it, and `refined`
        # keeps it from being read then.
        if not is_object(value) or len(value) != 1:
            return None, None, ()
        ((name, configuration),) = value.items()
        if not isinstance(name, str):
            return None, None, ()
        if not is_object(configuration):
            return name, None, ()
        # Passed on as written, so the configuration's checker reports a key
        # that is not a string, as for any declaration.
        return name, cast("Mapping[str, object]", configuration), ()

    def problems(self, value: object, loc: Loc = ()) -> Problems:
        name = self.named_configuration(value)[0]
        if name is None:
            return (
                ValidationProblem(
                    (), "expected a member, as an object with one string key", "invalid_type"
                ),
            )
        bad = self.name_problem(name, ())
        return () if bad is None else (bad,)

    def must_understand(self, json: JSONValue | UNSET) -> bool:
        # The member's value says it.
        configuration = self.named_configuration(json)[1]
        return configuration is None or configuration.get("must_understand") is not False

    def refined(
        self, data: object, loc: Loc, *, claimed: bool
    ) -> tuple[JSONValue | UNSET, Problems]:
        # The member's value is at the member's location, `loc`: the
        # checks that read it decide what it may hold. A claimed member's value must be an object, or no
        # definition can read it.
        name = self.named_configuration(data)[0]
        if name is None or not is_object(data):
            refined, found = refine_json(data, loc)
            return (UNSET if len(found) != 0 else refined), ()
        if claimed and not is_object(data[name]):
            return UNSET, (ValidationProblem(loc, "expected an object", "invalid_type"),)
        value, found = refine_json(data[name], loc)
        return (UNSET if len(found) != 0 else {name: value}), ()

    def input_value(self, data: object) -> object:
        # `data` is the synthetic `{name: value}` member wrapper, while `loc`
        # points to `value`. Unwrap so `with_input` locates nested problems in
        # `value` rather than failing lookup or attaching the wrapper dict.
        name = self.named_configuration(data)[0]
        if name is None or not is_object(data):
            return data
        return data[name]

    def not_json(self, data: object, loc: Loc) -> Problems:
        # As `refined` refines it: the member's value, at the member's
        # location.
        name = self.named_configuration(data)[0]
        if name is None or not is_object(data):
            return refine_json(data, loc)[1]
        return refine_json(data[name], loc)[1]

    def unread(self, data: object, json: JSONValue | UNSET, loc: Loc) -> Problems:
        # A member nothing claims is not interpreted, like attributes: it
        # need only be JSON, which `refined` found it is unless `json` is
        # `UNSET`. A value that is not a member at all has one problem,
        # which the envelope check reports.
        if json is not UNSET or self.named_configuration(data)[0] is None:
            return ()
        return self.not_json(data, loc)

    def declaration_json(self, name: str, configuration: Mapping[str, JSONValue]) -> JSONValue:
        return {name: configuration}

    def unclaimed_json(
        self, json: JSONValue, name: str, configuration: Mapping[str, JSONValue]
    ) -> JSONValue:
        # A member no definition claims is written as it is, whatever its
        # value; only a definition reads it as an object.
        return json

    def in_configuration(self, loc: Loc, place: Loc) -> Loc:
        return (*loc, *place)

    def name_loc(self, loc: Loc) -> Loc:
        return loc


@dataclass(frozen=True, kw_only=True, slots=True, repr=False)
class ExtraFieldDefinition(Definition[C]):
    """The definition of an extra field, a v3 document member the spec does not define.

    The definition's name is the member's name, and its configuration is the member's
    value. A definition reads a member whose value is an object.

    This class is not a kind. `ArrayExtraFieldDefinition` and
    `GroupExtraFieldDefinition` are, because one name may mean different things in an
    array document and in a group document.

    An extra field is not one of the spec's extension points, and no registry lists the
    names of extra fields. Any name the spec does not define may name one. As a
    declaration it is written as the member alone, `{name: value}`, and it is located at
    the member.

    A member that no definition in the context claims is not read. A reader keeps it as
    written, and lists it in `must_understand_fields` unless its `must_understand` is
    false.

    The spec lets every extension field carry `"must_understand": false`. It tells a
    reader that does not understand the member that it may ignore it. The configuration
    must therefore take `must_understand` as a boolean that may be `False`, as a
    declared member or through `extra_items`.

    Raises
    ------
    TypeError
        If `configuration` does not take `must_understand` as a boolean that may be
        `False`. If `name` is a member the spec defines, such as an array's `shape`.
        Also in every case `Definition` lists.
    """

    spec_members: ClassVar[frozenset[str]] = frozenset()
    """The names of the members the spec defines in the document.

    No extra field has one of them as its name. Empty here. Each kind sets it.
    """

    def _refusal(self) -> str | None:
        if not is_typeddict(self.configuration):
            return None
        try:
            takes = _takes_the_waiver(self.configuration)
        except TypeError as error:
            # Name the member, as the checker names a member it cannot read.
            keys = typeddict_keys(self.configuration)
            member = "must_understand" if "must_understand" in keys.members else "extra_items"
            return f"{self.name!r}: {self.configuration.__name__}.{member}: {error}"
        if not takes:
            return (
                f"{self.name!r}: expected a configuration that takes must_understand as a "
                "boolean that may be false, which the spec lets every extension field carry; "
                f"{self.configuration.__name__} does not"
            )
        return None


def _takes_the_waiver(configuration: type) -> bool:
    """Return whether a TypedDict takes the spec's `"must_understand": false`.

    Parameters
    ----------
    configuration : type
        A TypedDict.

    Returns
    -------
    bool
        True when the type of `must_understand` admits `False` and only booleans. That
        type is the one the declared member has, or `extra_items` when the member is not
        declared.

    Raises
    ------
    TypeError
        If that type holds an alias that names something not defined.
    """
    keys = typeddict_keys(configuration)
    declared = keys.members.get("must_understand")
    booleans = _booleans(keys.extra_items if declared is None else declared[0], frozenset())
    return booleans is not None and False in booleans


def _booleans(annotation: object, seen: frozenset[object]) -> frozenset[bool] | None:
    """Return the booleans an annotation admits, or None if it admits anything else.

    The annotation is read through its aliases, `NewType`s, unions and `Literal`s.

    Parameters
    ----------
    annotation : object
        The annotation to read.
    seen : frozenset of object
        The aliases and `NewType`s already entered. One that refers to itself adds
        nothing.

    Returns
    -------
    frozenset of bool or None
        The booleans admitted, when the annotation admits only booleans. None otherwise.

    Raises
    ------
    TypeError
        If an alias names something not defined.
    """
    inner = strip_annotation(annotation)[0]
    if isinstance(inner, NewType) or is_alias(inner):
        if inner in seen:
            # An alias that refers to itself adds nothing it has not already.
            return frozenset()
        if isinstance(inner, NewType):
            return _booleans(inner.__supertype__, seen | {inner})
        # An alias that names what is not defined raises `TypeError` here,
        # which says so, as the definition's constructor does for it.
        return _booleans(alias_value(inner), seen | {inner})
    if inner is bool:
        return frozenset({True, False})
    if get_origin(inner) is Literal:
        values = get_args(inner)
        return frozenset(values) if all(isinstance(value, bool) for value in values) else None
    if not is_union(inner):
        return None
    admitted: set[bool] = set()
    for branch in get_args(inner):
        found = _booleans(branch, seen)
        if found is None:
            return None
        admitted |= found
    return frozenset(admitted)


@dataclass(frozen=True, kw_only=True, slots=True, repr=False)
class ArrayExtraFieldDefinition(ExtraFieldDefinition[C], kind=True, format=3):
    """The definition of an extra field of a v3 array document.

    The field is a member the spec does not define, read by its name.
    """

    label: ClassVar[str] = "array extra field"
    """The name of the kind in error messages, `"array extra field"`."""
    spec_members: ClassVar[frozenset[str]] = frozenset(
        typeddict_keys(ZarrV3ArrayMetadataJSON).members
    )
    """The names of the members the spec defines in an array document.

    They are the keys of `ZarrV3ArrayMetadataJSON`. No extra field has one of them as
    its name.
    """
    _envelope: ClassVar[Envelope] = ExtraFieldEnvelope(spec_members)


@dataclass(frozen=True, kw_only=True, slots=True, repr=False)
class GroupExtraFieldDefinition(ExtraFieldDefinition[C], kind=True, format=3):
    """The definition of an extra field of a v3 group document.

    The field is a member the spec does not define, read by its name.
    `consolidated_metadata` is one.
    """

    label: ClassVar[str] = "group extra field"
    """The name of the kind in error messages, `"group extra field"`."""
    spec_members: ClassVar[frozenset[str]] = frozenset(
        typeddict_keys(ZarrV3GroupMetadataJSON).members
    )
    """The names of the members the spec defines in a group document.

    They are the keys of `ZarrV3GroupMetadataJSON`. No extra field has one of them as
    its name.
    """
    _envelope: ClassVar[Envelope] = ExtraFieldEnvelope(spec_members)


STATIC_SIZE_ALIASES: Final[frozenset[TypeAliasType]] = frozenset({ZarrV3StaticCodecDeclaration})
"""The declaration aliases whose codec must be of static size."""


Lengths: TypeAlias = tuple[frozenset[int] | None, ...]
"""Every chunk length along each axis of an array.

Each axis has a frozenset of lengths, because the lengths of a rectilinear grid differ.
An axis whose lengths are unknown is None.
"""


@dataclass(frozen=True, slots=True)
class Chunk:
    """What is known of the chunks a codec receives.

    It holds the lengths the chunks take along each axis, and their data type. One
    `Chunk` describes every chunk the codec receives.

    Unknown parts are None. This includes the lengths along an axis that the grid does
    not declare, and every part of the output of a codec that does not declare its
    output. A data type declaration that is unclaimed or refused is kept as written, and
    also says nothing about the values. A codec's chunk rules check only what is known.
    A chunk with nothing known about it, `Chunk()`, never causes a problem.

    Raises
    ------
    TypeError
        If `lengths` is neither None nor a tuple with a frozenset of integers or None
        per axis. If `data_type` is neither None nor a declaration that a context
        resolved as a data type.
    """

    lengths: Lengths | None = None
    """The chunk lengths along each axis, or None when the number of axes is unknown."""
    data_type: ResolvedDeclaration[DataTypeDefinition[Any]] | None = None
    """The data type declaration of the values, resolved in a context.

    The declaration is accepted, unclaimed or refused. None when the data type is
    unknown. For example, it is None in the chunk received from a codec that does not
    declare its output.
    """

    def __post_init__(self) -> None:
        lengths = cast("object", self.lengths)
        if lengths is not None and not _is_lengths(lengths):
            msg = f"a chunk's lengths are a frozenset of integers or None per axis, got {lengths!r}"
            raise TypeError(msg)
        data_type = cast("object", self.data_type)
        if data_type is not None and not _is_data_type_declaration(data_type):
            msg = (
                f"a chunk's data type is a data type declaration a context read, got {data_type!r}"
            )
            raise TypeError(msg)

    @property
    def rank(self) -> int | None:
        """The number of axes, or None when unknown."""
        return None if self.lengths is None else len(self.lengths)


def _is_data_type_declaration(value: object) -> bool:
    """Return whether a context resolved `value` as a data type declaration."""
    return is_declaration(value) and value.read_as is DataTypeDefinition


def _is_lengths(value: object) -> TypeGuard[Lengths]:
    """Return whether `value` is a tuple with a frozenset of integers or None per axis.

    A boolean is not an integer here.
    """
    if not is_tuple(value):
        return False
    for axis in value:
        if axis is None:
            continue
        if not isinstance(axis, frozenset) or not all(
            isinstance(length, int) and not isinstance(length, bool)
            for length in cast("frozenset[object]", axis)
        ):
            return False
    return True


def storage_of(data_type: ResolvedDeclaration[DataTypeDefinition[Any]]) -> StorageClass | None:
    """Return how the values of a data type are stored.

    The definition's `storage` is the extension author's code. If it raises an
    exception, a note is added that names the data type.

    Parameters
    ----------
    data_type : ResolvedDeclaration
        A data type declaration resolved in a context.

    Returns
    -------
    StorageClass or None
        The storage class. None when the declaration is unclaimed or refused, or when
        its definition declares no storage.

    Raises
    ------
    TypeError
        If the definition's `storage` returns anything other than a storage class or
        None.
    """
    if not isinstance(data_type, AcceptedDeclaration):
        return None
    definition, configuration = data_type.definition, data_type.configuration
    found = asked(
        definition,
        "storage",
        lambda: cast("object", definition.storage(read_only(configuration), data_type.nested)),
    )
    if found is not None and found not in STORAGE_CLASSES:
        msg = (
            f"{definition.name!r}: its storage gives one of {STORAGE_CLASSES!r} or None, "
            f"got {found!r}"
        )
        raise TypeError(msg)
    return found


def default_array_bytes_codec(
    data_type: ResolvedDeclaration[DataTypeDefinition[Any]],
) -> JSONValue | UNSET:
    """Return the array -> bytes codec of an array of a data type built without codecs.

    The codec is what the data type's `array_bytes_codec_default` returns. That function
    is the extension author's code. If it raises an exception, a note is added that
    names the data type. The result is checked to be JSON, and not against the codec's
    rules. A document built with it is read, and the read reports a codec that does not
    fit the data type.

    Parameters
    ----------
    data_type : ResolvedDeclaration
        A data type declaration resolved in a context.

    Returns
    -------
    JSONValue or UNSET
        The codec declaration as JSON. `UNSET` when the data type declaration is
        unclaimed or refused.

    Raises
    ------
    TypeError
        If the definition's `array_bytes_codec_default` returns a value that is not
        JSON.
    """
    if not isinstance(data_type, AcceptedDeclaration):
        return UNSET
    definition, configuration = data_type.definition, data_type.configuration
    found = asked(
        definition,
        "array_bytes_codec_default",
        lambda: cast(
            "object",
            definition.array_bytes_codec_default(read_only(configuration), data_type.nested),
        ),
    )
    refined, problems = refine_json(found, ())
    if len(problems) != 0:
        msg = (
            f"{definition.name!r}: its array_bytes_codec_default gives JSON, got {found!r}: "
            f"{problems[0].message}"
        )
        raise TypeError(msg)
    return refined


def chunk_grid_lengths(
    chunk_grid: ResolvedDeclaration[ChunkGridDefinition[Any]], shape: tuple[int, ...], loc: Loc = ()
) -> tuple[Lengths, Problems]:
    """Return the chunk lengths of a grid over an array, and the problems with the grid.

    A chunk has an extent "for each dimension of the array"
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L277-L281).
    The lengths therefore have one entry per dimension of `shape`. The grid's
    `shape_rules` run first. For example, a regular grid with chunk lengths for two
    dimensions over an array with three dimensions is a problem. Only a grid that fits
    the shape returns its lengths.

    Parameters
    ----------
    chunk_grid : ResolvedDeclaration
        A chunk grid declaration resolved in a context.
    shape : tuple of int
        The shape of the array.
    loc : Loc, optional
        The location of the declaration. Each problem is located in the configuration,
        under it. Defaults to the root.

    Returns
    -------
    tuple of (Lengths, Problems)
        The chunk lengths along each axis, with None where unknown, and the problems the
        shape rules found. The lengths are unknown along every axis when the shape rules
        find a problem. An unclaimed or refused declaration is not checked. It has
        unknown lengths and no problems.

    Raises
    ------
    TypeError
        If the definition's `chunk_lengths` returns lengths of the wrong type. This is a
        bug in the definition, not in the declaration.
    ValueError
        If the definition's `chunk_lengths` returns lengths with a different number of
        axes than `shape`. This is also a bug in the definition.
    """
    unknown: Lengths = (None,) * len(shape)
    if not isinstance(chunk_grid, AcceptedDeclaration):
        return unknown, ()
    definition, configuration = chunk_grid.definition, chunk_grid.configuration
    at = (*loc, "configuration")
    problems = ruled(
        definition,
        lambda: definition.shape_rules(read_only(configuration), chunk_grid.nested, shape),
        at,
    )
    if len(problems) != 0:
        return unknown, with_input(problems, chunk_grid.json, loc)
    lengths = asked(
        definition,
        "chunk lengths",
        lambda: cast(
            "object", definition.chunk_lengths(read_only(configuration), chunk_grid.nested, shape)
        ),
        at,
    )
    if not _is_lengths(lengths):
        msg = (
            f"{definition.name!r}: its chunk_lengths give a frozenset of integers or None "
            f"per axis, got {lengths!r}"
        )
        raise TypeError(msg)
    if len(lengths) != len(shape):
        msg = (
            f"{definition.name!r}: its chunk_lengths gave {len(lengths)} axes, "
            f"for a shape of {len(shape)}"
        )
        raise ValueError(msg)
    return lengths, ()


__all__ = [
    "RAW_BYTES_NAME",
    "RAW_BYTES_NAME_PATTERN",
    "STATIC_SIZE_ALIASES",
    "ArrayArrayCodecDefinition",
    "ArrayBytesCodecDefinition",
    "ArrayCodecDefinition",
    "ArrayExtraFieldDefinition",
    "BytesBytesCodecDefinition",
    "Chunk",
    "ChunkGridDefinition",
    "ChunkKeyEncodingDefinition",
    "CodecDefinition",
    "CodecKind",
    "CodecSize",
    "DataTypeDefinition",
    "ExtraFieldDefinition",
    "GroupExtraFieldDefinition",
    "Lengths",
    "NumberClass",
    "StorageClass",
    "StorageTransformerDefinition",
    "chunk_grid_lengths",
    "default_array_bytes_codec",
    "little_endian_bytes_codec",
    "multi_byte",
    "no_pipelines",
    "single_byte",
    "storage_of",
    "unchanged_for_chunk",
    "unknown_chunk",
    "unknown_lengths",
    "unknown_storage",
    "variable_length",
]
