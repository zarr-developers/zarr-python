"""The kinds of metadata in a Zarr v3 document, and what reading one needs that is specific to v3.

The kinds at the spec's five extension points are `DataTypeDefinition`,
`ChunkGridDefinition`, `ChunkKeyEncodingDefinition`, `CodecDefinition`
and `StorageTransformerDefinition`. `ArrayExtraFieldDefinition` and
`GroupExtraFieldDefinition` read members the spec does not define. This module also holds the chunk that a
codec receives, how a data type's values are stored, the raw bits name
`r*`, and the JSON Schema of a v3 declaration. The reading itself is in
`zarr_metadata.definition`, which both formats share.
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
from zarr_metadata.v3._common import (
    ZarrV3ChunkGridDeclaration,
    ZarrV3ChunkKeyEncodingDeclaration,
    ZarrV3CodecDeclaration,
    ZarrV3DataTypeDeclaration,
    ZarrV3StaticCodecDeclaration,
    ZarrV3StorageTransformerDeclaration,
)
from zarr_metadata.v3._types.codec import BYTES_CODEC_NAME, BytesCodecObject
from zarr_metadata.v3.array import ZarrV3ArrayMetadataJSON
from zarr_metadata.v3.group import ZarrV3GroupMetadataJSON

if TYPE_CHECKING:
    from zarr_metadata._common import JSONValue


def unknown_lengths(configuration: object, nested: object, shape: tuple[int, ...]) -> Lengths:
    """The chunk lengths of a grid that does not declare them: unknown along each axis of the array."""
    return (None,) * len(shape)


def unknown_chunk(*_: object) -> Chunk:
    """The output of an array -> array codec that does not declare its output: a chunk with nothing known about it."""
    return Chunk()


def no_pipelines(*_: object) -> Mapping[str, Chunk]:
    """The pipelines of a codec that contains none: an empty mapping."""
    return {}


def unchanged_for_chunk(configuration: T, nested: object, chunk: object) -> T:
    """The simplest spelling of a codec whose configuration means the same for every chunk it receives: the configuration itself."""
    return configuration


StorageClass = Literal["single_byte", "multi_byte", "variable_length"]
"""How a data type's values are stored: in single bytes, in several bytes at a time, or each value in as many bytes as it needs.

A multi-byte number is stored in a byte order, which the `bytes` codec's
`endian` sets. A value made of single bytes (a `uint8`, or a struct of
`int8` fields) has no byte order. A value whose size varies needs its
own codec.
"""


STORAGE_CLASSES: Final[tuple[StorageClass, ...]] = get_args(StorageClass)
"""The storage classes. `storage_of` checks a definition's result against these."""


def single_byte(*_: object) -> StorageClass:
    """The storage of a data type made of single bytes, where byte order does not apply, such as `uint8`."""
    return "single_byte"


def multi_byte(*_: object) -> StorageClass:
    """The storage of a data type with multi-byte numbers, where byte order applies, such as `int16`."""
    return "multi_byte"


def variable_length(*_: object) -> StorageClass:
    """The storage of a data type whose values vary in size, such as `string`."""
    return "variable_length"


def unknown_storage(*_: object) -> None:
    """The storage of a data type that does not declare it: unknown."""


NumberClass = Literal["integral", "floating_point", "complex", "non_numeric"]
"""What kind of numbers a data type's values are: integers, floating-point numbers, complex numbers, or values that are not plain numbers.

A codec that is defined only for some kinds of numbers reads this. For
example, `cast_value` "is only defined for data types that model real
numbers: floating-point and integral data types"
(https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/codecs/cast_value/README.md?plain=1#L5-L9),
and its `wrap` mode is "Only permitted when data_type is an integral
type"
(https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/codecs/cast_value/README.md?plain=1#L84).
`non_numeric` is every other kind of value: truth values, times, text,
byte strings, records and lists, and a value that may be missing, such
as an optional integer, whose values are an integer or nothing. A record
or a list of numbers, or an optional number, holds numbers but is not one,
so the codecs that read the number class treat it as they treat text.
"""


def little_endian_bytes_codec(*_: object) -> BytesCodecObject:
    """The array -> bytes codec of a data type that does not declare one: `bytes` with little `endian`, which encodes values of any fixed size."""
    return {"name": BYTES_CODEC_NAME, "configuration": {"endian": "little"}}


RAW_BYTES_NAME: Final = "r*"
"""The name raw bits are filed under: `r*`, as written in the specification's table of data types.

A document writes `r` followed by the size in bits (`r8`, `r16`), so raw
bits are the only data type whose name encodes its configuration.
`filed_under` reads such a name as `r*` with the size as its
configuration. `r*` itself is the table's notation, and no document uses
it as a name
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/data-types/index.rst#L46-L47).
"""


RAW_BYTES_NAME_PATTERN: Final = re.compile(r"r([0-9]{1,100})")
"""A raw bits name: `r` followed by a size in bits of up to a hundred digits, matched against the whole name, whether or not the size is allowed.

Only ASCII digits match. `\\d` would also match every other Unicode
decimal digit, so `r\uff11\uff16` would be read as sixteen bits, and a
third-party name spelled that way would be mistaken for raw bits. A size
the spec does not allow (`r0`, `r12`) is still raw bits, so it is
reported as a bad size instead of being treated as an unknown extension.
A hundred digits is more than any real size. `r` followed by more digits
than that is an ordinary name, which the spec allows, and which nothing
in scope claims.
"""


@dataclass(frozen=True, kw_only=True, slots=True, repr=False)
class DataTypeDefinition(WithFillValue[C], kind=True, format=3):
    """A data type, and the fill value of an array with that data type.

    `fill_value` is the JSON shape of a fill value, such as
    `Int8FillValue`. It is an annotation that the checker reads the same
    way it reads a configuration's members, including any range.
    `fill_value_rules` yields the spec violations in a fill value of that
    shape that the type cannot express, such as a hex string of the wrong
    width.
    The rules receive the configuration, the nested declarations as the scope
    read them (a struct's field types), and the typed fill value. A data
    type that does not declare its fill value accepts any JSON.

    `fill_value_canonical` writes a fill value without problems (well
    typed and allowed by the rules) in the single canonical spelling of
    its value. So two fill values are the same value of the type exactly
    when their canonical spellings are written the same way: `"NaN"` and
    `"0x7fc00000"` are the same `float32`, but `0.0` and `-0.0` are two
    different values. It receives the same arguments as the rules. A data
    type that does not declare it has one spelling per value: the value as
    written.

    `fill_value_named` writes each non-finite number in a fill value of
    that shape as the type writes it, such as a float's `NaN` as `"NaN"`,
    and returns `UNSET` when there is none. It receives the same arguments
    as the rules. The repair readers use it, for a fill value the rules
    refuse, to undo a writer that wrote such a number as a bare
    token. A data type that does not declare it
    gives a non-finite number no other spelling.

    `storage` declares how the values are stored: in single bytes, in
    several bytes at a time, or each value in as many bytes as it needs.
    The `bytes` codec uses this to decide whether the data type it
    receives needs an `endian` (it does for multi-byte numbers). A
    struct's storage depends on its fields, so `storage` receives the
    nested declarations as the scope read them. A data type that does not
    declare it leaves its storage unknown.

    `array_bytes_codec_default` gives the array -> bytes codec that encodes
    the values of an array whose document is built without codecs, as the
    models' `create_default` builds it, such as `vlen-utf8` for `string`.
    It receives the same arguments as `storage`. A data type that does not
    declare it gets `bytes` with little `endian`, which encodes values of
    any fixed size, so a data type whose values vary in size declares its
    own.

    `number_class` declares what kind of numbers the values are: integral,
    floating-point, complex, or not plain numbers. A codec that is defined only
    for some kinds of numbers reads it, as `cast_value` reads it to accept
    only data types that model real numbers. A data type that does not
    declare it leaves its number class unknown, and such a codec accepts
    it, since nothing is known of its values.

    A data type named the way a document writes raw bits of one size (such
    as `r16`) is rejected. That name is read as `r*`, so this definition
    would never be used.
    """

    label: ClassVar[str] = "data type"
    """The name of the kind in error messages, `"data type"`."""
    declaration_aliases: ClassVar[tuple[TypeAliasType, ...]] = (ZarrV3DataTypeDeclaration,)
    """The declaration alias that annotates a configuration member holding a data type, `ZarrV3DataTypeDeclaration`."""

    @classmethod
    def _filed_under(cls, name: str) -> tuple[str | None, dict[str, JSONValue] | None]:
        if name == RAW_BYTES_NAME:
            return None, None
        written = RAW_BYTES_NAME_PATTERN.fullmatch(name)
        if written is not None:
            return RAW_BYTES_NAME, {"bits": int(written.group(1))}
        return name, None

    def _carrying_name(self, configuration: Mapping[str, JSONValue]) -> str | None:
        if self.name != RAW_BYTES_NAME:
            return None
        return f"r{configuration['bits']}"

    @classmethod
    def _envelope_json(cls, name: str, configuration: Mapping[str, JSONValue]) -> JSONValue:
        # A data type with nothing to configure is written as its bare name,
        # which is how core data types have been written since Zarr v3.0.
        if len(configuration) != 0:
            return {"name": name, "configuration": configuration}
        return name

    storage: Callable[[C, Nested], StorageClass | None] = unknown_storage
    """How the values are stored, given the configuration and the nested declarations; None when unknown."""
    array_bytes_codec_default: Callable[[C, Nested], ZarrV3CodecDeclaration] = (
        little_endian_bytes_codec
    )
    """The array -> bytes codec that encodes the values of an array built without codecs, such as `vlen-utf8` for `string`."""
    number_class: NumberClass | None = None
    """What kind of numbers the values are, such as `"integral"` for `int8`; None when unknown."""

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
    """A chunk grid, and the array shapes it fits.

    `shape_rules` yields the spec violations in a grid with this
    configuration over an array of a given shape, such as a dimension with
    no chunk length, or chunks that do not cover the dimension. It receives
    the configuration, the nested declarations as the scope read them, and the
    shape, and it locates its problems in the configuration. A grid that
    does not declare shape rules fits every shape.

    `chunk_lengths` determines what the first codec of the array's
    pipeline receives: the lengths of the grid's chunks along each axis of
    an array whose shape the grid fits. A regular grid has one length per
    axis, and a rectilinear grid has every length it lists. It is called
    only for a grid that its shape rules accept. A grid that does not
    declare it leaves the lengths along every axis unknown.
    """

    label: ClassVar[str] = "chunk grid"
    """The name of the kind in error messages, `"chunk grid"`."""
    declaration_aliases: ClassVar[tuple[TypeAliasType, ...]] = (ZarrV3ChunkGridDeclaration,)
    """The declaration alias that annotates a configuration member holding a chunk grid, `ZarrV3ChunkGridDeclaration`."""

    shape_rules: Callable[[C, Nested, tuple[int, ...]], Iterable[ValidationProblem]] = no_rules
    """The spec violations in this grid over an array of a given shape, located in the configuration."""
    chunk_lengths: Callable[[C, Nested, tuple[int, ...]], Lengths] = unknown_lengths
    """The lengths of the chunks along each axis of an array whose shape the grid fits; None where unknown."""


@dataclass(frozen=True, kw_only=True, slots=True, repr=False)
class ChunkKeyEncodingDefinition(Definition[C], kind=True, format=3):
    """A chunk key encoding."""

    label: ClassVar[str] = "chunk key encoding"
    """The name of the kind in error messages, `"chunk key encoding"`."""
    declaration_aliases: ClassVar[tuple[TypeAliasType, ...]] = (ZarrV3ChunkKeyEncodingDeclaration,)
    """The declaration alias that annotates a configuration member holding a chunk key encoding, `ZarrV3ChunkKeyEncodingDeclaration`."""


CodecKind = Literal["array_array", "array_bytes", "bytes_bytes"]
"""What a codec converts its input to: the three positions a pipeline puts in order."""


CodecSize = Literal["static", "dynamic"]
"""Whether the size of a codec's output is determined by the size of its input.

`static`: it is. For example, `bytes` writes each element at its width,
and `crc32c` adds four bytes. `dynamic`: the size depends on the values,
as for every compressor.
"""


@dataclass(frozen=True, kw_only=True, slots=True, repr=False)
class CodecDefinition(Definition[C], ABC, kind=True, format=3):
    """A codec: what it converts its input to, and whether the size of its output is static.

    A codec is one of three kinds, each its own class:
    `ArrayArrayCodecDefinition`, `ArrayBytesCodecDefinition` and
    `BytesBytesCodecDefinition`. The kind fixes where the codec may sit in
    a pipeline, and what it is asked: a codec that receives an array, an
    `ArrayCodecDefinition`, is asked about the chunk it receives, and a
    bytes -> bytes codec, which receives bytes, is asked nothing about
    them. This class holds what every codec declares, and is not built
    itself.
    """

    label: ClassVar[str] = "codec"
    """The name of the kind in error messages, `"codec"`."""
    declaration_aliases: ClassVar[tuple[TypeAliasType, ...]] = (
        ZarrV3CodecDeclaration,
        ZarrV3StaticCodecDeclaration,
    )
    """The declaration aliases that annotate a configuration member holding a codec.

    `ZarrV3CodecDeclaration` admits any codec; `ZarrV3StaticCodecDeclaration` admits only
    codecs of static size.
    """

    size: CodecSize
    """Whether the size of what the codec gives out is fixed by the size of what it is handed.

    Where a member takes only codecs of static size, a codec of dynamic size
    is a problem.
    """

    @property
    @abstractmethod
    def kind(self) -> CodecKind:
        """What the codec does to what it is handed: array -> array, array -> bytes or bytes -> bytes. It fixes where the codec may sit in a pipeline."""

    def _refusal(self) -> str | None:
        size: object = self.size
        if size not in get_args(CodecSize):
            return f"{self.name!r}: size is one of {get_args(CodecSize)!r}, got {size!r}"
        return None

    @classmethod
    def _alias_problems(
        cls, alias: TypeAliasType, definition: Definition[Any], loc: Loc
    ) -> Problems:
        """A codec of dynamic size in a member annotated with `ZarrV3StaticCodecDeclaration`, which admits only codecs of static size, is a problem at the declaration."""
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
    """A codec that receives an array: an array -> array or an array -> bytes codec.

    It declares the spec violations for a given input `Chunk` with
    `chunk_rules`. They receive the configuration, the nested declarations
    as the scope read them, and the chunk, and they locate their problems
    in the configuration. For example, a `bytes` codec without `endian`
    that receives a multi-byte data type is a problem. This corresponds to
    the spec: a codec computes its output from the shape and data type of
    its input, and "If the decoded_representation_type is not supported,
    this algorithm must fail with an error"
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L987-L994).

    A codec that contains its own pipelines declares what each one
    receives with `pipelines`. Given the codec's input chunk, it returns
    the chunk that the first codec of each pipeline receives, keyed by the
    configuration member that holds the pipeline. For example, a shard's
    inner codecs receive its inner chunks, and its index codecs receive
    the shard index. It is called whatever the chunk rules found, and must
    return only what is true in either case.

    Two spellings of a configuration can mean the same thing for one
    chunk and different things for another. For example, the `endian` of
    a `bytes` codec changes nothing when each value takes one byte, and
    is required when a value takes several. `canonical` cannot reduce
    such spellings to one, because it receives the configuration alone.
    `chunk_canonical` can: it receives the configuration, the nested
    declarations as the scope read them, and the chunk, and returns the
    simplest configuration that means the same for that chunk. It is
    called only for a codec that the chunk rules found no problem with,
    and that holds no refused declaration at any depth.
    It simplifies only the codec's own members, and it must keep each
    nested declaration as it is given, because each codec of a pipeline
    the codec contains is simplified for the chunk it receives first.
    What does not depend on the chunk is left to `canonical`:
    `chunk_canonical` receives the configuration as `canonical` spells
    it, with each nested declaration in its simplest spelling, and
    `canonical` simplifies the result as it simplifies any
    configuration. The result must be the simplest spelling, so
    `chunk_canonical` must change nothing when it is asked about its own
    result as `canonical` spells it. A chunk rule checks only the parts
    of a chunk that are known, and `chunk_canonical` simplifies only by
    them: a chunk with nothing known about it,
    `Chunk()`, leaves every configuration as it is. `codec_for_chunk`
    writes the codec of a `Stage` in that spelling.
    """

    chunk_rules: Callable[[C, Nested, Chunk], Iterable[ValidationProblem]] = no_rules
    """The spec violations for this codec with a given input chunk, located in the configuration. A problem at `()` is about the codec as a whole, such as an input it cannot encode, and is reported at the codec."""
    chunk_canonical: Callable[[C, Nested, Chunk], C] = unchanged_for_chunk
    """A configuration the chunk rules allow for a given input chunk, as `canonical` spells it, in the simplest spelling that means the same for that chunk."""
    pipelines: Callable[[C, Nested, Chunk], Mapping[str, Chunk]] = no_pipelines
    """The chunk each contained pipeline receives, keyed by the configuration member that holds the pipeline."""


@dataclass(frozen=True, kw_only=True, slots=True, repr=False)
class ArrayArrayCodecDefinition(ArrayCodecDefinition[C]):
    """An array -> array codec, such as `transpose`.

    It declares its output with `transition`: given its input chunk, it
    returns the chunk the next codec receives. For example, `transpose`
    permutes the axes, and `cast_value` changes the data type. The
    transition is called for every input chunk, whatever the chunk rules
    found, so it must return only what is true in either case. For
    example, a `transpose` whose `order` has the wrong number of axes
    passes on unknown lengths. A codec that does not declare its output
    passes the next codec a chunk with nothing known about it.
    """

    transition: Callable[[C, Nested, Chunk], Chunk] = unknown_chunk
    """The chunk the next codec receives, given the chunk this codec receives."""

    @property
    def kind(self) -> CodecKind:
        """`"array_array"`: the codec sits before the array -> bytes codec, and hands an array on."""
        return "array_array"


@dataclass(frozen=True, kw_only=True, slots=True, repr=False)
class ArrayBytesCodecDefinition(ArrayCodecDefinition[C]):
    """An array -> bytes codec, such as `bytes`: the one codec of a pipeline that turns the array into bytes."""

    @property
    def kind(self) -> CodecKind:
        """`"array_bytes"`: the codec turns the array into bytes, exactly once in a pipeline."""
        return "array_bytes"


@dataclass(frozen=True, kw_only=True, slots=True, repr=False)
class BytesBytesCodecDefinition(CodecDefinition[C]):
    """A bytes -> bytes codec, such as `gzip`. It receives bytes, which have no shape or data type, so it is asked nothing about them."""

    @property
    def kind(self) -> CodecKind:
        """`"bytes_bytes"`: the codec sits after the array -> bytes codec."""
        return "bytes_bytes"


@dataclass(frozen=True, kw_only=True, slots=True, repr=False)
class StorageTransformerDefinition(Definition[C], kind=True, format=3):
    """A storage transformer."""

    label: ClassVar[str] = "storage transformer"
    """The name of the kind in error messages, `"storage transformer"`."""
    declaration_aliases: ClassVar[tuple[TypeAliasType, ...]] = (
        ZarrV3StorageTransformerDeclaration,
    )
    """The declaration alias that annotates a configuration member holding a storage transformer, `ZarrV3StorageTransformerDeclaration`."""


@dataclass(frozen=True, kw_only=True, slots=True, repr=False)
class ExtraFieldDefinition(Definition[C]):
    """A member of a v3 document that the spec does not define, an extra field: its name is the member's key, and its configuration is the member's value.

    This is not a kind. `ArrayExtraFieldDefinition` and
    `GroupExtraFieldDefinition` are, because one key may mean different
    things in an array document and in a group document. An extra field is
    not one of the spec's extension points, and no registry names it, so
    any key may name one. As a declaration it is written as the member alone,
    `{key: value}`, and it is located at the member's key. A definition
    reads a member whose value is an object. A member that no definition
    in scope claims is not read: a reader keeps it as it is written, and
    lists it in `must_understand_fields` unless it says
    `"must_understand": false`.

    The spec lets every extension field carry `"must_understand": false`,
    which tells a reader that does not understand the member that it may
    ignore it. So the configuration declares `must_understand`, and a
    definition whose configuration does not is refused. A member the spec
    defines, such as an array's `shape`, is never an extra field, and a
    definition named after one is refused too.
    """

    spec_members: ClassVar[frozenset[str]] = frozenset()
    """The members the spec defines in a document this kind reads extra fields of, which are never extra fields."""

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

    @classmethod
    def _name_problem(cls, name: str, at: Loc) -> ValidationProblem | None:
        # No registry names extra fields, so any key the spec does not
        # define may name one.
        if name in cls.spec_members:
            return ValidationProblem(
                at, f"{name!r} is a member the spec defines, not an extra field", "invalid_value"
            )
        return None

    @classmethod
    def _named_configuration(
        cls, value: object
    ) -> tuple[str | None, Mapping[str, object] | None, Problems]:
        # A member whose value is not an object has no configuration. Only
        # a definition that claims the member reads it, and `_refined`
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

    @classmethod
    def _envelope_problems(cls, value: object, loc: Loc = ()) -> Problems:
        name = cls._named_configuration(value)[0]
        if name is None:
            return (
                ValidationProblem(
                    (), "expected a member, as an object with one string key", "invalid_type"
                ),
            )
        bad = cls._name_problem(name, ())
        return () if bad is None else (bad,)

    @classmethod
    def _refined(
        cls, data: object, loc: Loc, definition: Definition[Any] | None
    ) -> tuple[JSONValue | UNSET, Problems]:
        # The member's value is at the member's location, `loc`: the
        # checks that read it decide what it may hold. A claimed member's value must be an object, or no
        # definition can read it.
        name = cls._named_configuration(data)[0]
        if name is None or not is_object(data):
            refined, found = refine_json(data, loc)
            return (UNSET if len(found) != 0 else refined), ()
        if definition is not None and not is_object(data[name]):
            return UNSET, (ValidationProblem(loc, "expected an object", "invalid_type"),)
        value, found = refine_json(data[name], loc)
        return (UNSET if len(found) != 0 else {name: value}), ()

    @classmethod
    def _not_json(cls, data: object, loc: Loc) -> Problems:
        # As `_refined` refines it: the member's value, at the member's
        # location.
        name = cls._named_configuration(data)[0]
        if name is None or not is_object(data):
            return refine_json(data, loc)[1]
        return refine_json(data[name], loc)[1]

    @classmethod
    def _unread(cls, data: object, json: JSONValue | UNSET, loc: Loc) -> Problems:
        # A member nothing claims is not interpreted, like attributes: it
        # need only be JSON, which `_refined` found it is unless `json` is
        # `UNSET`. A value that is not a member at all has one problem,
        # which the envelope check reports.
        if json is not UNSET or cls._named_configuration(data)[0] is None:
            return ()
        return cls._not_json(data, loc)

    @classmethod
    def _envelope_json(cls, name: str, configuration: Mapping[str, JSONValue]) -> JSONValue:
        return {name: configuration}

    @classmethod
    def _unclaimed_json(
        cls, json: JSONValue, name: str, configuration: Mapping[str, JSONValue]
    ) -> JSONValue:
        # A member no definition claims is written as it is, whatever its
        # value; only a definition reads it as an object.
        return json

    @classmethod
    def _in_configuration(cls, loc: Loc, place: Loc) -> Loc:
        return (*loc, *place)

    @classmethod
    def _name_loc(cls, loc: Loc) -> Loc:
        return loc


def _takes_the_waiver(configuration: type) -> bool:
    """Whether `configuration`, a TypedDict, takes the spec's `"must_understand": false`: the type it gives `must_understand`, declared or as another key, admits `false` and only booleans."""
    keys = typeddict_keys(configuration)
    declared = keys.members.get("must_understand")
    booleans = _booleans(keys.extra_items if declared is None else declared[0], frozenset())
    return booleans is not None and False in booleans


def _booleans(annotation: object, seen: frozenset[object]) -> frozenset[bool] | None:
    """The booleans `annotation` admits when it admits only booleans, read through its aliases, `NewType`s, unions and `Literal`s, as the checker reads them; None when it admits anything else."""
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
    """An extra field of a v3 array document: a member the spec does not define, read by its key."""

    label: ClassVar[str] = "array extra field"
    """The name of the kind in error messages, `"array extra field"`."""
    spec_members: ClassVar[frozenset[str]] = frozenset(
        typeddict_keys(ZarrV3ArrayMetadataJSON).members
    )
    """The members the spec defines in an array document, the keys of `ZarrV3ArrayMetadataJSON`; never extra fields."""


@dataclass(frozen=True, kw_only=True, slots=True, repr=False)
class GroupExtraFieldDefinition(ExtraFieldDefinition[C], kind=True, format=3):
    """An extra field of a v3 group document: a member the spec does not define, read by its key. `consolidated_metadata` is one."""

    label: ClassVar[str] = "group extra field"
    """The name of the kind in error messages, `"group extra field"`."""
    spec_members: ClassVar[frozenset[str]] = frozenset(
        typeddict_keys(ZarrV3GroupMetadataJSON).members
    )
    """The members the spec defines in a group document, the keys of `ZarrV3GroupMetadataJSON`; never extra fields."""


STATIC_SIZE_ALIASES: Final[frozenset[TypeAliasType]] = frozenset({ZarrV3StaticCodecDeclaration})
"""The declaration aliases whose codec must be of static size."""


Lengths: TypeAlias = tuple[frozenset[int] | None, ...]
"""For each axis, every chunk length along that axis (a set, because a rectilinear grid's lengths differ), or None where unknown."""


@dataclass(frozen=True, slots=True)
class Chunk:
    """The input a codec receives: chunks with given lengths along each axis, and a data type.

    Unknown parts are None. This includes the lengths along an axis that
    the grid does not declare, and every part of the chunk output by a
    codec that does not declare its output. A data type declaration that the
    scope did not read is kept as written, and it also says nothing about
    the values. A codec's chunk rules check only what is known, so a chunk
    with nothing known about it, `Chunk()`, never causes a problem.
    """

    lengths: Lengths | None = None
    """For each axis, the chunk lengths along it; None when even the number of axes is unknown."""
    data_type: ResolvedDeclaration[DataTypeDefinition[Any]] | None = None
    """The data type declaration of the values, as a scope read it. None when no member declares the data type: a document with no data type (its reading holds `UNSET`) passes the pipeline a chunk of unknown type, and so does a document with a member that does not have its type."""

    def __post_init__(self) -> None:
        lengths = cast("object", self.lengths)
        if lengths is not None and not _is_lengths(lengths):
            msg = f"a chunk's lengths are a frozenset of integers or None per axis, got {lengths!r}"
            raise TypeError(msg)
        data_type = cast("object", self.data_type)
        if data_type is not None and not _is_data_type_declaration(data_type):
            msg = f"a chunk's data type is a data type declaration a scope read, got {data_type!r}"
            raise TypeError(msg)

    @property
    def rank(self) -> int | None:
        """The number of axes; None when unknown."""
        return None if self.lengths is None else len(self.lengths)


def _is_data_type_declaration(value: object) -> bool:
    """Whether `value` is a declaration that a scope read as a data type."""
    return is_declaration(value) and value.read_as is DataTypeDefinition


def _is_lengths(value: object) -> TypeGuard[Lengths]:
    """Whether `value` is valid chunk lengths: for each axis, a frozenset of integers or None."""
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
    """How the values of `data_type` (a data type declaration a scope read) are stored; None when unknown.

    The storage is unknown when the scope did not read the data type, or
    its definition does not declare storage. The definition's `storage` is
    the extension author's code. Its result is checked to be a storage
    class. If it raises an error, a note is added that says which data
    type's storage raised it.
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
    """The array -> bytes codec that encodes the values of an array of `data_type` (a data type declaration a scope read) whose document is built without codecs, as the data type's `array_bytes_codec_default` gives it; `UNSET` when the scope did not read the data type.

    The default is the extension author's code. Its result is checked to
    be JSON, and not against the codec's rules: a document built with it
    is read, and the read reports a codec that does not fit the data type.
    If it raises an error, a note is added that says which data type's
    default raised it.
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
    """The chunk lengths of `chunk_grid` (a chunk grid declaration a scope read) along each axis of an array of `shape`, and the problems with the grid for that shape.

    A chunk has an extent "for each dimension of the array"
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L277-L281),
    so the lengths have an entry for each dimension of `shape`, with None
    where they are unknown. The grid's shape rules check it first, and
    locate their problems in the configuration, under `loc` (the location
    of the declaration). For example, a regular grid with chunk lengths for two
    dimensions over an array with three dimensions is a problem. Only a
    grid that fits the shape returns its lengths. A grid that the scope
    did not read (it is out of scope or invalid) is not checked and
    returns no lengths. The result of a grid's `chunk_lengths` is checked:
    lengths of the wrong type raise `TypeError`, and lengths with a
    different number of axes than `shape` raise `ValueError`. Both
    indicate a bug in the definition, not in the declaration.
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
