"""Zarr v3 definition classes, the v3 context, and the contexts this package provides.

A definition reads and checks the declarations of one name. `zarr_metadata.definition`
describes definitions and how a declaration is read, for both formats.

Each kind of v3 metadata is a class of definition:

- `DataTypeDefinition`: a data type and its fill value.
- `ChunkGridDefinition`: a chunk grid and the array shapes it fits.
- `ChunkKeyEncodingDefinition`: a chunk key encoding.
- `CodecDefinition`: a codec. It is built as one of three concrete subclasses:
  `ArrayArrayCodecDefinition`, `ArrayBytesCodecDefinition` or
  `BytesBytesCodecDefinition`. Its `size` is `"static"` when the size of the output is
  determined by the size of the input, and `"dynamic"` when it depends on the values.
- `StorageTransformerDefinition`: a storage transformer.
- `ArrayExtraFieldDefinition` and `GroupExtraFieldDefinition`: a member of an array or
  group document that the spec does not define.

`ZarrV3Context` is the context a v3 document is read in. It has one slot for each kind:
`data_types`, `chunk_grids`, `chunk_key_encodings`, `codecs`, `storage_transformers`,
`array_extra_fields` and `group_extra_fields`. This package provides three contexts:

- `CORE_CONTEXT` holds what the Zarr v3 specification defines.
- `CORE_AND_EXTENSIONS_CONTEXT` adds the extensions that `zarr-extensions` registers and
  this package defines.
- `ZARR_PYTHON_CONTEXT` adds the data types that zarr-python writes but no specification
  registers.

The deprecated names `CORE` and `CORE_AND_EXTENSIONS` return `CORE_CONTEXT` and
`CORE_AND_EXTENSIONS_CONTEXT` with a `DeprecationWarning`.

**Documents.** A `ZarrV3Context` reads whole documents as well as declarations.
`read_array_metadata_v3(value, context=context)`, from `zarr_metadata.model`, reads each
extension point of a v3 array document through the definitions in `context`. The
model's `from_json` and `from_key_value` do the same. The fill value is checked by the
definition of the data type it names. The chunk grid is checked against the shape by
the grid's definition. The codecs are checked as a pipeline, each by its definition
against the chunk it receives.

**Nested declarations.** A member that holds another declaration is annotated with the
declaration alias of its kind. For example, a shard has
`codecs: tuple[ZarrV3CodecDeclaration, ...]`. The nested declaration is read in the
context of its parent. A problem with it is reported at its location, and the parent
declaration is still read.

- A member that accepts only codecs of static size is annotated
  `ZarrV3StaticCodecDeclaration`. A shard's `index_codecs` uses it, because a reader
  locates the index from a size it knows before reading it. A codec of dynamic size in
  such a member is a problem at its location. The size of an unclaimed codec is unknown
  and is not checked.
- `ZarrV3DeclarationJSON` and `ZarrV3MandatoryDeclarationJSON` describe the same JSON
  but are checked only as JSON. A definition refuses a configuration with a member typed
  with either.
- An extension with nothing to configure uses `EmptyConfiguration` and is written with
  its name only.

**Data types.** A `DataTypeDefinition` declares three things about its values. Each
takes its default when the definition does not declare it.

- `storage` returns a `StorageClass` from the configuration and the nested
  declarations: single bytes, several bytes at a time, or each value in as many bytes
  as it needs. `storage_of(data_type)` calls it for a data type declaration a context
  read. The `bytes` codec requires an `endian` for multi-byte values. A struct refuses a
  field whose values vary in size. The default leaves the storage unknown.
- `array_bytes_codec_default` takes the same arguments. It returns the array -> bytes
  codec of an array whose document is built without codecs, such as `vlen-utf8` for
  `string`. `default_array_bytes_codec(data_type)` calls it for a data type declaration
  a context read. The default is `bytes` with little `endian`.
- `number_class` is a `NumberClass`: integral, floating-point, complex, or not plain
  numbers. `cast_value` and `scale_offset` refuse a data type that declares complex or
  non-numeric values. The default leaves the number class unknown, and those codecs
  accept it.

**Chunk grids.** A `ChunkGridDefinition` declares two functions of its configuration and
the shape of an array:

- `shape_rules` yields the problems with the grid over an array of that shape, located
  in the configuration. Examples are a dimension with no chunk length, and chunks that
  do not cover the dimension. The default fits every shape.
- `chunk_lengths` returns the lengths of the chunks along each axis of an array the
  grid fits. It is a set per axis, because the chunks of a rectilinear grid differ in
  length.

A reading of an array document keeps the problems and the lengths for its grid. The
lengths have an entry for each dimension of the shape, with None where they are unknown.

**Codec pipelines.** A codec is checked against its input, a `Chunk`. The first codec
of an array receives the lengths of the grid's chunks along each dimension and the
array's data type declaration, with None for unknown parts.

- An `ArrayCodecDefinition` receives an array. Its `chunk_rules` yield the problems for
  a given chunk, located in its configuration. An example is a `transpose` whose `order`
  has the wrong number of axes.
- An `ArrayArrayCodecDefinition` declares what it passes to the next codec with
  `transition`, whatever its chunk rules found. For example, `transpose` permutes the
  axes.
- A codec that contains its own pipelines declares what each one receives with
  `pipelines`, keyed by the configuration member that holds the pipeline. For example,
  a shard's inner codecs receive its inner chunks, and its index codecs receive the
  shard index.
- `chunk_canonical` returns the canonical form of a codec for a given chunk. Two
  configurations can mean the same thing for one chunk and not for another, and
  `canonical` receives the configuration alone. For example, `bytes` drops an `endian`
  when each value takes one byte.

A reading reads the codec declarations as a pipeline on a document that meets the
conditions listed under "Checks across the document" on the docs page "What the
readers check". The reading first checks the order of the codecs: array -> array
codecs, one array -> bytes codec, bytes -> bytes codecs. It then checks each codec
against the chunk it receives, and records a `Stage` for each codec with that chunk.
Each contained pipeline is read the same way, and its stages are stored in the codec's
`Stage.inner`.

The next codec receives `Chunk()`, a chunk with nothing known about it, after a codec
the context did not read and after a codec that does not declare its output. `Chunk()`
never causes a problem. A later codec can still declare its own output.

`codec_for_chunk` writes the codec of a `Stage` in its canonical form for that chunk,
as JSON. Each codec of the pipelines it contains is written for the chunk that codec
receives. An array model compares its codecs this way.

**Raw bits.** Raw bits are the only data type whose name encodes its configuration. A
document writes `r` followed by the size in bits. `r16` is read as `r*` with
`{"bits": 16}`. `r*` is the notation in the specification's table of data types. To
read raw bits another way, define `r*`. A data type definition named `r16` is refused,
because that name is read as `r*`. A document that uses `r*` as a name refers to
nothing in any context.

**JSON Schema.** `zarr_metadata.json_schema` writes a v3 declaration, or a whole
`zarr.json`, as a JSON Schema.
"""

from typing import TYPE_CHECKING

from zarr_metadata._renamed import renamed_context
from zarr_metadata.v3._common import (
    ZarrV3ChunkGridDeclaration,
    ZarrV3ChunkKeyEncodingDeclaration,
    ZarrV3CodecDeclaration,
    ZarrV3DataTypeDeclaration,
    ZarrV3StaticCodecDeclaration,
    ZarrV3StorageTransformerDeclaration,
)
from zarr_metadata.v3._context import ZarrV3Context, ZarrV3ContextSlots, ZarrV3Kind
from zarr_metadata.v3._core import (
    CORE_AND_EXTENSIONS_CONTEXT,
    CORE_CONTEXT,
    RENAMED_CONTEXTS,
    ZARR_PYTHON_CONTEXT,
)
from zarr_metadata.v3._definition import (
    ArrayArrayCodecDefinition,
    ArrayBytesCodecDefinition,
    ArrayCodecDefinition,
    ArrayExtraFieldDefinition,
    BytesBytesCodecDefinition,
    Chunk,
    ChunkGridDefinition,
    ChunkKeyEncodingDefinition,
    CodecDefinition,
    CodecKind,
    CodecSize,
    DataTypeDefinition,
    ExtraFieldDefinition,
    GroupExtraFieldDefinition,
    Lengths,
    NumberClass,
    StorageClass,
    StorageTransformerDefinition,
    default_array_bytes_codec,
    storage_of,
)
from zarr_metadata.v3._pipeline import Stage, codec_for_chunk

__all__ = [
    "CORE_AND_EXTENSIONS_CONTEXT",
    "CORE_CONTEXT",
    "ZARR_PYTHON_CONTEXT",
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
    "Stage",
    "StorageClass",
    "StorageTransformerDefinition",
    "ZarrV3ChunkGridDeclaration",
    "ZarrV3ChunkKeyEncodingDeclaration",
    "ZarrV3CodecDeclaration",
    "ZarrV3Context",
    "ZarrV3ContextSlots",
    "ZarrV3DataTypeDeclaration",
    "ZarrV3Kind",
    "ZarrV3StaticCodecDeclaration",
    "ZarrV3StorageTransformerDeclaration",
    "codec_for_chunk",
    "default_array_bytes_codec",
    "storage_of",
]


if not TYPE_CHECKING:
    # Hidden from type checkers, which would otherwise read every missing
    # name of this module as a context.
    def __getattr__(name: str) -> object:
        """Return the context of a deprecated name and emit a `DeprecationWarning`.

        The deprecated names are `CORE` and `CORE_AND_EXTENSIONS`.

        Parameters
        ----------
        name : str
            The attribute name looked up on this module.

        Returns
        -------
        object
            `CORE_CONTEXT` for `CORE`, and `CORE_AND_EXTENSIONS_CONTEXT` for
            `CORE_AND_EXTENSIONS`.

        Raises
        ------
        AttributeError
            If `name` is not a deprecated name.
        """
        return renamed_context(__name__, name, RENAMED_CONTEXTS)
