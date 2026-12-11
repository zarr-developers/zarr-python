"""The Zarr v3 array: its reader, its reading, and its model."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Literal, cast

from typing_extensions import TypedDict, Unpack

from zarr_metadata._common import JSONValue
from zarr_metadata._json import (
    MetadataValidationError,
    ValidationProblem,
    copied,
    frozen,
    is_object,
    not_an_object,
    with_input,
    within,
)
from zarr_metadata._sentinel import UNSET
from zarr_metadata.definition._context import disagreements, scoped
from zarr_metadata.definition._definition import (
    AcceptedDeclaration,
    ResolvedDeclaration,
    UnclaimedDeclaration,
    declarations_of,
    default_fill_value,
    fill_value_problems,
    held,
    read_found,
    resolve,
    resolve_refined,
    spelled_canonically,
    typed_document,
)
from zarr_metadata.definition._scope import ScopeConflictError, claims_of
from zarr_metadata.model._json_writer import DEFAULT_JSON_WRITER, JSONWriter, JSONWriterLike
from zarr_metadata.model._keyed import Keyed, normal_key
from zarr_metadata.model._shared import (
    Derived,
    StoreKey,
    canonical_members,
    created,
    dimension_lengths,
    load_store_json,
    located_conflicts,
    member_changes,
    reading_of,
    refined_document,
    simplest,
    simplest_members,
    unclaimed_declarations_of,
)
from zarr_metadata.v3._common import ZarrV3DeclarationJSON, ZarrV3ExtensionField

# A runtime import: `get_type_hints` resolves the public signatures.
from zarr_metadata.v3._context import ZarrV3Context  # noqa: TC001
from zarr_metadata.v3._core import CORE_AND_EXTENSIONS_CONTEXT
from zarr_metadata.v3._definition import (
    ArrayExtraFieldDefinition,
    Chunk,
    ChunkGridDefinition,
    ChunkKeyEncodingDefinition,
    CodecDefinition,
    DataTypeDefinition,
    StorageTransformerDefinition,
    chunk_grid_lengths,
    default_array_bytes_codec,
)
from zarr_metadata.v3._pipeline import Stage, codec_for_chunk, read_pipeline, unread_pipeline
from zarr_metadata.v3.array import (
    ZARR_V3_ARRAY_METADATA_STORE_KEY,
    ZarrV3ArrayMetadataJSON,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from zarr_metadata._typed_json import Loc
    from zarr_metadata.definition._scope import Claims
    from zarr_metadata.v3._definition import CodecDefinition, ExtraFieldDefinition
    from zarr_metadata.v3.array import ZarrV3ArrayMetadataStoreKey


def no_extra_fields() -> Mapping[str, ResolvedDeclaration[Any]]:
    """The extra fields of a reading of a document that has none."""
    return MappingProxyType({})


@dataclass(frozen=True, slots=True)
class ZarrV3ArrayMetadataReading:
    """A v3 array document as a scope read it, whatever it holds: each extension point, its codecs, every problem the read found, and the model when there are no problems.

    A declaration the document does not have is `UNSET`. A list of declarations that
    the document does not have as a list is empty.
    """

    data_type: ResolvedDeclaration[DataTypeDefinition[Any]] | UNSET = UNSET
    """The data type, as the scope read it."""
    chunk_grid: ResolvedDeclaration[ChunkGridDefinition[Any]] | UNSET = UNSET
    """The chunk grid, as the scope read it."""
    chunk_key_encoding: ResolvedDeclaration[ChunkKeyEncodingDefinition[Any]] | UNSET = UNSET
    """The chunk key encoding, as the scope read it."""
    chunk: Chunk = dataclasses.field(default_factory=Chunk)
    """The chunks the first codec receives: the length of the grid's chunks along each axis of the shape, and the data type. Nothing is known about them (`Chunk()`) when the members of the document are not compared (`compare_members`)."""
    pipeline: tuple[Stage, ...] = ()
    """The codecs, read as a pipeline: each as the scope read it, with the chunk it receives. When the members of the document are not compared, the codecs are not read as a pipeline: each is held with no chunk (`unread_pipeline`)."""
    storage_transformers: tuple[ResolvedDeclaration[StorageTransformerDefinition[Any]], ...] = ()
    """The storage transformers, each as the scope read it."""
    extra_fields: Mapping[str, ResolvedDeclaration[ArrayExtraFieldDefinition[Any]]] = (
        dataclasses.field(default_factory=no_extra_fields)
    )
    """Each member the spec does not define, as the scope read it, by key: an `UnclaimedDeclaration` when no definition in scope claims the key."""
    problems: tuple[ValidationProblem, ...] = ()
    """Every reason the read found that the document is not valid. The members are compared only once each has its type (`compare_members`), so fixing a problem here can show another."""
    metadata: ZarrV3ArrayMetadata | None = None
    """The document's model, which holds these declarations, when there is no problem; None otherwise."""

    def __reduce__(self) -> str | tuple[object, ...]:
        # A reading that holds a model pickles and copies the same way the
        # model does (as the pair, read once on load). It is restored as
        # that model's own reading, so there is still one model per
        # document.
        if self.metadata is not None:
            return (reading_of, (self.metadata,))
        # A read-only view does not pickle, so the extra fields go as a dict.
        values = {item.name: getattr(self, item.name) for item in dataclasses.fields(self)}
        return (_array_reading, ({**values, "extra_fields": dict(self.extra_fields)},))

    def declarations(self) -> Iterator[tuple[Loc, ResolvedDeclaration[Any]]]:
        """Each declaration in the document, as the scope read it, with its location in the document.

        The order is: the extension points, then each codec and storage
        transformer at its index, then each extra field at its key. Each is
        followed by the declarations nested in it, as `declarations_of` returns them: a
        shard's codecs, or a struct's field types. `with_problems` returns
        each declaration with its problems.
        """
        own: tuple[tuple[str, ResolvedDeclaration[Any] | UNSET], ...] = (
            ("data_type", self.data_type),
            ("chunk_grid", self.chunk_grid),
            ("chunk_key_encoding", self.chunk_key_encoding),
        )
        for key, declaration in own:
            if declaration is not UNSET:
                yield from declarations_of(declaration, (key,))
        for index, stage in enumerate(self.pipeline):
            yield from declarations_of(stage.codec, ("codecs", index))
        for index, transformer in enumerate(self.storage_transformers):
            yield from declarations_of(transformer, ("storage_transformers", index))
        for key, extra in self.extra_fields.items():
            yield from declarations_of(extra, (key,))


def _array_reading(values: dict[str, Any]) -> ZarrV3ArrayMetadataReading:
    """Rebuild an array reading from the values `ZarrV3ArrayMetadataReading.__reduce__` returns, with its extra fields held read-only."""
    values["extra_fields"] = MappingProxyType(values["extra_fields"])
    return ZarrV3ArrayMetadataReading(**values)


@dataclass(frozen=True, slots=True)
class ArrayMembersV3:
    """The members that hold no declaration in a v3 array document that a read found no problems with, refined as the model holds them."""

    shape: tuple[int, ...]
    fill_value: JSONValue
    dimension_names: tuple[str | None, ...] | UNSET
    attributes: Mapping[str, JSONValue]
    extra_fields: dict[str, JSONValue]
    document: dict[str, JSONValue]
    """The refined document that the model holds: each member as the read refined it, in the order the document writes them."""


def read_array_v3(
    value: object, context: ZarrV3Context, *, at: Loc = ()
) -> tuple[ZarrV3ArrayMetadataReading, ArrayMembersV3 | None]:
    """Read `value`, a v3 array document, in `context`, without building its model. Return the reading and the other members, refined; the members are None when the document has a problem.

    `read_array_metadata_v3` builds the model from these two results. A
    declaration object in the document (an `AcceptedDeclaration` built by hand) is
    not JSON, and is refused as such. `at` is the location of this
    document within the input document; a document in consolidated
    metadata is three levels below its group's document. Nesting depth
    is counted from the root of the input document. The problems are
    located relative to this document.
    """
    if not is_object(value):
        return ZarrV3ArrayMetadataReading(problems=not_an_object(value)), None
    # The document is read in two steps. First its TypedDict types each
    # member, as its annotation says: the one statement of what a member
    # holds. Then what the annotations cannot say is checked on the typed
    # members: each declaration as the scope reads it, and each member
    # against the others.
    typed = typed_document(value, ZarrV3ArrayMetadataJSON, at)
    problems: list[ValidationProblem] = list(typed.problems)
    extra_fields, extra, found = read_extra_fields_v3(
        typed.extension_fields, ArrayExtraFieldDefinition, context, at
    )
    problems.extend(found)
    # Each declaration is read by `resolve`. It first checks the envelope.
    # Every extension *point* must be understood, so a `must_understand` of
    # `false` is refused at each one: ignoring a codec gives wrong bytes
    # just as ignoring a data type gives wrong values. The spec names only
    # the first three
    # (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1580-L1581),
    # which this reader treats as an oversight, not as permission. Then
    # `resolve` checks the configuration against the definition in
    # `context` that claims the name. `must_understand: false` keeps its
    # meaning where it has one: on an unknown top-level extension *field*,
    # which a reader really can skip.
    read: dict[str, ResolvedDeclaration[Any]] = {}
    listed: dict[str, list[ResolvedDeclaration[Any]]] = {}
    for declaration in typed.declarations:
        resolved, found = read_found(declaration, context, at)
        problems.extend(found)
        key = cast("str", declaration.loc[len(at)])
        if len(declaration.loc) == len(at) + 1:
            read[key] = resolved
        else:
            listed.setdefault(key, []).append(resolved)
    # Until the members can be compared, nothing is known about the chunk
    # the first codec receives, and the codecs are not read as a pipeline.
    document = typed.document
    chunk = Chunk()
    pipeline = unread_pipeline(listed.get("codecs", ()))
    if document is not None:
        chunk, pipeline, found = compare_members(document, read, listed["codecs"])
        problems.extend(found)
    reading = ZarrV3ArrayMetadataReading(
        data_type=read.get("data_type", UNSET),
        chunk_grid=read.get("chunk_grid", UNSET),
        chunk_key_encoding=read.get("chunk_key_encoding", UNSET),
        chunk=chunk,
        pipeline=pipeline,
        storage_transformers=tuple(listed.get("storage_transformers", ())),
        extra_fields=MappingProxyType(extra),
        problems=with_input(problems, value),
    )
    if document is None or len(problems) != 0:
        return reading, None
    return reading, ArrayMembersV3(
        shape=document["shape"],
        fill_value=document["fill_value"],
        dimension_names=document.get("dimension_names", UNSET),
        attributes=document.get("attributes", {}),
        extra_fields=extra_fields,
        document=refined_document(value, document, extra_fields),
    )


def compare_members(
    document: ZarrV3ArrayMetadataJSON,
    read: Mapping[str, ResolvedDeclaration[Any]],
    codecs: Sequence[ResolvedDeclaration[CodecDefinition[Any]]],
) -> tuple[Chunk, tuple[Stage, ...], list[ValidationProblem]]:
    """Check each member of `document`, a typed v3 array document, against the members it depends on. Return the chunk the first codec receives, the codecs read as a pipeline, and the problems found.

    `read` holds each of the document's `data_type`, `chunk_grid` and
    `chunk_key_encoding` as a scope read it, by key, and `codecs` its
    codecs. These checks compare one member with another, so they take the
    document as its TypedDict: every required member is there, with its
    type. `read_array_v3` runs them only for a document that is one
    (`TypedDocument.document` says exactly when), so a member that is
    missing or is not what its annotation says is reported on its own,
    and never blamed on, or for, another member. A declaration with a
    problem of its own does not stop them: it is compared as the scope
    read it. A data type or a chunk grid that is refused or unclaimed says
    nothing about the fill value, the shape or the chunk. A codec that a
    definition claims and refuses still has that definition's kind, so it
    still has a place in the order of the codecs.

    The problems come in this order: the fill value's, the chunk grid's,
    the codecs', then the dimension names'.
    """
    shape = document["shape"]
    # The fill value is checked against the data type the scope read. If
    # nothing in scope claims the data type, the fill value is not checked.
    problems = list(fill_value_problems(read["data_type"], document["fill_value"], ("fill_value",)))
    # The chunk grid is checked against the shape. The grid gives the chunk
    # lengths the first codec receives: one entry for each dimension of the
    # shape, None where the length is unknown.
    lengths, found = chunk_grid_lengths(read["chunk_grid"], shape, ("chunk_grid",))
    problems.extend(found)
    # The codecs are read as a pipeline. The first codec receives the
    # grid's chunks, of the array's data type. The codecs are checked in
    # order, each against the chunk it receives. A valid pipeline holds
    # one array -> bytes codec, so it is not empty.
    chunk = Chunk(lengths, read["data_type"])
    pipeline, found = read_pipeline(codecs, chunk, ("codecs",))
    problems.extend(found)
    # The names are checked against the shape: one name for each dimension.
    names = document.get("dimension_names")
    if names is not None and len(names) != len(shape):
        problems.append(
            ValidationProblem(
                ("dimension_names",), "expected one name per dimension of shape", "invalid_value"
            )
        )
    return chunk, pipeline, problems


def read_extra_fields_v3(
    fields: Mapping[str, object],
    kind: type[ExtraFieldDefinition[Any]],
    context: ZarrV3Context,
    at: Loc,
) -> tuple[
    dict[str, JSONValue], dict[str, ResolvedDeclaration[Any]], tuple[ValidationProblem, ...]
]:
    """Read each of `fields`, the members of a document at `at` that its TypedDict does not declare, as written (`TypedDocument.extension_fields`), as an extra field of `kind`.

    Returns three values: each member that is JSON, refined; each member
    as the scope read it, by key; and every problem, located in the
    document. A member that a definition in `context` claims is read by that
    definition: it must be an object. Any other member is not read: it is
    an `UnclaimedDeclaration`, and, like attributes, need only be JSON.
    """
    values: dict[str, JSONValue] = {}
    declarations: dict[str, ResolvedDeclaration[Any]] = {}
    problems: list[ValidationProblem] = []
    for key, value in fields.items():
        member = {key: value}
        definition = context.claimant(kind, key)
        refined, found = kind._refined(member, (*at, key), definition)  # pyright: ignore[reportPrivateUsage]
        if isinstance(refined, dict):
            values[key] = refined[key]
            if definition is None:
                declarations[key] = UnclaimedDeclaration(json=refined, name=key, read_as=kind)
                continue
        declarations[key], found = resolve_refined(
            member, refined, found, kind, context, (*at, key)
        )
        problems.extend(within(found, at))
    return values, declarations, tuple(problems)


def must_understand_subset(
    declarations: Mapping[str, AcceptedDeclaration[Any] | UnclaimedDeclaration],
    values: Mapping[str, ZarrV3ExtensionField],
) -> dict[str, ZarrV3ExtensionField]:
    """The extra fields, by key and as written, that no definition in scope reads and that a reader is obligated to understand.

    Per the v3 spec (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1571-L1578), an extension field is implicitly `must_understand:
    True` unless it explicitly says otherwise, and an implementation MUST fail to
    open a group or array carrying fields it does not recognize that are not
    explicitly `must_understand: false`. A field that a definition in scope
    read is recognized. A non-mapping field value cannot carry the explicit
    waiver, so it always requires understanding (the runtime isinstance
    check defends against values looser than the declared
    `ZarrV3ExtensionField`).
    """
    return {
        name: values[name]
        for name, declaration in declarations.items()
        if isinstance(declaration, UnclaimedDeclaration) and not _waived(values[name])
    }


def waived_members(values: Mapping[str, object]) -> list[str]:
    """The keys of the extra fields in `values` (by key, as written) that say `"must_understand": false`, which a reader may ignore."""
    return [key for key, value in values.items() if _waived(value)]


def _waived(value: object) -> bool:
    """Whether `value`, an extra field as written, is an object that says `"must_understand": false`."""
    return is_object(value) and value.get("must_understand") is False


class ZarrV3ArrayMetadataUpdate(TypedDict, total=False, closed=True):
    """The members `ZarrV3ArrayMetadata.replace` takes: each in the form a document writes it, or `UNSET` to remove a member that a document may omit.

    The members a document may omit are `dimension_names`, `attributes`,
    `storage_transformers`, and any member the spec does not define. Those
    go in `extra_fields`, by key: each one given is set, or removed when
    given as `UNSET`, and the others are kept. A member is given by its own
    name only when the spec defines it, so a misspelled name is refused.
    """

    shape: tuple[int, ...]
    """The `shape` member: the length of each dimension."""
    data_type: ZarrV3DeclarationJSON
    """The `data_type` member: the data type of the array's elements."""
    chunk_grid: ZarrV3DeclarationJSON
    """The `chunk_grid` member: how the array is divided into chunks."""
    chunk_key_encoding: ZarrV3DeclarationJSON
    """The `chunk_key_encoding` member: how a chunk's grid coordinates become its store key."""
    fill_value: JSONValue
    """The `fill_value` member: the value of an element in a chunk that was never written."""
    codecs: tuple[ZarrV3DeclarationJSON, ...]
    """The `codecs` member: the codecs that encode each chunk, in order."""
    attributes: Mapping[str, JSONValue] | UNSET
    """The `attributes` member: user attributes.

    `UNSET` removes it, so the array has no attributes.
    """
    storage_transformers: tuple[ZarrV3DeclarationJSON, ...] | UNSET
    """The `storage_transformers` member: the storage transformers, in order.

    `UNSET` removes it, which means none.
    """
    dimension_names: tuple[str | None, ...] | UNSET
    """The `dimension_names` member: a name for each dimension, `None` for an unnamed one.

    `UNSET` removes it, which means every dimension is unnamed.
    """
    extra_fields: Mapping[str, ZarrV3ExtensionField | UNSET]
    """The members the spec does not define, by key: each one given is set, or removed when its value is `UNSET`, and any other is kept.

    A key the spec defines, or that `replace` takes by name, raises `TypeError`.
    """


class ZarrV3ArrayMetadata(Keyed):
    """A v3 array document, and the scope it was read in.

    The model is this pair. `to_json` returns the document as written,
    refined (arrays as tuples, string keys), and `context` is the scope.
    Every typed attribute is a view of the reading of the document in the
    scope. `data_type`, `chunk_grid`, `chunk_key_encoding`, and each codec
    and storage transformer are declarations as the scope read them: an
    `AcceptedDeclaration` (read by the definition that claims its name) or an
    `UnclaimedDeclaration`, and so is each member in `extra_fields`, which the
    spec does not define. `shape`, `fill_value`, `dimension_names` and
    `attributes` are the values the read refined. A
    model is only built by reading: the constructor reads `document` in
    `context` and raises `MetadataValidationError` with every problem, so
    no model is invalid. Two models are equal when their documents mean
    the same thing in their scopes, as the model key defines. The scope
    itself is not compared. `replace` reads new members in the model's own
    scope. `with_context` and `refined_in` read the document in another
    scope. A model pickles as its pair, provided the definitions in its
    scope can be pickled, which requires their functions to be defined at
    the top level of a module.
    """

    __slots__ = ("_context", "_document", "_members", "_reading", "_shown")

    zarr_format: Final[Literal[3]] = 3  # noqa: PYI064 - a bare Final does not narrow a union of models
    """The Zarr format version, `3`. A class constant: comparing it narrows a union of models."""
    node_type: Final[Literal["array"]] = "array"  # noqa: PYI064 - as above
    """The kind of node, `"array"`. A class constant: comparing it narrows a union of models."""

    def __init__(self, document: object, context: ZarrV3Context | None = None) -> None:
        context = scoped(context, CORE_AND_EXTENSIONS_CONTEXT)
        reading, members = read_array_v3(document, context)
        if members is None:
            raise MetadataValidationError(reading.problems)
        self._adopt(members.document, context, reading, members)

    @classmethod
    def _of(
        cls,
        document: dict[str, JSONValue],
        context: ZarrV3Context,
        reading: ZarrV3ArrayMetadataReading,
        members: ArrayMembersV3,
    ) -> ZarrV3ArrayMetadata:
        """Build a model of a document that a read found no problems with, holding that reading, without reading it again. The readers in this package build models through this method; pyright reports these calls as private use."""
        model = object.__new__(cls)
        model._adopt(document, context, reading, members)
        return model

    def _adopt(
        self,
        document: dict[str, JSONValue],
        context: ZarrV3Context,
        reading: ZarrV3ArrayMetadataReading,
        members: ArrayMembersV3,
    ) -> None:
        self._document = document
        self._context = context
        # The reading holds this model, in the form `read_array_metadata_v3`
        # returns it, no matter how the model was built.
        self._reading = dataclasses.replace(reading, metadata=self)
        self._members = members
        # The members the model exposes, read-only at every level.
        self._shown = (
            frozen(members.fill_value),
            frozen(members.attributes),
            frozen(members.extra_fields),
            MappingProxyType({key: held(extra) for key, extra in reading.extra_fields.items()}),
        )

    # --- the pair ---------------------------------------------------------

    @property
    def context(self) -> ZarrV3Context:
        """The scope the document was read in. `replace` reads new members in this scope."""
        return self._context

    @property
    def reading(self) -> ZarrV3ArrayMetadataReading:
        """The document as the scope read it: each declaration, the pipeline, and the chunk each codec receives."""
        return self._reading

    def to_json(self) -> ZarrV3ArrayMetadataJSON:
        """The document as written, refined. The result shares no objects with the model. Each JSON array is a tuple, as the package's JSON types spell an array, and each object a new `dict`: `json.dumps` writes the result, but it does not compare equal to what `json.loads` returns. To compare a model with a document, compare models: `from_json(document) == model`."""
        return cast("ZarrV3ArrayMetadataJSON", copied(self._document))

    def to_key_value(
        self, writer: JSONWriterLike = DEFAULT_JSON_WRITER
    ) -> Mapping[ZarrV3ArrayMetadataStoreKey, bytes]:
        """The document as a store holds it: JSON bytes at `zarr.json`, spelled by `writer`, a `JSONWriter` or a mapping of its settings.

        `NaN`, `Infinity` and `-Infinity` are written as bare tokens, as
        zarr-python writes them. A strict JSON parser rejects these tokens.
        """
        writes = JSONWriter.from_dict(writer)
        return {ZARR_V3_ARRAY_METADATA_STORE_KEY: writes.encode(self._document)}

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._document!r}, context={self._context!r})"

    def _canonical_document(self) -> Mapping[str, JSONValue]:
        """The document in its simplest equivalent spelling, as `canonical_array_document_v3` writes it."""
        return canonical_array_document_v3(self._reading, self._members)

    def _claims(self) -> Claims:
        """The claims the scope made for each name the document uses."""
        return claims_of(self._reading.declarations())

    def __reduce__(self) -> tuple[type[ZarrV3ArrayMetadata], tuple[object, ZarrV3Context]]:
        # Pickle the pair and read it again on load, so a model's reading
        # always matches its document.
        return type(self), (self._document, self._context)

    # --- typed views ------------------------------------------------------

    @property
    def shape(self) -> tuple[int, ...]:
        """The array's shape."""
        return self._members.shape

    @property
    def fill_value(self) -> JSONValue:
        """The fill value as written, read-only at every level."""
        return self._shown[0]

    @property
    def dimension_names(self) -> tuple[str | None, ...] | UNSET:
        """The dimension names; `UNSET` when the document writes none."""
        return self._members.dimension_names

    @property
    def attributes(self) -> Mapping[str, JSONValue]:
        """The attributes, read-only at every level; empty when the document writes none."""
        return self._shown[1]

    @property
    def extra_fields(
        self,
    ) -> Mapping[str, AcceptedDeclaration[ArrayExtraFieldDefinition[Any]] | UnclaimedDeclaration]:
        """Each member the spec does not define, by key, as the scope read it: an `AcceptedDeclaration` when a definition in scope claims the key, and an `UnclaimedDeclaration` otherwise."""
        return self._shown[3]

    @property
    def unclaimed_declarations(self) -> dict[Loc, UnclaimedDeclaration]:
        """Every declaration nothing in scope claims, at any depth, by its location in the document, except an extra field that says `"must_understand": false` and every declaration inside it, claimed or not, since a reader may ignore such a member whole.

        This answers whether a reader can open the array: the spec requires
        a reader to refuse a node with a declaration it does not understand, and
        the scope is what the reader understands. A codec inside a shard is
        located inside the shard's configuration. The model only reports
        these declarations; refusing to open is up to the reader.
        """
        return unclaimed_declarations_of(
            self._reading.declarations(), waived_members(self._shown[2])
        )

    @property
    def must_understand_fields(self) -> dict[str, ZarrV3ExtensionField]:
        """The extra fields, by key and as written, that no definition in scope reads and that a reader is obligated to understand.

        Each unclaimed member of `extra_fields` not explicitly waived with
        `must_understand: false` (the spec's implicit-true rule, https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1571-L1578). The scope is what
        the reader recognizes, so a compliant reader MUST fail to open the
        array when this is not empty. The model only reports these fields;
        refusing to open is up to the reader.
        """
        return must_understand_subset(self.extra_fields, self._shown[2])

    @property
    def data_type(self) -> AcceptedDeclaration[DataTypeDefinition[Any]] | UnclaimedDeclaration:
        """The data type, as the scope read it."""
        return held(self._reading.data_type)

    @property
    def chunk_grid(self) -> AcceptedDeclaration[ChunkGridDefinition[Any]] | UnclaimedDeclaration:
        """The chunk grid, as the scope read it."""
        return held(self._reading.chunk_grid)

    @property
    def chunk_key_encoding(
        self,
    ) -> AcceptedDeclaration[ChunkKeyEncodingDefinition[Any]] | UnclaimedDeclaration:
        """The chunk key encoding, as the scope read it."""
        return held(self._reading.chunk_key_encoding)

    @property
    def codecs(
        self,
    ) -> tuple[AcceptedDeclaration[CodecDefinition[Any]] | UnclaimedDeclaration, ...]:
        """The codecs, each as the scope read it, in pipeline order."""
        return tuple(held(stage.codec) for stage in self._reading.pipeline)

    @property
    def storage_transformers(
        self,
    ) -> tuple[AcceptedDeclaration[StorageTransformerDefinition[Any]] | UnclaimedDeclaration, ...]:
        """The storage transformers, each as the scope read it."""
        return tuple(held(entry) for entry in self._reading.storage_transformers)

    # --- changing ---------------------------------------------------------

    def replace(self, **members: Unpack[ZarrV3ArrayMetadataUpdate]) -> ZarrV3ArrayMetadata:
        """Return this model with `members` (as JSON) replacing the document's members, read in this model's own scope. A member set to `UNSET` is removed. A member the spec does not define is given in `extra_fields`.

        Raises `TypeError` for a member `replace` does not take. Raises
        `MetadataValidationError` when the resulting document has a
        problem. So members that depend on each other must be passed
        together, for example a `shape` with a grid that fits it.
        """
        changes = member_changes(
            members, ZarrV3ArrayMetadataUpdate, ArrayExtraFieldDefinition.spec_members
        )
        document: dict[str, object] = {**self._document, **changes}
        for key, value in changes.items():
            if value is UNSET:
                del document[key]
        return type(self)(document, context=self._context)

    def __replace__(self, /, **members: Unpack[ZarrV3ArrayMetadataUpdate]) -> ZarrV3ArrayMetadata:
        """Return `self.replace(**members)`, which `copy.replace(model, **members)` (Python 3.13) calls. It calls `replace` rather than being it, so a subclass that overrides `replace` changes what `copy.replace` does too."""
        return self.replace(**members)

    def canonicalize(self) -> ZarrV3ArrayMetadata:
        """Return this model with its document in its simplest equivalent spelling, read in this model's own scope.

        The result equals this model. Every model equal to this one, in
        this scope, gives the same document: `to_json` of each result is
        the same JSON, apart from the order of the members of an object,
        which `to_key_value` sorts with `JSONWriter(sort_keys=True)`. So
        the bytes that writer writes are the same for equal models, and
        are a key for what the document means.

        Each declaration is written as `canonical_of` writes it, each
        codec as `codec_for_chunk` writes it for the chunk it receives,
        and the fill value as `canonical_fill_value` writes it for the
        data type. `attributes` and `storage_transformers` are left out
        when empty, because a document without them means the same.
        Everything else is kept as written: `shape`, `dimension_names`,
        the attributes, and the configuration of a declaration nothing in
        scope claims, which only its own definition could simplify. Such
        a declaration in `data_type`, `chunk_grid`, `chunk_key_encoding`,
        `codecs` or `storage_transformers` is still written in the
        shortest form every reader accepts, without an empty
        `configuration` or a `must_understand` of `true`; an extra field
        keeps its `must_understand` as written. A document that is
        already in this spelling is returned as it is, in a new model.
        """
        return type(self)(self._normal_form, context=self._context)

    def with_context(self, context: ZarrV3Context | None = None) -> ZarrV3ArrayMetadata:
        """Return this document read in `context`, whatever that changes: a gain, a loss, or a conflict.

        Raises `MetadataValidationError` when the document has a problem
        in `context`. The existing reading is reused when `context` reads
        every claim identically.
        """
        context = scoped(context, CORE_AND_EXTENSIONS_CONTEXT)
        if disagreements(context, self._model_claims).agrees:
            return self._carried_to(self._of(self._document, context, self._reading, self._members))
        return type(self)(self._document, context=context)

    def refined_in(self, context: ZarrV3Context | None = None) -> ZarrV3ArrayMetadata:
        """Return this document read in `context`. `context` may claim names this scope left unclaimed, but must not contradict any claim.

        Raises `ScopeConflictError` when `context` reads a name with a
        different definition, or with no definition, where this scope read
        it with one. A loss of meaning is refused in the same way as a
        conflict. The error names each such name and its location in the
        document. Raises `MetadataValidationError` when a definition that
        `context` newly claims rejects what was written under its name: a
        gain can expose a problem. `with_context` reads the document in
        any scope.
        """
        context = scoped(context, CORE_AND_EXTENSIONS_CONTEXT)
        found = disagreements(context, self._model_claims)
        if len(found.conflicts) != 0:
            raise ScopeConflictError(
                located_conflicts(self._reading.declarations(), found.conflicts)
            )
        return self.with_context(context)

    def refines(self, other: ZarrV3ArrayMetadata) -> bool:
        """Whether this model holds everything `other` holds: its scope read every name that `other`'s scope read, with the same definition, and `other`'s document, read in this model's scope, is this model. So each codec is compared for the chunk it receives in this model, and the fill value in the spelling of this model's data type, whatever `other`'s scope knew of either. If `other`'s document has a problem in this scope, as when this model's data type rejects its fill value, this is not a refinement. False when `other` is not a v3 array."""
        return self._refines(other, lambda: other.with_context(self._context))

    # --- constructors -----------------------------------------------------

    @classmethod
    def create_default(
        cls,
        *,
        context: ZarrV3Context | None = None,
        **overrides: Unpack[ZarrV3ArrayMetadataUpdate],
    ) -> ZarrV3ArrayMetadata:
        """Return a scalar `uint8` array, with any document members in `overrides` applied, read in `context`. `overrides` takes what `replace` takes, including `UNSET` to drop a member.

        A member that depends on another is derived from it when that
        member is given and it is not:

        - `chunk_grid`, from `shape`: one regular chunk covering the array,
          with a length of 1 for a dimension of length 0, since "Chunk
          sizes must be greater than zero"
          (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/chunk-grids/regular-grid/index.rst#L40).
          One chunk is the simplest grid that fits, not a recommendation:
          a large array wants smaller chunks.
        - `fill_value`, from `data_type`: the data type's default, from its
          `fill_value_default`, such as `0`, `false` or `""`. A data type
          that has none, or that nothing in `context` claims, needs a
          `fill_value`.
        - `codecs`, from `data_type`: the array -> bytes codec its
          `array_bytes_codec_default` gives, such as `vlen-utf8` for
          `string`, and `bytes` with little `endian` for a data type that
          does not declare one or that nothing in `context` claims.

        A member given with a problem derives nothing, so the members
        derived from it keep their defaults, and the problem is the only
        one reported.

        Raises `MetadataValidationError` when the resulting document has a
        problem, with a note naming each member that was not given and
        its value. So members that depend on each other in other ways must
        be passed together, such as `dimension_names` with the `shape`
        they name.
        """
        context = scoped(context, CORE_AND_EXTENSIONS_CONTEXT)
        given = member_changes(
            overrides, ZarrV3ArrayMetadataUpdate, ArrayExtraFieldDefinition.spec_members
        )
        return created(
            cls,
            context,
            fixed={"zarr_format": 3, "node_type": "array"},
            defaults=_DEFAULT_MEMBERS,
            derived=_DERIVED_MEMBERS,
            given=given,
        )

    @classmethod
    def from_json(
        cls, data: object, *, context: ZarrV3Context | None = None
    ) -> ZarrV3ArrayMetadata:
        """Return the model of `data`, a v3 array document read in `context`.

        Raises `MetadataValidationError` with every problem the read finds.
        `read_array_metadata_v3` returns the reading this model is built
        from, and the problems of a document that has any.
        A declaration that nothing in `context` claims, such as an unknown
        codec or an unknown top-level member, is not a problem; the model
        lists each one a reader must understand in `unclaimed_declarations`.
        `read_openable_node_metadata_v3` reports each one as a problem.
        """
        return cls(data, context=context)

    @classmethod
    def from_key_value(
        cls, mapping: Mapping[StoreKey, bytes], *, context: ZarrV3Context | None = None
    ) -> ZarrV3ArrayMetadata:
        """Return the model of the array document at `zarr.json` in `mapping`, read in `context`.

        Raises `MetadataValidationError` when the key is missing, its bytes
        are not JSON, or the document is not valid. Raises `TypeError` for
        a scope of another format before any bytes are decoded.
        """
        context = scoped(context, CORE_AND_EXTENSIONS_CONTEXT)
        return cls(load_store_json(mapping, ZARR_V3_ARRAY_METADATA_STORE_KEY), context=context)


_DEFAULT_MEMBERS: Final[Mapping[str, object]] = MappingProxyType(
    {
        "shape": (),
        "fill_value": 0,
        "data_type": "uint8",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": ()}},
        "codecs": ({"name": "bytes", "configuration": {"endian": "little"}},),
        "chunk_key_encoding": {"name": "default"},
    }
)
"""The document of `ZarrV3ArrayMetadata.create_default` given nothing, without its `zarr_format` and `node_type`: a scalar `uint8` array."""


def _derived_chunk_grid(document: Mapping[str, object], context: ZarrV3Context) -> object:
    """One regular chunk covering an array of the document's `shape`, with a length of 1 for a dimension of length 0. The grid as it is when the shape has a problem, which the read reports."""
    lengths, _ = dimension_lengths(document, "shape")
    if lengths is None:
        return document["chunk_grid"]
    chunk_shape = tuple(max(length, 1) for length in lengths)
    return {"name": "regular", "configuration": {"chunk_shape": chunk_shape}}


def _derived_fill_value(document: Mapping[str, object], context: ZarrV3Context) -> object:
    """The default fill value of the document's `data_type` in `context`; `UNSET` when the data type has none or nothing in scope claims it. The fill value as it is when the data type has a problem, which the read reports."""
    data_type, problems = resolve(document["data_type"], DataTypeDefinition, context)
    if len(problems) != 0:
        return document["fill_value"]
    return default_fill_value(data_type)


def _derived_codecs(document: Mapping[str, object], context: ZarrV3Context) -> object:
    """The array -> bytes codec that the document's `data_type` declares in `context`, alone. The codecs as they are when nothing in scope claims the data type, or it has a problem, which the read reports."""
    data_type, problems = resolve(document["data_type"], DataTypeDefinition, context)
    if len(problems) != 0:
        return document["codecs"]
    codec = default_array_bytes_codec(data_type)
    return document["codecs"] if codec is UNSET else (codec,)


_DERIVED_MEMBERS: Final[tuple[Derived[ZarrV3Context], ...]] = (
    Derived("chunk_grid", "shape", _derived_chunk_grid),
    Derived("fill_value", "data_type", _derived_fill_value),
    Derived("codecs", "data_type", _derived_codecs),
)
"""The members of `ZarrV3ArrayMetadata.create_default` derived from a member given."""


def array_key_of(
    reading: ZarrV3ArrayMetadataReading, members: ArrayMembersV3
) -> tuple[object, ...]:
    """A key for what a v3 array document means, from its `reading` and refined `members`: the key of the model, as `normal_key` computes it from the claims the reading made and from `canonical_array_document_v3`. Two listings of one node are compared by it."""
    return normal_key(
        claims_of(reading.declarations()), canonical_array_document_v3(reading, members)
    )


def canonical_array_document_v3(
    reading: ZarrV3ArrayMetadataReading, members: ArrayMembersV3
) -> dict[str, JSONValue]:
    """A v3 array document in its simplest equivalent spelling, from its `reading` and refined `members`, as `ZarrV3ArrayMetadata.canonicalize` reads it.

    This is the one place that decides what a v3 array document means.
    The model's key is this document as JSON text, so two documents with
    one key are written the same way, apart from the order of the members
    of an object.
    """
    data_type = held(reading.data_type)
    spelled: dict[str, JSONValue] = {
        "data_type": simplest(data_type),
        "chunk_grid": simplest(reading.chunk_grid),
        "chunk_key_encoding": simplest(reading.chunk_key_encoding),
        "fill_value": spelled_canonically(data_type, members.fill_value),
        "codecs": tuple(_codec_spelled(stage) for stage in reading.pipeline),
        "storage_transformers": tuple(simplest(entry) for entry in reading.storage_transformers),
        **simplest_members(reading.extra_fields),
    }
    return canonical_members(
        members.document, spelled, empty=("attributes", "storage_transformers")
    )


def _codec_spelled(stage: Stage) -> JSONValue:
    """The codec of `stage`, from a read that found no problems, as `codec_for_chunk` writes it. Raises `TypeError` for a codec with no simplest spelling, which such a read cannot produce."""
    spelled = codec_for_chunk(stage)
    if spelled is None:
        msg = f"expected a codec a read found nothing wrong with, got {stage.codec!r}"
        raise TypeError(msg)
    return spelled


def read_array_metadata_v3(
    value: object, *, context: ZarrV3Context | None = None
) -> ZarrV3ArrayMetadataReading:
    """Read `value`, a v3 array document, in `context`, whatever it holds.

    The result holds everything the read finds: each extension point as
    `context` read it (an `AcceptedDeclaration` read by the definition that
    claims its name, an `UnclaimedDeclaration`, or a `RefusedDeclaration`), the chunks
    the codecs receive, each codec with the chunk it receives, every
    problem, and, when there are no problems, the document's model, which
    holds the same reading.

    The read checks the structure, and reads each extension point through
    the definition that claims its name in `context`. Examples of
    problems: a gzip `level` out of range, or a key that a codec's
    configuration does not declare. The fill value is checked against the
    data type as `context` read it (for example, an `int8` fill value of
    300). The chunk grid is checked against the shape (for example, a
    regular grid with chunk lengths for two dimensions, over an array with
    three). The codecs are read as a pipeline, in order, each checked
    against the chunk it receives (for example, a `transpose` whose
    `order` has a different number of axes, or a shard that its inner
    chunks do not divide). A shard's inner and index codecs are checked
    too. A name that nothing in `context` claims is not checked, and
    neither is a fill value of that data type. After a codec with such a
    name, the next codec receives a chunk with unknown shape and data
    type. The checks that compare one member with another (the fill
    value against the data type, the chunk grid and the dimension names
    against the shape, and the codecs as a pipeline) run only on a
    document that is typed (`compare_members`). Any other document reports
    what keeps it from being typed, and the problems of each declaration
    on its own, and its codecs are not read as a pipeline. So fixing one
    of those problems can show a problem between two members. Unknown
    top-level keys are allowed (they map to
    `extra_fields`). A reader must understand each one that does not
    declare `must_understand: false`; the model reports these as
    `must_understand_fields`, and every declaration a reader must
    understand, at any depth, as `unclaimed_declarations`.
    `read_openable_node_metadata_v3` reports each of those as a problem.

    To apply a policy over the declarations (for example, allow only the core
    spec's declarations), iterate over the reading's `declarations()`. A value that
    is not an object has no declarations.
    """
    context = scoped(context, CORE_AND_EXTENSIONS_CONTEXT)
    reading, members = read_array_v3(value, context)
    if members is None:
        return reading
    model = ZarrV3ArrayMetadata._of(members.document, context, reading, members)  # pyright: ignore[reportPrivateUsage]
    return model.reading
