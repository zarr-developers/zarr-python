"""The reader, the reading and the model of a Zarr v3 array document."""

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
from zarr_metadata.definition._claims import ContextConflictError, claims_of
from zarr_metadata.definition._context import disagreements, require_context
from zarr_metadata.definition._definition import (
    AcceptedDeclaration,
    ResolvedDeclaration,
    UnclaimedDeclaration,
    declarations_of,
    default_fill_value,
    envelope_of,
    fill_value_problems,
    held,
    resolve,
    resolve_refined,
    spelled_canonically,
    typed_document,
)
from zarr_metadata.model._json_writer import DEFAULT_JSON_WRITER, JSONWriter, JSONWriterLike
from zarr_metadata.model._keyed import Keyed, normal_key
from zarr_metadata.model._shared import (
    StoreKey,
    canonical_members,
    created,
    default_document,
    dimension_lengths,
    load_store_json,
    located_conflicts,
    member_changes,
    read_declarations,
    reading_of,
    refined_document,
    simplest,
    simplest_members,
    unclaimed_declarations_of,
    whole_document,
)
from zarr_metadata.v3._common import (
    ZarrV3DeclarationJSON,
    ZarrV3ExtensionField,
    ZarrV3MandatoryDeclarationJSON,
)
from zarr_metadata.v3._context import ZarrV3Context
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
    from collections.abc import Callable, Iterator, Sequence

    from zarr_metadata._typed_json import Loc
    from zarr_metadata.definition._claims import Claims
    from zarr_metadata.v3._definition import ExtraFieldDefinition
    from zarr_metadata.v3.array import ZarrV3ArrayMetadataStoreKey


def no_extra_fields() -> Mapping[str, ResolvedDeclaration[Any]]:
    """Return the default `extra_fields` of a reading.

    Returns
    -------
    Mapping of str to ResolvedDeclaration
        An empty read-only mapping.
    """
    return MappingProxyType({})


@dataclass(frozen=True, slots=True)
class ZarrV3ArrayMetadataReading:
    """A Zarr v3 array document as a context read it.

    Returned by `read_array_metadata_v3` and by `ZarrV3ArrayMetadata.reading`. It holds
    each declaration as the context read it, every problem the read found, and the model
    when there are no problems. An instance is frozen.

    `data_type`, `chunk_grid` and `chunk_key_encoding` are `UNSET` when the document has
    no such member. `pipeline` and `storage_transformers` are empty when the document
    has no such list.

    A reading that holds a model pickles as that model. It is restored as the reading of
    the restored model.
    """

    data_type: ResolvedDeclaration[DataTypeDefinition[Any]] | UNSET = UNSET
    """The data type declaration as the context read it.

    An `AcceptedDeclaration`, an `UnclaimedDeclaration` or a `RefusedDeclaration`.
    `UNSET` when the document has no `data_type` member.
    """
    chunk_grid: ResolvedDeclaration[ChunkGridDefinition[Any]] | UNSET = UNSET
    """The chunk grid declaration as the context read it.

    An `AcceptedDeclaration`, an `UnclaimedDeclaration` or a `RefusedDeclaration`.
    `UNSET` when the document has no `chunk_grid` member.
    """
    chunk_key_encoding: ResolvedDeclaration[ChunkKeyEncodingDefinition[Any]] | UNSET = UNSET
    """The chunk key encoding declaration as the context read it.

    An `AcceptedDeclaration`, an `UnclaimedDeclaration` or a `RefusedDeclaration`.
    `UNSET` when the document has no `chunk_key_encoding` member.
    """
    pipeline: tuple[Stage, ...] = ()
    """The codecs as a pipeline, one `Stage` per codec in document order.

    Each stage holds the codec as the context read it and the chunk it receives. The
    first codec receives a chunk of the chunk grid, with the array's data type. A codec
    that receives bytes has an `incoming` of None.

    The chunks are unknown in a document that does not meet the conditions listed
    under "Checks across the document" on the docs page "What the readers check". Every
    stage then has an `incoming` of None.
    """
    storage_transformers: tuple[ResolvedDeclaration[StorageTransformerDefinition[Any]], ...] = ()
    """The storage transformer declarations as the context read them, in document order.

    Empty when the document has none.
    """
    extra_fields: Mapping[str, ResolvedDeclaration[ArrayExtraFieldDefinition[Any]]] = (
        dataclasses.field(default_factory=no_extra_fields)
    )
    """The context's reading of each member the spec does not define, by member name.

    A member that no definition in the context claims is an `UnclaimedDeclaration`. Each
    declaration's `json` is the member alone, `{name: value}`. The mapping is read-only.
    """
    problems: tuple[ValidationProblem, ...] = ()
    """Every problem the read found.

    Empty when the document is valid in the context. Some checks compare one member with
    another: the fill value against the data type, the chunk grid and the dimension
    names against the shape, and the codecs as a pipeline. They run only on a document
    that meets the conditions listed under "Checks across the document" on the docs
    page "What the readers check". Fixing one problem can therefore reveal another.
    """
    metadata: ZarrV3ArrayMetadata | None = None
    """The model of the document when `problems` is empty, None otherwise.

    The model holds this reading.
    """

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
        """Yield every declaration in the document with its location.

        The order is:

        - `data_type`, `chunk_grid` and `chunk_key_encoding`, for those the document
          has, each at `(name,)`.
        - Each codec, at `("codecs", index)`.
        - Each storage transformer, at `("storage_transformers", index)`.
        - Each extra field, at `(name,)`.

        Each declaration is followed by the declarations nested in it, such as a shard's
        codecs or a struct's field types. `with_problems` pairs each declaration with
        its problems.

        Yields
        ------
        tuple of (Loc, ResolvedDeclaration)
            The location of a declaration in the document, and the declaration as the
            context read it.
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
    """Rebuild a reading from the values its `__reduce__` returns.

    The extra fields are wrapped in a read-only mapping.
    """
    values["extra_fields"] = MappingProxyType(values["extra_fields"])
    return ZarrV3ArrayMetadataReading(**values)


@dataclass(frozen=True, slots=True)
class ArrayMembersV3:
    """The members of a valid v3 array document that hold no declaration, refined.

    `shape`, `fill_value`, `dimension_names` and `attributes` hold the values of those
    members. `dimension_names` is `UNSET` and `attributes` is empty when the document
    has no such member. `extra_fields` holds the value of each extra field, keyed by
    member name.
    """

    shape: tuple[int, ...]
    fill_value: JSONValue
    dimension_names: tuple[str | None, ...] | UNSET
    attributes: Mapping[str, JSONValue]
    extra_fields: dict[str, JSONValue]
    document: dict[str, JSONValue]
    """The refined document that the model holds.

    Each member is as the read refined it, in the order the document writes them.
    """


def read_array_v3(
    value: object, context: ZarrV3Context, *, at: Loc = ()
) -> tuple[ZarrV3ArrayMetadataReading, ArrayMembersV3 | None]:
    """Read `value` as a v3 array document in `context`, without building its model.

    `read_array_metadata_v3` builds the model from the two values returned. A
    declaration object in the document, such as an `AcceptedDeclaration` built by hand,
    is not JSON and is refused as such.

    Parameters
    ----------
    value : object
        The document to read.
    context : ZarrV3Context
        The context to read the document in.
    at : Loc, optional
        The location of this document within the input document. Defaults to `()`. A
        document in consolidated metadata is three levels below its group's document.
        Nesting depth is counted from the root of the input document.

    Returns
    -------
    tuple of (ZarrV3ArrayMetadataReading, ArrayMembersV3 or None)
        The reading, whose `metadata` is None, and the members that hold no declaration,
        refined. The members are None when the document has a problem. The problems are
        located relative to this document.
    """
    if not is_object(value):
        return ZarrV3ArrayMetadataReading(problems=not_an_object(value)), None
    # The document is read in two steps. First its TypedDict types each
    # member, as its annotation says: the one statement of what a member
    # holds. Then what the annotations cannot say is checked: each
    # declaration as the context reads it, and then each member against
    # the members it depends on (`compare_members`).
    typed = typed_document(value, ZarrV3ArrayMetadataJSON, at)
    problems: list[ValidationProblem] = list(typed.problems)
    extra_fields, extra, found = read_extra_fields_v3(
        typed.extension_fields, ArrayExtraFieldDefinition, context, at
    )
    problems.extend(found)
    # Each declaration is read by `resolve`. It first checks the envelope.
    # The spec does not support a `must_understand` of `false` on a data
    # type, a chunk grid or a chunk key encoding
    # (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1580-L1581),
    # so it is a problem there. It is accepted on a codec and on a storage
    # transformer. A reader that does not understand such a declaration may
    # ignore it. The same holds for an unknown top-level extension *field*
    # with that member. Then `resolve` checks the configuration against the
    # definition in `context` that claims the name.
    declared, found = read_declarations(
        typed, ZarrV3ArrayMetadataJSON, ArrayDeclarationsV3, context, at
    )
    problems.extend(found)
    # The members are compared when the document is typed. Until then
    # nothing is known about the chunk the first codec receives, so the
    # codecs are not read as a pipeline. A typed document holds each
    # required member, so the context read each declaration named here.
    pipeline = unread_pipeline(declared.get("codecs", ()))
    document = typed.document
    if (
        document is not None
        and "data_type" in declared
        and "chunk_grid" in declared
        and "codecs" in declared
    ):
        pipeline, found = compare_members(
            document, declared["data_type"], declared["chunk_grid"], declared["codecs"]
        )
        problems.extend(found)
    reading = ZarrV3ArrayMetadataReading(
        data_type=declared.get("data_type", UNSET),
        chunk_grid=declared.get("chunk_grid", UNSET),
        chunk_key_encoding=declared.get("chunk_key_encoding", UNSET),
        pipeline=pipeline,
        storage_transformers=declared.get("storage_transformers", ()),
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


class ArrayDeclarationsV3(TypedDict, total=False):
    """The declarations of a v3 array document, as a context read them.

    A member has no key when the document leaves it out or it has a problem of its type.
    """

    data_type: ResolvedDeclaration[DataTypeDefinition[Any]]
    """The data type as the context read it."""
    chunk_grid: ResolvedDeclaration[ChunkGridDefinition[Any]]
    """The chunk grid as the context read it."""
    chunk_key_encoding: ResolvedDeclaration[ChunkKeyEncodingDefinition[Any]]
    """The chunk key encoding as the context read it."""
    codecs: tuple[ResolvedDeclaration[CodecDefinition[Any]], ...]
    """Each codec as the context read it."""
    storage_transformers: tuple[ResolvedDeclaration[StorageTransformerDefinition[Any]], ...]
    """Each storage transformer as the context read it."""


def compare_members(
    document: ZarrV3ArrayMetadataJSON,
    data_type: ResolvedDeclaration[DataTypeDefinition[Any]],
    chunk_grid: ResolvedDeclaration[ChunkGridDefinition[Any]],
    codecs: Sequence[ResolvedDeclaration[CodecDefinition[Any]]],
) -> tuple[tuple[Stage, ...], list[ValidationProblem]]:
    """Check each member of a typed v3 array document against the members it depends on.

    The checks need a typed document. `read_array_v3` runs them only when
    `TypedDocument.document` is not None. A problem that leaves the document untyped
    is therefore reported on its own.

    A declaration with a problem of its own is compared as the context read it. A data
    type or a chunk grid that is refused or unclaimed says nothing about the fill value,
    the shape or the chunk. A codec that a definition claims and refuses keeps that
    definition's kind and its place in the order of the codecs.

    Parameters
    ----------
    document : ZarrV3ArrayMetadataJSON
        The typed document.
    data_type : ResolvedDeclaration
        The `data_type` declaration as a context read it.
    chunk_grid : ResolvedDeclaration
        The `chunk_grid` declaration as a context read it.
    codecs : Sequence of ResolvedDeclaration
        The codec declarations as a context read them, in document order.

    Returns
    -------
    tuple of (tuple of Stage, list of ValidationProblem)
        The codecs read as a pipeline, and the problems found. The problems come in this
        order: the chunk grid's, the fill value's, the codecs', then the dimension
        names'.
    """
    shape = document["shape"]
    # The chunk grid is checked against the shape. The grid gives the chunk
    # lengths the first codec receives: one entry for each dimension of the
    # shape, None where the length is unknown.
    lengths, found = chunk_grid_lengths(chunk_grid, shape, ("chunk_grid",))
    problems = list(found)
    # The fill value is checked against the data type the context read. If
    # nothing in the context claims the data type, the fill value is not
    # checked.
    problems.extend(fill_value_problems(data_type, document["fill_value"], ("fill_value",)))
    # The codecs are read as a pipeline. The first codec receives the
    # grid's chunks, of the array's data type. The codecs are checked in
    # order, each against the chunk it receives.
    pipeline, found = read_pipeline(codecs, Chunk(lengths, data_type), ("codecs",))
    problems.extend(found)
    # The names are checked against the shape: one name for each dimension.
    names = document.get("dimension_names")
    if names is not None and len(names) != len(shape):
        problems.append(
            ValidationProblem(
                ("dimension_names",), "expected one name per dimension of shape", "invalid_value"
            )
        )
    return pipeline, problems


def read_extra_fields_v3(
    fields: Mapping[str, object],
    kind: type[ExtraFieldDefinition[Any]],
    context: ZarrV3Context,
    at: Loc,
) -> tuple[
    dict[str, JSONValue], dict[str, ResolvedDeclaration[Any]], tuple[ValidationProblem, ...]
]:
    """Read the members that a document's TypedDict does not declare as extra fields.

    A member that a definition in `context` claims is read by that definition and must
    be an object. Any other member is held as an `UnclaimedDeclaration` and need only be
    JSON.

    Parameters
    ----------
    fields : Mapping of str to object
        The members as written, keyed by member name (`TypedDocument.extension_fields`).
    kind : type of ExtraFieldDefinition
        The kind of extra field to read each member as.
    context : ZarrV3Context
        The context to read the members in.
    at : Loc
        The location of the document within the input document.

    Returns
    -------
    tuple of (dict, dict, tuple of ValidationProblem)
        Three values. The value of each member that is JSON, refined, keyed by member
        name. Each member as the context read it, keyed by member name. Every problem,
        located in the document.
    """
    values: dict[str, JSONValue] = {}
    declarations: dict[str, ResolvedDeclaration[Any]] = {}
    problems: list[ValidationProblem] = []
    envelope = envelope_of(kind)
    for key, value in fields.items():
        member = {key: value}
        definition = context.claimant(kind, key)
        refined, found = envelope.refined(member, (*at, key), claimed=definition is not None)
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
    """Return the unclaimed extra fields that a reader must understand.

    An extra field must be understood unless it says `"must_understand": false`. An
    implementation must fail to open a group or array that has an extra field it does
    not recognize and that does not say so
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1571-L1578).
    An extra field that a definition in the context claims is recognized. A value that
    is not an object cannot say `"must_understand": false` and always requires
    understanding.

    Parameters
    ----------
    declarations : Mapping of str to AcceptedDeclaration or UnclaimedDeclaration
        The extra fields as the context read them, keyed by member name.
    values : Mapping of str to ZarrV3ExtensionField
        The extra fields as written, keyed by member name.

    Returns
    -------
    dict of str to ZarrV3ExtensionField
        Each unclaimed extra field that does not say `"must_understand": false`, as
        written, keyed by member name.
    """
    return {
        name: values[name]
        for name, declaration in declarations.items()
        if isinstance(declaration, UnclaimedDeclaration) and not _waived(values[name])
    }


def _waived(value: object) -> bool:
    """Return whether `value` is an object that says `"must_understand": false`."""
    return is_object(value) and value.get("must_understand") is False


class ZarrV3ArrayMetadataUpdate(TypedDict, total=False, closed=True):
    """The keyword arguments of `ZarrV3ArrayMetadata.replace` and `create_default`.

    Each member is given as a document writes it. `dimension_names`, `attributes` and
    `storage_transformers` also take `UNSET`. `UNSET` removes the member. A member the
    spec does not define is given in `extra_fields`. No other name is accepted. A
    misspelled name therefore raises `TypeError`.
    """

    shape: tuple[int, ...]
    """The length of each dimension."""
    data_type: ZarrV3MandatoryDeclarationJSON
    """The declaration of the data type of the array's elements."""
    chunk_grid: ZarrV3MandatoryDeclarationJSON
    """The declaration of the chunk grid, the division of the array into chunks."""
    chunk_key_encoding: ZarrV3MandatoryDeclarationJSON
    """The declaration of how a chunk's grid coordinates become its store key."""
    fill_value: JSONValue
    """The value of an element in a chunk that was never written."""
    codecs: tuple[ZarrV3DeclarationJSON, ...]
    """The declarations of the codecs that encode each chunk, in order."""
    attributes: Mapping[str, JSONValue] | UNSET
    """The user attributes.

    `UNSET` removes the member. The array then has no attributes.
    """
    storage_transformers: tuple[ZarrV3DeclarationJSON, ...] | UNSET
    """The storage transformer declarations, in order.

    `UNSET` removes the member. The array then has no storage transformers.
    """
    dimension_names: tuple[str | None, ...] | UNSET
    """A name for each dimension, or `None` for an unnamed one.

    `UNSET` removes the member. Every dimension is then unnamed.
    """
    extra_fields: Mapping[str, ZarrV3ExtensionField | UNSET]
    """The members the spec does not define, keyed by member name.

    Each member given is set, or removed when its value is `UNSET`. Any other member is
    kept. Each value is the member's JSON value, not a declaration. A name that the spec
    defines, or that `replace` takes by name, raises `TypeError`.
    """


class ZarrV3ArrayMetadata(Keyed):
    """A valid Zarr v3 array document, paired with the context it was read in.

    The constructor reads `document` in `context`. No model is invalid. `to_json`
    returns the document as written, with each JSON array as a tuple. Every typed
    attribute is a view of `reading`:

    - `data_type`, `chunk_grid`, `chunk_key_encoding`, each codec, each storage
      transformer and each extra field is a declaration. It is an `AcceptedDeclaration`
      when a definition in the context claims its name, and an `UnclaimedDeclaration`
      otherwise.
    - `shape`, `fill_value`, `dimension_names` and `attributes` are the values as
      written, read-only at every level.

    `replace` reads new members in this model's context. `with_context` and `refined_in`
    read the document in another context.

    Parameters
    ----------
    document : object
        The document to read.
    context : ZarrV3Context, optional
        The context to read the document in. Defaults to `CORE_AND_EXTENSIONS_CONTEXT`.

    Raises
    ------
    MetadataValidationError
        If the document has a problem in `context`. The error holds every problem.
    TypeError
        If `context` is not a `ZarrV3Context`.

    Notes
    -----
    Two models are equal, and hash alike, when they have the same class, their documents
    are equal in their simplest equivalent spelling, and each name the documents use is
    claimed by the same definition. `canonicalize` returns that spelling. The order of
    the members of an object is not compared. The contexts are not compared.

    A model pickles as its document and its context, and is read again on load. The
    definitions in the context must be picklable. Their functions must be defined at the
    top level of a module.
    """

    __slots__ = ("_context", "_document", "_members", "_reading", "_shown")

    zarr_format: Final[Literal[3]] = 3  # noqa: PYI064 - a bare Final does not narrow a union of models
    """The Zarr format version, `3`.

    A class constant. Comparing it narrows a union of models.
    """
    node_type: Final[Literal["array"]] = "array"  # noqa: PYI064 - as above
    """The kind of node, `"array"`.

    A class constant. Comparing it narrows a union of models.
    """

    def __init__(
        self, document: object, context: ZarrV3Context = CORE_AND_EXTENSIONS_CONTEXT
    ) -> None:
        require_context(context, ZarrV3Context)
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
        """Build a model from a reading that found no problems, without reading again.

        The readers in this package build models through this method. Pyright reports
        these calls as private use.
        """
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
        """The context the document was read in."""
        return self._context

    @property
    def reading(self) -> ZarrV3ArrayMetadataReading:
        """The reading this model was built from.

        It holds the same declarations as the model. Its `pipeline` pairs each codec
        with the chunk it receives. Its `problems` is empty and its `metadata` is this
        model.
        """
        return self._reading

    def to_json(self) -> ZarrV3ArrayMetadataJSON:
        """Return a copy of the document as written.

        `json.dumps` writes the returned document. That document does not compare equal
        to what `json.loads` returns, because each JSON array is a tuple. To compare a
        model with a document, compare models: `from_json(document) == model`.

        Returns
        -------
        ZarrV3ArrayMetadataJSON
            The document, with each JSON array as a tuple and each object as a new
            `dict`. It shares no objects with the model.
        """
        return cast("ZarrV3ArrayMetadataJSON", copied(self._document))

    def to_key_value(
        self, writer: JSONWriterLike = DEFAULT_JSON_WRITER
    ) -> Mapping[ZarrV3ArrayMetadataStoreKey, bytes]:
        """Return the document as JSON bytes at the store key `zarr.json`.

        A float that is NaN or an infinity is written as a bare token when the writer's
        `allow_nan` is true.

        Parameters
        ----------
        writer : JSONWriter or mapping of its settings, optional
            How the JSON is spelled. Defaults to `JSONWriter()`.

        Returns
        -------
        Mapping of str to bytes
            A mapping with the single key `zarr.json`.

        Raises
        ------
        TypeError
            If `writer` is neither a `JSONWriter` nor a mapping of its settings, or if
            it has an unknown setting or a setting of the wrong type.
        ValueError
            If a setting has a value the writer does not allow, or if the document holds
            a NaN or an infinity and the writer's `allow_nan` is false.
        """
        writes = JSONWriter.from_dict(writer)
        return {ZARR_V3_ARRAY_METADATA_STORE_KEY: writes.encode(self._document)}

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._document!r}, context={self._context!r})"

    def _canonical_document(self) -> Mapping[str, JSONValue]:
        """The document as `canonical_array_document_v3` writes it."""
        return canonical_array_document_v3(self._reading, self._members)

    def _claims(self) -> Claims:
        """The claims the context made for each name the document uses."""
        return claims_of(self._reading.declarations())

    def __reduce__(self) -> tuple[type[ZarrV3ArrayMetadata], tuple[object, ZarrV3Context]]:
        # Pickle the pair and read it again on load, so a model's reading
        # always matches its document.
        return type(self), (self._document, self._context)

    # --- typed views ------------------------------------------------------

    @property
    def shape(self) -> tuple[int, ...]:
        """The length of each dimension."""
        return self._members.shape

    @property
    def fill_value(self) -> JSONValue:
        """The fill value as written, read-only at every level."""
        return self._shown[0]

    @property
    def dimension_names(self) -> tuple[str | None, ...] | UNSET:
        """The name of each dimension, with None for an unnamed one.

        `UNSET` when the document has no `dimension_names` member.
        """
        return self._members.dimension_names

    @property
    def attributes(self) -> Mapping[str, JSONValue]:
        """The attributes, read-only at every level.

        Empty when the document has no `attributes` member.
        """
        return self._shown[1]

    @property
    def extra_fields(
        self,
    ) -> Mapping[str, AcceptedDeclaration[ArrayExtraFieldDefinition[Any]] | UnclaimedDeclaration]:
        """Each member the spec does not define, as a declaration, keyed by member name.

        A declaration is an `AcceptedDeclaration` when a definition in the context
        claims the name, and an `UnclaimedDeclaration` otherwise. The value of a member
        is `declaration.to_json()[name]`. `replace` takes that value in its `extra_fields`,
        not the declaration.
        """
        return self._shown[3]

    @property
    def unclaimed_declarations(self) -> dict[Loc, UnclaimedDeclaration]:
        """The declarations a reader must understand that the context does not claim.

        A new `dict` on each access, keyed by location in the document. It covers
        declarations at any depth. A codec inside a shard is located inside the shard's
        configuration. A codec, a storage transformer or an extra field that says
        `"must_understand": false` is left out, with every declaration inside it,
        because a reader may ignore it whole.

        The spec requires a reader to refuse a node with a declaration it does not
        understand, and the context is what the reader understands. The model only
        reports these declarations. Refusing to open the array is up to the reader.
        To check a document with such a declaration left out, pass the revised document
        to `read_openable_node_metadata_v3`.
        """
        return unclaimed_declarations_of(self._reading.declarations())

    @property
    def must_understand_fields(self) -> dict[str, ZarrV3ExtensionField]:
        """The unclaimed extra fields that do not say `"must_understand": false`.

        A new `dict` on each access, holding each such extra field as written, keyed by
        member name. An extra field with no `must_understand` member is included. So is
        one whose value is not an object. An extra field that a definition in the
        context claims is never included.

        A compliant reader must fail to open the array when this is not empty
        (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1571-L1578).
        The model only reports these extra fields. Refusing to open the array is up to
        the reader.

        `unclaimed_declarations` reports the same members as declarations, by location,
        with every other unclaimed declaration a reader must understand.
        """
        return must_understand_subset(self.extra_fields, self._shown[2])

    @property
    def data_type(self) -> AcceptedDeclaration[DataTypeDefinition[Any]] | UnclaimedDeclaration:
        """The data type declaration.

        An `AcceptedDeclaration` when a definition in the context claims its name, an
        `UnclaimedDeclaration` otherwise.
        """
        return held(self._reading.data_type)

    @property
    def chunk_grid(self) -> AcceptedDeclaration[ChunkGridDefinition[Any]] | UnclaimedDeclaration:
        """The chunk grid declaration.

        An `AcceptedDeclaration` when a definition in the context claims its name, an
        `UnclaimedDeclaration` otherwise.
        """
        return held(self._reading.chunk_grid)

    @property
    def chunk_key_encoding(
        self,
    ) -> AcceptedDeclaration[ChunkKeyEncodingDefinition[Any]] | UnclaimedDeclaration:
        """The chunk key encoding declaration.

        An `AcceptedDeclaration` when a definition in the context claims its name, an
        `UnclaimedDeclaration` otherwise.
        """
        return held(self._reading.chunk_key_encoding)

    @property
    def codecs(
        self,
    ) -> tuple[AcceptedDeclaration[CodecDefinition[Any]] | UnclaimedDeclaration, ...]:
        """The codec declarations, in document order.

        Each is an `AcceptedDeclaration` or an `UnclaimedDeclaration`.
        """
        return tuple(held(stage.codec) for stage in self._reading.pipeline)

    @property
    def storage_transformers(
        self,
    ) -> tuple[AcceptedDeclaration[StorageTransformerDefinition[Any]] | UnclaimedDeclaration, ...]:
        """The storage transformer declarations, in document order.

        Each is an `AcceptedDeclaration` or an `UnclaimedDeclaration`. Empty when the
        document has none.
        """
        return tuple(held(entry) for entry in self._reading.storage_transformers)

    # --- changing ---------------------------------------------------------

    def replace(self, **members: Unpack[ZarrV3ArrayMetadataUpdate]) -> ZarrV3ArrayMetadata:
        """Return this model with `members` replacing the document's members.

        The resulting document is read in this model's context. No other member is
        adjusted to fit a change. Pass members that depend on each other together, for
        example a `shape` with a chunk grid that fits it.

        Parameters
        ----------
        **members : ZarrV3ArrayMetadataUpdate
            The members to set, each as a document writes it. `UNSET` removes a member.
            A member the spec does not define is given in `extra_fields`.

        Returns
        -------
        ZarrV3ArrayMetadata
            A new model of the changed document.

        Raises
        ------
        TypeError
            If a member is one `replace` does not take. If a name in `extra_fields` is
            one the spec defines or one `replace` takes by name. If a declaration is
            given where JSON is expected. Give `declaration.to_json()` for a
            declaration, and `declaration.to_json()[name]` for an extra field.
        MetadataValidationError
            If the resulting document has a problem.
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
        """Return `self.replace(**members)`.

        `copy.replace(model, **members)` calls this method on Python 3.13 and later. A
        subclass that overrides `replace` changes what `copy.replace` does too.
        """
        return self.replace(**members)

    def canonicalize(self) -> ZarrV3ArrayMetadata:
        """Return this model with its document in its simplest equivalent spelling.

        The returned model equals this model. Every model equal to this one, in this
        context, gives the same document, apart from the order of the members of an
        object. That order is kept as written. For bytes that are the same for equal
        models, write the returned model with
        `to_key_value(JSONWriter(sort_keys=True))`. Those bytes are a key for what the
        document means.

        The spelling is:

        - Each declaration is written as `canonical_of` writes it.
        - Each codec is written as `codec_for_chunk` writes it for the chunk it
          receives.
        - The fill value is written as `canonical_fill_value` writes it for the data
          type.
        - `attributes` and `storage_transformers` are left out when empty. A document
          without them means the same.
        - `shape`, `dimension_names` and the attributes are kept as written.
        - An unclaimed declaration keeps its configuration as written. Only its own
          definition could simplify it. In `data_type`, `chunk_grid`,
          `chunk_key_encoding`, `codecs` and `storage_transformers`, it is written in
          the shortest form every reader accepts, without an empty `configuration` or a
          `must_understand` of `true`. A `must_understand` of `false` on a codec or a
          storage transformer is kept. A Zarr v3.0 reader does not accept that member.
          An unclaimed extra field keeps its `must_understand` as written.

        A document that is already in this spelling is returned as it is, in a new
        model.

        Returns
        -------
        ZarrV3ArrayMetadata
            A new model, read in this model's context.
        """
        return type(self)(self._normal_form, context=self._context)

    def with_context(
        self, context: ZarrV3Context = CORE_AND_EXTENSIONS_CONTEXT
    ) -> ZarrV3ArrayMetadata:
        """Return the model of this document read in `context`.

        `context` may claim names that this model's context leaves unclaimed. It may
        leave unclaimed a name that this model's context claims, or claim it with
        another definition. `refined_in` allows only the first of these. The existing
        reading is reused when `context` claims every name the document uses
        identically.

        Parameters
        ----------
        context : ZarrV3Context, optional
            The context to read the document in. Defaults to
            `CORE_AND_EXTENSIONS_CONTEXT`.

        Returns
        -------
        ZarrV3ArrayMetadata
            The model of this document in `context`.

        Raises
        ------
        MetadataValidationError
            If the document has a problem in `context`.
        TypeError
            If `context` is not a `ZarrV3Context`.
        """
        require_context(context, ZarrV3Context)
        if disagreements(context, self._model_claims).agrees:
            return self._carried_to(self._of(self._document, context, self._reading, self._members))
        return type(self)(self._document, context=context)

    def refined_in(
        self, context: ZarrV3Context = CORE_AND_EXTENSIONS_CONTEXT
    ) -> ZarrV3ArrayMetadata:
        """Return the model of this document read in a context that keeps every claim.

        `context` may claim names that this model's context leaves unclaimed. It must
        claim every name that this model's context claims, with the same definition.
        `with_context` reads the document in any context.

        Parameters
        ----------
        context : ZarrV3Context, optional
            The context to read the document in. Defaults to
            `CORE_AND_EXTENSIONS_CONTEXT`.

        Returns
        -------
        ZarrV3ArrayMetadata
            The model of this document in `context`.

        Raises
        ------
        ContextConflictError
            If `context` claims a name with a different definition, or with no
            definition, where this model's context claims it with one. The error names
            each such name and its location in the document.
        MetadataValidationError
            If a definition that `context` newly claims rejects what the document writes
            under its name.
        TypeError
            If `context` is not a `ZarrV3Context`.
        """
        require_context(context, ZarrV3Context)
        found = disagreements(context, self._model_claims)
        if len(found.conflicts) != 0:
            raise ContextConflictError(
                located_conflicts(self._reading.declarations(), found.conflicts)
            )
        return self.with_context(context)

    def refines(self, other: ZarrV3ArrayMetadata) -> bool:
        """Return whether this model holds everything `other` holds.

        True when both of these hold:

        - Every name that `other`'s context claims in `other`'s document is claimed by
          the same definition in this model.
        - `other`'s document, read in this model's context, equals this model.

        Each codec is compared for the chunk it receives in this model. The fill value
        is compared in the spelling of this model's data type.

        Parameters
        ----------
        other : ZarrV3ArrayMetadata
            The model to compare with.

        Returns
        -------
        bool
            Whether this model refines `other`. False, without raising, when `other` is
            not of this model's exact class, or when its document has a problem in this
            model's context. An example of such a problem is a fill value that this
            model's data type rejects.
        """
        return self._refines(other, lambda: other.with_context(self._context))

    # --- constructors -----------------------------------------------------

    @classmethod
    def create_default(
        cls,
        *,
        context: ZarrV3Context = CORE_AND_EXTENSIONS_CONTEXT,
        **overrides: Unpack[ZarrV3ArrayMetadataUpdate],
    ) -> ZarrV3ArrayMetadata:
        """Return a scalar `uint8` array with the members in `overrides` applied.

        A member that is not given has this default:

        - `shape`: `()`
        - `data_type`: `uint8`
        - `fill_value`: `0`
        - `chunk_grid`: a `regular` grid with an empty `chunk_shape`
        - `codecs`: the `bytes` codec with little `endian`
        - `chunk_key_encoding`: `default`

        Three members are derived from another member, unless they are given:

        - `chunk_grid`, from `shape`: one regular chunk covering the array, with a
          length of 1 for a dimension of length 0, since "Chunk sizes must be greater
          than zero"
          (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/chunk-grids/regular-grid/index.rst#L40).
          One chunk is the simplest grid that fits, not a recommendation. A large array
          wants smaller chunks.
        - `fill_value`, from `data_type`: the data type's default, from its
          `fill_value_default`, such as `0`, `false` or `""`. A data type that has none,
          or that nothing in `context` claims, needs a `fill_value`. The default data
          type gets `0` in such a context.
        - `codecs`, from `data_type`: the array -> bytes codec its
          `array_bytes_codec_default` gives, such as `vlen-utf8` for `string`. A data
          type that does not declare one, or that nothing in `context` claims, keeps
          `bytes` with little `endian`.

        A member given with a problem derives nothing. The members derived from it keep
        their defaults. A member given as `UNSET` derives nothing either.

        Members that depend on each other in other ways must be passed together, such as
        `dimension_names` with the `shape` they name.

        Parameters
        ----------
        context : ZarrV3Context, optional
            The context to read the document in. Defaults to
            `CORE_AND_EXTENSIONS_CONTEXT`.
        **overrides : ZarrV3ArrayMetadataUpdate
            The members to set. They are what `replace` takes, including `UNSET` to drop
            a member.

        Returns
        -------
        ZarrV3ArrayMetadata
            The model of the resulting document.

        Raises
        ------
        MetadataValidationError
            If the resulting document has a problem. The error has a note naming each
            member that was not given and its value.
        TypeError
            If `context` is not a `ZarrV3Context`, or if `overrides` holds what
            `replace` does not take.
        """
        require_context(context, ZarrV3Context)
        given = member_changes(
            overrides, ZarrV3ArrayMetadataUpdate, ArrayExtraFieldDefinition.spec_members
        )
        document = default_document(
            context,
            fixed=_FIXED_MEMBERS,
            defaults=_DEFAULT_MEMBERS,
            derived=_DERIVED_MEMBERS,
            given=given,
        )
        return created(cls, context, document, fixed=_FIXED_MEMBERS, given=given)

    @classmethod
    def from_json(
        cls, data: object, *, context: ZarrV3Context = CORE_AND_EXTENSIONS_CONTEXT
    ) -> ZarrV3ArrayMetadata:
        """Return the model of `data`, a v3 array document read in `context`.

        Equivalent to `ZarrV3ArrayMetadata(data, context)`. A declaration that nothing in
        `context` claims, such as an unknown codec or an unknown top-level member, is
        not a problem. `unclaimed_declarations` lists each one a reader must understand.

        Parameters
        ----------
        data : object
            The decoded JSON of the document, not JSON text.
        context : ZarrV3Context, optional
            The context to read the document in. Defaults to
            `CORE_AND_EXTENSIONS_CONTEXT`.

        Returns
        -------
        ZarrV3ArrayMetadata
            The model of the document.

        Raises
        ------
        MetadataValidationError
            If the document has a problem in `context`. The error holds every problem.
        TypeError
            If `context` is not a `ZarrV3Context`.

        See Also
        --------
        read_array_metadata_v3 : Return the reading and its problems.
        read_openable_node_metadata_v3 : Report unclaimed declarations as problems.
        """
        return cls(data, context=context)

    @classmethod
    def from_key_value(
        cls,
        mapping: Mapping[StoreKey, bytes],
        *,
        context: ZarrV3Context = CORE_AND_EXTENSIONS_CONTEXT,
    ) -> ZarrV3ArrayMetadata:
        """Return the model of the array document at `zarr.json` in `mapping`.

        Other keys in `mapping` are ignored.

        Parameters
        ----------
        mapping : Mapping of str to bytes
            The store keys and the bytes at each.
        context : ZarrV3Context, optional
            The context to read the document in. Defaults to
            `CORE_AND_EXTENSIONS_CONTEXT`.

        Returns
        -------
        ZarrV3ArrayMetadata
            The model of the document.

        Raises
        ------
        MetadataValidationError
            If the key `zarr.json` is missing, its value is not bytes, its bytes are not
            JSON, or the document has a problem in `context`.
        TypeError
            If `context` is not a `ZarrV3Context`. This is raised before any bytes are
            decoded.
        """
        require_context(context, ZarrV3Context)
        return cls(load_store_json(mapping, ZARR_V3_ARRAY_METADATA_STORE_KEY), context=context)


_FIXED_MEMBERS: Final[Mapping[str, object]] = MappingProxyType(
    {"zarr_format": 3, "node_type": "array"}
)
"""The members every document of the model has."""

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
"""The default members of `ZarrV3ArrayMetadata.create_default`.

The document of a scalar `uint8` array, without its `zarr_format` and `node_type`.
"""


def _derived_chunk_grid(document: Mapping[str, object], context: ZarrV3Context) -> object:
    """Return one regular chunk covering an array of the document's `shape`.

    A dimension of length 0 gets a chunk length of 1. When the shape has a problem, the
    document's `chunk_grid` is returned as it is, and the read reports the problem.
    """
    lengths, _ = dimension_lengths(document, "shape")
    if lengths is None:
        return document["chunk_grid"]
    chunk_shape = tuple(max(length, 1) for length in lengths)
    return {"name": "regular", "configuration": {"chunk_shape": chunk_shape}}


def _derived_fill_value(document: Mapping[str, object], context: ZarrV3Context) -> object:
    """Return the default fill value of the document's `data_type` in `context`.

    `UNSET` when the data type has no default or nothing in `context` claims it. The
    document's `fill_value` is returned as it is in that case for the default data type.
    It is also returned as it is when the data type has a problem, and the read reports
    the problem.
    """
    data_type, problems = resolve(document["data_type"], DataTypeDefinition, context)
    if len(problems) != 0:
        return document["fill_value"]
    found = default_fill_value(data_type)
    if found is UNSET:
        default, _ = resolve(_DEFAULT_MEMBERS["data_type"], DataTypeDefinition, context)
        if data_type == default:
            return document["fill_value"]
    return found


def _derived_codecs(document: Mapping[str, object], context: ZarrV3Context) -> object:
    """Return the array -> bytes codec that the document's `data_type` declares, alone.

    The data type is read in `context`. When nothing in `context` claims the data type,
    or it has a problem, the document's `codecs` are returned as they are. The read
    reports the problem.
    """
    data_type, problems = resolve(document["data_type"], DataTypeDefinition, context)
    if len(problems) != 0:
        return document["codecs"]
    codec = default_array_bytes_codec(data_type)
    return document["codecs"] if codec is UNSET else (codec,)


_DERIVED_MEMBERS: Final[Mapping[str, Callable[[Mapping[str, object], ZarrV3Context], object]]] = (
    MappingProxyType(
        {
            "chunk_grid": _derived_chunk_grid,
            "fill_value": _derived_fill_value,
            "codecs": _derived_codecs,
        }
    )
)
"""The members that `ZarrV3ArrayMetadata.create_default` derives from another member."""


def default_array_metadata_v3(
    *,
    context: ZarrV3Context = CORE_AND_EXTENSIONS_CONTEXT,
    **members: Unpack[ZarrV3ArrayMetadataUpdate],
) -> ZarrV3ArrayMetadataJSON:
    """Return the document that `ZarrV3ArrayMetadata.create_default` reads.

    The members that are not given are defaults, or are derived from `shape` and
    `data_type`. They are derived once, when this function is called. Changing `shape` or
    `data_type` in the document afterwards does not change them.

    The document is not read, so it may have a problem for a reader to report. Each
    object and array in it is a copy, which the caller may change. A value that is not
    JSON is held as given.

    Parameters
    ----------
    context : ZarrV3Context, optional
        The context to find the definition of the `data_type` in. Defaults to
        `CORE_AND_EXTENSIONS_CONTEXT`.
    **members : ZarrV3ArrayMetadataUpdate
        The members to set. They are what `replace` takes, including `UNSET` to drop a
        member.

    Returns
    -------
    ZarrV3ArrayMetadataJSON
        The document.

    Raises
    ------
    TypeError
        If `context` is not a `ZarrV3Context`, or `members` holds what `replace`
        refuses with `TypeError`.
    MetadataValidationError
        If the document would have no value for a required member, such as the
        `fill_value` of a data type that has no default.
    """
    require_context(context, ZarrV3Context)
    document = default_document(
        context,
        fixed=_FIXED_MEMBERS,
        defaults=_DEFAULT_MEMBERS,
        derived=_DERIVED_MEMBERS,
        given=member_changes(
            members, ZarrV3ArrayMetadataUpdate, ArrayExtraFieldDefinition.spec_members
        ),
    )
    return cast(
        "ZarrV3ArrayMetadataJSON",
        whole_document(document, ZarrV3ArrayMetadataJSON.__required_keys__),
    )


def array_key_of(
    reading: ZarrV3ArrayMetadataReading, members: ArrayMembersV3
) -> tuple[object, ...]:
    """Return a key for what a v3 array document means.

    This is the key of the model. `normal_key` computes it from the claims the reading
    made and from `canonical_array_document_v3`. Two listings of one node are compared
    by it.

    Parameters
    ----------
    reading : ZarrV3ArrayMetadataReading
        The reading of the document, with no problems.
    members : ArrayMembersV3
        The refined members of the document.

    Returns
    -------
    tuple
        The key.
    """
    return normal_key(
        claims_of(reading.declarations()), canonical_array_document_v3(reading, members)
    )


def canonical_array_document_v3(
    reading: ZarrV3ArrayMetadataReading, members: ArrayMembersV3
) -> dict[str, JSONValue]:
    """Return a v3 array document in its simplest equivalent spelling.

    This function alone decides what a v3 array document means. The model's key holds
    this document as JSON text. Two documents with one key are therefore written the
    same way, apart from the order of the members of an object.
    `ZarrV3ArrayMetadata.canonicalize` reads this document.

    Parameters
    ----------
    reading : ZarrV3ArrayMetadataReading
        The reading of the document, with no problems.
    members : ArrayMembersV3
        The refined members of the document.

    Returns
    -------
    dict of str to JSONValue
        The document, with its members in the order the original writes them.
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
    """Return the codec of `stage` as `codec_for_chunk` writes it.

    `stage` comes from a read that found no problems.

    Raises
    ------
    TypeError
        If the codec has no simplest spelling. A read that found no problems cannot
        produce such a codec.
    """
    spelled = codec_for_chunk(stage)
    if spelled is None:
        msg = f"expected a codec a read found nothing wrong with, got {stage.codec!r}"
        raise TypeError(msg)
    return spelled


def read_array_metadata_v3(
    value: object, *, context: ZarrV3Context = CORE_AND_EXTENSIONS_CONTEXT
) -> ZarrV3ArrayMetadataReading:
    """Read `value` as a v3 array document in `context` and return the reading.

    A document with a problem does not raise. Its reading lists every problem and has no
    model. The reading holds each declaration as `context` read it: an
    `AcceptedDeclaration` read by the definition that claims its name, an
    `UnclaimedDeclaration`, or a `RefusedDeclaration`. It also pairs each codec with the
    chunk it receives.

    To apply a policy over the declarations, for example to allow only the core spec's
    declarations, iterate over the reading's `declarations()`. A value that is not an
    object has no declarations.

    Parameters
    ----------
    value : object
        The document to read.
    context : ZarrV3Context, optional
        The context to read the document in. Defaults to `CORE_AND_EXTENSIONS_CONTEXT`.

    Returns
    -------
    ZarrV3ArrayMetadataReading
        The reading. Its `metadata` is the document's model when `problems` is empty,
        and None otherwise. The model holds the same reading.

    Raises
    ------
    TypeError
        If `context` is not a `ZarrV3Context`.

    See Also
    --------
    read_openable_node_metadata_v3 : Report unclaimed declarations as problems.

    Notes
    -----
    The read checks:

    - The structure: every required member is present, and each member has its type.
    - Each declaration, through the definition that claims its name in `context`.
      Examples of problems: a gzip `level` out of range, or a member that a codec's
      configuration does not declare.
    - The chunk grid, against the shape. Example: a regular grid with chunk lengths for
      two dimensions, over an array with three.
    - The fill value, against the data type as `context` read it. Example: an `int8`
      fill value of 300.
    - The codecs, as a pipeline, in order, each against the chunk it receives. Examples:
      a `transpose` whose `order` has a different number of axes, or a shard that its
      inner chunks do not divide. A shard's inner and index codecs are checked too.
    - The dimension names, against the shape. There is one name for each dimension.

    A name that nothing in `context` claims is not checked. Neither is a fill value of a
    data type with such a name. After a codec with such a name, the next codec receives
    a chunk with unknown shape and data type.

    The last four checks compare one member with another. They run only on a document
    that meets the conditions listed under "Checks across the document" on the docs
    page "What the readers check". Any other document reports the problems of each
    member and of each declaration on its own. Its codecs are not read as a pipeline.
    Fixing one of those problems can therefore reveal a problem between two members.

    Unknown top-level members are allowed, and are held in `extra_fields`. A reader must
    understand each one that does not say `"must_understand": false`. The model reports
    these as `must_understand_fields`. It reports every declaration a reader must
    understand, at any depth, as `unclaimed_declarations`.
    """
    require_context(context, ZarrV3Context)
    reading, members = read_array_v3(value, context)
    if members is None:
        return reading
    model = ZarrV3ArrayMetadata._of(members.document, context, reading, members)  # pyright: ignore[reportPrivateUsage]
    return model.reading
