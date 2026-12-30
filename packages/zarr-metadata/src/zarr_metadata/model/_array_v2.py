"""The Zarr v2 array: its reader, its reading, and its model."""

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
    is_tuple,
    not_an_object,
    prefixed,
    refine_json,
    with_input,
)
from zarr_metadata._sentinel import UNSET
from zarr_metadata._typed_json import typeddict_keys
from zarr_metadata.definition._context import disagreements, require_context
from zarr_metadata.definition._definition import (
    AcceptedDeclaration,
    ResolvedDeclaration,
    UnclaimedDeclaration,
    declarations_of,
    default_fill_value,
    fill_value_problems,
    held,
    resolve,
    spelled_canonically,
    typed_document,
)
from zarr_metadata.definition._scope import ScopeConflictError, claims_of
from zarr_metadata.model._json_writer import DEFAULT_JSON_WRITER, JSONWriter, JSONWriterLike
from zarr_metadata.model._keyed import Keyed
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
    unclaimed_declarations_of,
    whole_document,
)
from zarr_metadata.v2._context import ZarrV2Context
from zarr_metadata.v2._declaration_json import ZarrV2DataTypeMetadata
from zarr_metadata.v2.array import (
    ZARR_V2_ARRAY_DEFAULT_DIMENSION_SEPARATOR,
    ZARR_V2_ARRAY_METADATA_STORE_KEY,
    ZarrV2ArrayDimensionSeparator,
    ZarrV2ArrayMetadataJSON,
    ZarrV2ArrayOrder,
)
from zarr_metadata.v2.attributes import ZARR_V2_ATTRIBUTES_STORE_KEY
from zarr_metadata.v2.codec import ZarrV2CodecMetadata
from zarr_metadata.v2.definition import (
    CORE_V2_CONTEXT,
    ZarrV2CodecDefinition,
    ZarrV2DataTypeDefinition,
)
from zarr_metadata.v2.group import ZARR_V2_GROUP_METADATA_STORE_KEY

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from zarr_metadata._typed_json import Loc
    from zarr_metadata.definition._scope import Claims
    from zarr_metadata.v2.array import ZarrV2ArrayMetadataStoreKey
    from zarr_metadata.v2.attributes import ZarrV2AttributesStoreKey


_ARRAY_METADATA_STANDARD_KEYS_V2: Final[frozenset[str]] = frozenset(
    typeddict_keys(ZarrV2ArrayMetadataJSON).members
)
"""The names of the members the spec defines in a merged v2 array document.

The merged document holds the `.zarray` members and `attributes` from `.zattrs`.
`extra_fields` never holds one of these names.
"""


def _is_canonical_dtype_v2(value: object) -> bool:
    """Return whether a validated v2 dtype writes every JSON array as a tuple."""
    if isinstance(value, str):
        return True
    if not is_tuple(value):
        return False
    for record in value:
        if not is_tuple(record):
            return False
        fields = record
        if not _is_canonical_dtype_v2(fields[1]):
            return False
        if len(fields) == 3 and not isinstance(fields[2], tuple):
            return False
    return True


@dataclass(frozen=True, slots=True)
class ArrayMembersV2:
    """The members of a v2 array document that hold no declaration, refined.

    Built only from a document that a read found no problems with.

    Attributes
    ----------
    shape : tuple of int
        The length of each dimension.
    chunks : tuple of int
        The length of a chunk along each dimension.
    fill_value : JSONValue
        The fill value as JSON. None is the document's `null`.
    order : {"C", "F"}
        The layout of elements within a chunk.
    dimension_separator : {".", "/"}
        The separator between chunk indices in a chunk key. `"."` when the document
        writes none.
    attributes : Mapping of str to JSONValue, or UNSET
        The user attributes. `UNSET` when the document has no `attributes` member.
    extra_fields : dict of str to JSONValue
        The members the spec does not define.
    document : dict of str to JSONValue
        The refined document that the model holds.
    """

    shape: tuple[int, ...]
    chunks: tuple[int, ...]
    fill_value: JSONValue
    order: ZarrV2ArrayOrder
    dimension_separator: ZarrV2ArrayDimensionSeparator
    attributes: Mapping[str, JSONValue] | UNSET
    extra_fields: dict[str, JSONValue]
    document: dict[str, JSONValue]
    """The refined document that the model holds.

    Each member is as the read refined it, in the order the document writes them.
    """


@dataclass(frozen=True, slots=True)
class ZarrV2ArrayMetadataReading:
    """The reading of a v2 array document in a context, valid or not.

    It holds the dtype, compressor and filter declarations, every problem the read
    found, and the model when there are no problems. The other members (`shape`,
    `chunks`, `order`, `fill_value`, the attributes) are available only on `metadata`.

    Each problem and each declaration is located in what was read. That is the
    document, or the documents of a node that `read_node_metadata_v2` reads, where
    `at` is `(".zarray",)`.
    """

    dtype: ResolvedDeclaration[ZarrV2DataTypeDefinition[Any]] | UNSET = UNSET
    """The `dtype` declaration as the context read it.

    `UNSET` when the document has no `dtype`.
    """
    compressor: ResolvedDeclaration[ZarrV2CodecDefinition[Any]] | UNSET | None = UNSET
    """The `compressor` declaration as the context read it.

    None when the document writes `null`. `UNSET` when the document has no
    `compressor`, or when its `compressor` is neither `null` nor an object.
    """
    filters: tuple[ResolvedDeclaration[ZarrV2CodecDefinition[Any]], ...] | UNSET | None = UNSET
    """The `filters` declarations in order, each as the context read it.

    None when the document writes `null`. `UNSET` when the document has no `filters`,
    or when its `filters` is neither `null` nor an array.
    """
    problems: tuple[ValidationProblem, ...] = ()
    """Every problem the read found in the document.

    The members are compared with each other only when each has its type
    (`compare_members_v2`). Fixing a problem here can then show another.
    """
    metadata: ZarrV2ArrayMetadata | None = None
    """The document's model when there are no problems, otherwise None.

    The model holds these declarations.
    """
    at: Loc = ()
    """The location of the document's declarations in what was read.

    `()` for a document read alone. `(".zarray",)` for the documents of a node. A
    model's own reading is of its merged document, at `()`.
    """

    def __reduce__(self) -> str | tuple[object, ...]:
        # Same as the v3 reading: pickle through the model, when there is one.
        if self.metadata is not None:
            return (_reading_at, (self.metadata, self.at))
        return object.__reduce__(self)

    def declarations(self) -> Iterator[tuple[Loc, ResolvedDeclaration[Any]]]:
        """Yield each declaration in the document with its location under `at`.

        The order is the dtype, then the compressor, then each filter at its index. Each
        declaration is followed by the declarations nested in it, such as the field
        types of a struct dtype. A member that is `UNSET` or None yields nothing.

        Yields
        ------
        tuple of (Loc, ResolvedDeclaration)
            The location of a declaration, and the declaration as the context read it.
        """
        if self.dtype is not UNSET:
            yield from declarations_of(self.dtype, (*self.at, "dtype"))
        if self.compressor is not UNSET and self.compressor is not None:
            yield from declarations_of(self.compressor, (*self.at, "compressor"))
        if self.filters is not UNSET and self.filters is not None:
            for index, entry in enumerate(self.filters):
                yield from declarations_of(entry, (*self.at, "filters", index))


def _reading_at(model: ZarrV2ArrayMetadata, at: Loc) -> ZarrV2ArrayMetadataReading:
    """Return the reading that `model` holds, with its declarations at `at`.

    Unpickling a reading that held a model rebuilds it with this function.
    """
    return dataclasses.replace(cast("ZarrV2ArrayMetadataReading", reading_of(model)), at=at)


def read_array_v2(
    value: object, context: ZarrV2Context
) -> tuple[ZarrV2ArrayMetadataReading, ArrayMembersV2 | None]:
    """Read a v2 array document once in a context, without building its model.

    A dtype or codec that `context` refuses is a problem. One that `context` does
    not claim is not a problem. `compressor` and `filters` are required members that
    may be `null`. When each member has its type, the members are compared with each
    other (`compare_members_v2`).

    Parameters
    ----------
    value : object
        The document: the `.zarray` members, optionally with an `attributes` member.
    context : ZarrV2Context
        The context that reads `dtype`, `compressor` and `filters`.

    Returns
    -------
    tuple of (ZarrV2ArrayMetadataReading, ArrayMembersV2 or None)
        The reading, without a model, and the other members, refined. The members
        are None when the document has a problem. The problems are located in the
        document.
    """
    if not is_object(value):
        return ZarrV2ArrayMetadataReading(problems=not_an_object(value)), None
    # The document is read in the two steps of a v3 document. First its
    # TypedDict types each member. Then what the annotations cannot say is
    # checked on the typed members: each declaration as the context reads
    # it, and each member against the others.
    #
    # The group document is closed ("Other keys MUST NOT be present",
    # https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L313).
    # The v2 array document is open: other keys "SHOULD NOT be present
    # within the metadata object and SHOULD be ignored by implementations"
    # (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L91-L92).
    # Its TypedDict is open too, so a member the TypedDict does not declare
    # is not a problem for being there.
    typed = typed_document(value, ZarrV2ArrayMetadataJSON, ())
    problems: list[ValidationProblem] = list(typed.problems)
    extra_fields, found = read_extra_fields_v2(typed.extension_fields)
    problems.extend(found)
    # A typestr is read by its family's definition, a list of field records
    # as a struct, and a codec by the definition that claims its id.
    read, listed, found = read_declarations(typed, context, ())
    problems.extend(found)
    document = typed.document
    if document is not None:
        problems.extend(compare_members_v2(document, read["dtype"]))
    reading = ZarrV2ArrayMetadataReading(
        dtype=read.get("dtype", UNSET),
        compressor=_compressor_read(typed.members, read),
        filters=_filters_read(typed.members, listed),
        problems=with_input(problems, value),
    )
    if document is None or len(problems) != 0:
        return reading, None
    return reading, ArrayMembersV2(
        shape=document["shape"],
        chunks=document["chunks"],
        fill_value=document["fill_value"],
        order=document["order"],
        dimension_separator=document.get(
            "dimension_separator", ZARR_V2_ARRAY_DEFAULT_DIMENSION_SEPARATOR
        ),
        attributes=document.get("attributes", UNSET),
        extra_fields=extra_fields,
        document=refined_document(value, document, extra_fields),
    )


def compare_members_v2(
    document: ZarrV2ArrayMetadataJSON, dtype: ResolvedDeclaration[ZarrV2DataTypeDefinition[Any]]
) -> list[ValidationProblem]:
    """Check each member of a typed v2 array document against the member it depends on.

    The checks need every required member present with its type. `read_array_v2` runs
    them only when `TypedDocument.document` is not None. A member that is missing or
    does not have its type is therefore reported on its own.

    A dtype with a problem of its own is compared as the context read it. A dtype that
    is refused or unclaimed says nothing about the fill value.

    Parameters
    ----------
    document : ZarrV2ArrayMetadataJSON
        The typed document.
    dtype : ResolvedDeclaration
        The `dtype` declaration as a context read it.

    Returns
    -------
    list of ValidationProblem
        The problems found. The problems of `chunks` come first, then the problems of
        the fill value.
    """
    problems: list[ValidationProblem] = []
    # "A list of integers defining the length of each dimension of a chunk
    # of the array" (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L59-L60):
    # a chunk has the array's dimensions, so one length for each.
    if len(document["chunks"]) != len(document["shape"]):
        problems.append(
            ValidationProblem(
                ("chunks",), "expected the same number of dimensions as shape", "invalid_value"
            )
        )
    # The fill value is checked against the dtype the context read. If
    # nothing in the context claims the dtype, the fill value is not checked.
    problems.extend(fill_value_problems(dtype, document["fill_value"], ("fill_value",)))
    return problems


def read_extra_fields_v2(
    fields: Mapping[str, object],
) -> tuple[dict[str, JSONValue], tuple[ValidationProblem, ...]]:
    """Read the members that the TypedDict of a v2 array document does not declare.

    A v2 document has no extension fields for a context to read. A reader ignores a
    member the spec does not define ("SHOULD be ignored by implementations",
    https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L91-L92).
    The member is still checked as JSON, because the array metadata "is encoded using
    JSON"
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L48).
    The `extra_items` of the TypedDict says the same.

    Parameters
    ----------
    fields : Mapping of str to object
        The members as written, keyed by member name (`TypedDocument.extension_fields`).

    Returns
    -------
    tuple of (dict of str to JSONValue, tuple of ValidationProblem)
        The value of each member that is JSON, refined, keyed by member name. Then
        every problem, located in the document.
    """
    values: dict[str, JSONValue] = {}
    problems: list[ValidationProblem] = []
    for key, value in fields.items():
        refined, found = refine_json(value, (key,))
        if len(found) == 0:
            values[key] = refined
        problems.extend(found)
    return values, tuple(problems)


def _compressor_read(
    members: Mapping[str, object], read: Mapping[str, ResolvedDeclaration[Any]]
) -> ResolvedDeclaration[ZarrV2CodecDefinition[Any]] | UNSET | None:
    """Return the `compressor` of a reading.

    `members` holds each member of the document that has no problem of its type
    (`TypedDocument.members`). `read` holds each declaration that a member holds
    directly, as the context read it. The result is the codec as the context read it,
    or None when the document writes `null`. It is `UNSET` when the document has no
    `compressor`, or when its `compressor` is neither an object nor `null`.
    """
    if "compressor" in read:
        return read["compressor"]
    return None if "compressor" in members else UNSET


def _filters_read(
    members: Mapping[str, object], listed: Mapping[str, Sequence[ResolvedDeclaration[Any]]]
) -> tuple[ResolvedDeclaration[ZarrV2CodecDefinition[Any]], ...] | UNSET | None:
    """Return the `filters` of a reading.

    `members` holds each member of the document that has no problem of its type
    (`TypedDocument.members`). `listed` holds the declarations of each member that
    holds a list of them, as the context read them. The result is each codec as the
    context read it, or None when the document writes `null`. It is `UNSET` when the
    document has no `filters`, or when its `filters` is neither an array nor `null`.
    The spec asks for "A list of JSON objects providing codec configurations, or null"
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L76-L79),
    so an empty list gives an empty tuple.
    """
    if "filters" not in members:
        return UNSET
    if members["filters"] is None:
        return None
    return tuple(listed.get("filters", ()))


NODE_FILES_V2: Final = (
    ZARR_V2_ARRAY_METADATA_STORE_KEY,
    ZARR_V2_GROUP_METADATA_STORE_KEY,
    ZARR_V2_ATTRIBUTES_STORE_KEY,
)
"""The store keys of the documents that describe a v2 node.

They are `.zarray` or `.zgroup`, and `.zattrs`.
"""


def decoded_node_files_v2(
    mapping: Mapping[StoreKey, bytes], keys: tuple[str, ...] = NODE_FILES_V2
) -> tuple[dict[str, object], tuple[ValidationProblem, ...]]:
    """Decode the JSON at each of `keys` that `mapping` holds.

    Parameters
    ----------
    mapping : Mapping of str to bytes
        Store keys and the bytes stored at them.
    keys : tuple of str, optional
        The store keys to decode. Defaults to `NODE_FILES_V2`.

    Returns
    -------
    tuple of (dict of str to object, tuple of ValidationProblem)
        The decoded JSON by store key, and the problems of each value that is not
        bytes holding JSON. A key that `mapping` does not hold is left out.
    """
    stored = cast("Mapping[str, bytes]", mapping)
    files: dict[str, object] = {}
    problems: list[ValidationProblem] = []
    for key in keys:
        if key not in stored:
            continue
        try:
            files[key] = load_store_json(mapping, key)
        except MetadataValidationError as error:
            problems.extend(error.problems)
    return files, tuple(problems)


def node_document_v2(
    files: Mapping[str, object], key: str, beside_attributes: ValidationProblem
) -> tuple[object, tuple[ValidationProblem, ...]]:
    """Merge the decoded documents of a v2 node into one document.

    The merged document is the JSON at `key`, with the JSON at `.zattrs` as its
    `attributes` member when `files` holds `.zattrs`.

    Parameters
    ----------
    files : Mapping of str to object
        The decoded JSON of each of the node's documents, by store key. It must hold
        `key`.
    key : str
        The store key of the node's own document, `.zarray` or `.zgroup`.
    beside_attributes : ValidationProblem
        The problem to report when the JSON at `key` itself holds `attributes`, which
        belong in `.zattrs`.

    Returns
    -------
    tuple of (object, tuple of ValidationProblem)
        The merged document, and the problems found in merging, located in `files`.
        When the JSON at `key` holds `attributes`, the problem is `beside_attributes`
        at that member, and the member is dropped before merging. The document's
        reader then still reports every other problem. JSON at `key` that is not an
        object is returned unchanged, for the document's reader to report.
    """
    document = files[key]
    if not is_object(document):
        return document, ()
    problems: tuple[ValidationProblem, ...] = ()
    if "attributes" in document:
        problems = prefixed(key, with_input((beside_attributes,), document))
        document = {name: value for name, value in document.items() if name != "attributes"}
    if ZARR_V2_ATTRIBUTES_STORE_KEY not in files:
        return document, problems
    return {**document, "attributes": files[ZARR_V2_ATTRIBUTES_STORE_KEY]}, problems


def read_array_node_v2(
    files: Mapping[str, object], context: ZarrV2Context
) -> ZarrV2ArrayMetadataReading:
    """Read the v2 array node whose decoded documents are `files`.

    Parameters
    ----------
    files : Mapping of str to object
        The decoded JSON of each of the node's documents, by store key. It must hold
        `.zarray`.
    context : ZarrV2Context
        The context to read the document in.

    Returns
    -------
    ZarrV2ArrayMetadataReading
        The reading, with `at` set to `(".zarray",)`. Each problem and each
        declaration is located under the store key of the document that holds it.

    Raises
    ------
    TypeError
        If `context` is not a `ZarrV2Context`.
    """
    document, problems = node_document_v2(
        files, ZARR_V2_ARRAY_METADATA_STORE_KEY, ARRAY_FILE_ATTRIBUTES
    )
    reading = read_array_metadata_v2(document, context=context)
    problems = (*problems, *in_files(reading.problems, ZARR_V2_ARRAY_METADATA_STORE_KEY, files))
    return dataclasses.replace(
        reading,
        problems=problems,
        metadata=reading.metadata if len(problems) == 0 else None,
        at=(ZARR_V2_ARRAY_METADATA_STORE_KEY,),
    )


def missing_store_key(key: str) -> MetadataValidationError:
    """Return the error for a `from_key_value` mapping that does not hold `key`.

    Parameters
    ----------
    key : str
        The store key of the node's own document.

    Returns
    -------
    MetadataValidationError
        An error with one `missing_key` problem at `(key,)`.
    """
    return MetadataValidationError((ValidationProblem((key,), "missing store key", "missing_key"),))


def in_files(
    problems: Sequence[ValidationProblem], key: str, files: Mapping[str, object]
) -> tuple[ValidationProblem, ...]:
    """Locate the problems of a merged v2 document under the store keys that hold them.

    Parameters
    ----------
    problems : Sequence of ValidationProblem
        Problems located in the merged document of a v2 node.
    key : str
        The store key of the node's `.zarray` or `.zgroup`. It may be a key of a
        `.zmetadata` document, such as `a/.zarray`.
    files : Mapping of str to object
        The node's decoded documents, by store key.

    Returns
    -------
    tuple of ValidationProblem
        The problems, relocated. A problem in `attributes` is placed under the node's
        `.zattrs` key when `files` holds that key. Every other problem is placed
        under `key`.
    """
    path, slash, _ = key.rpartition("/")
    attributes_key = f"{path}{slash}{ZARR_V2_ATTRIBUTES_STORE_KEY}"
    placed: list[ValidationProblem] = []
    for found in problems:
        if attributes_key in files and found.loc[:1] == ("attributes",):
            placed.append(dataclasses.replace(found, loc=(attributes_key, *found.loc[1:])))
        else:
            placed.append(dataclasses.replace(found, loc=(key, *found.loc)))
    return tuple(placed)


ARRAY_FILE_ATTRIBUTES: Final = ValidationProblem(
    ("attributes",),
    f"unexpected key 'attributes' in {ZARR_V2_ARRAY_METADATA_STORE_KEY}: an array's attributes "
    f"belong in {ZARR_V2_ATTRIBUTES_STORE_KEY}",
    "invalid_value",
)
"""The problem of a `.zarray` that holds `attributes`, which belong in `.zattrs`.

A `.zarray` may hold members the spec does not define. `attributes` is refused
because the merged document uses that name for the content of `.zattrs`. The
kind is `invalid_value`, not `unknown_key`.
"""


def read_array_metadata_v2(
    value: object, *, context: ZarrV2Context = CORE_V2_CONTEXT
) -> ZarrV2ArrayMetadataReading:
    """Read a v2 array document in a context, without raising for an invalid document.

    The reading holds the dtype, the compressor and each filter as `context` read
    them. Each is an `AcceptedDeclaration` read by the definition that claims the
    typestr or codec id, an `UnclaimedDeclaration`, or a `RefusedDeclaration`. A
    dtype or codec that `context` refuses is a problem. One that `context` does not
    claim is not a problem. When each member has its type, `chunks` is checked
    against `shape`, and `fill_value` is checked against the dtype when `context`
    claims it.

    Parameters
    ----------
    value : object
        The document: the `.zarray` members, optionally with the attributes under
        `attributes`.
    context : ZarrV2Context, optional
        The context to read the document in. Defaults to `CORE_V2_CONTEXT`.

    Returns
    -------
    ZarrV2ArrayMetadataReading
        The declarations, every problem, and the model when there are no problems.

    Raises
    ------
    TypeError
        If `context` is not a `ZarrV2Context`.
    """
    require_context(context, ZarrV2Context)
    reading, members = read_array_v2(value, context)
    if members is None:
        return reading
    model = ZarrV2ArrayMetadata._of(members.document, context, reading, members)  # pyright: ignore[reportPrivateUsage]
    return model.reading


class ZarrV2ArrayMetadataUpdate(TypedDict, total=False, closed=True):
    """The members that `ZarrV2ArrayMetadata.replace` and `create_default` take.

    Each member is given in the form a document writes it. `UNSET` removes a member
    that a document may omit. Those are `attributes` (no `.zattrs`),
    `dimension_separator` (read as `"."`), and any member the spec does not define.
    A document without a required member has a problem.

    A member the spec does not define goes in `extra_fields`. A member is given by
    its own name only when the spec defines it. A misspelled name raises
    `TypeError`.
    """

    shape: tuple[int, ...]
    """The `shape` member, the length of each dimension."""
    dtype: ZarrV2DataTypeMetadata
    """The `dtype` member.

    A NumPy typestr, or a list of field records for a structured data type.
    """
    chunks: tuple[int, ...]
    """The `chunks` member, the length of a chunk along each dimension of `shape`."""
    fill_value: JSONValue
    """The `fill_value` member, the value of an element in a chunk never written.

    `None` means no fill value.
    """
    order: ZarrV2ArrayOrder
    """The `order` member, the layout of elements within a chunk: `"C"` or `"F"`."""
    compressor: ZarrV2CodecMetadata | None
    """The `compressor` member, the configuration of the codec that compresses a chunk.

    `None` means no compressor.
    """
    filters: tuple[ZarrV2CodecMetadata, ...] | None
    """The `filters` member, the codec configurations applied before the compressor.

    The codecs are applied to each chunk in order. `None` means no filters.
    """
    dimension_separator: ZarrV2ArrayDimensionSeparator | UNSET
    """The `dimension_separator` member, `"."` or `"/"`.

    It separates a chunk's grid coordinates in its store key. `UNSET` removes the
    member. A document without it means `"."`.
    """
    attributes: Mapping[str, JSONValue] | UNSET
    """The `attributes` member, the user attributes that a store holds in `.zattrs`.

    The mapping replaces all existing attributes. `UNSET` removes the member, and
    the array then has no `.zattrs`.
    """
    extra_fields: Mapping[str, JSONValue | UNSET]
    """The members the spec does not define, by name.

    Each member given is set, or removed when its value is `UNSET`. Every other such
    member is kept. A name that the spec defines, or that `replace` takes by name,
    raises `TypeError`.
    """


class ZarrV2ArrayMetadata(Keyed):
    """A valid Zarr v2 array document and the context it was read in.

    The constructor reads `document` in `context`. No instance holds a document with
    a problem.

    Parameters
    ----------
    document : object
        The merged document: the `.zarray` members, plus `attributes` when a
        `.zattrs` holds them.
    context : ZarrV2Context, optional
        The context to read the document in. Defaults to `CORE_V2_CONTEXT`.

    Raises
    ------
    TypeError
        If `context` is not a `ZarrV2Context`.
    MetadataValidationError
        If the document has a problem. The error holds every problem.

    Notes
    -----
    `to_json` returns the document with the members it was given. The properties
    give what those members mean:

    - A document that omits `dimension_separator` means `"."`
      (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L81-L86).
      The `dimension_separator` property returns `"."`, and `to_json` writes no such
      member.
    - `attributes` is empty when there is no `.zattrs`. `to_json` and `to_key_value`
      write `attributes` and `.zattrs` only when the document has the member, even
      an empty one.
    - `dtype`, `compressor` and each filter are an `AcceptedDeclaration`, read by
      the definition in the context that claims the typestr or codec id, or an
      `UnclaimedDeclaration`.
    - A member the spec does not define is kept in `extra_fields`.

    Two models are equal when they have the same class, each name their documents
    use has the same claim, and their documents have the same simplest equivalent
    spelling (see `canonicalize`). A model whose document omits
    `dimension_separator` equals one whose document writes `"."`. The order of the
    members of an object is not compared.

    `replace` reads new members in the model's context. `with_context` and
    `refined_in` read the document in another context. Pickling stores the document
    and the context.
    """

    __slots__ = ("_context", "_document", "_members", "_reading", "_shown")

    zarr_format: Final[Literal[2]] = 2  # noqa: PYI064 - a bare Final does not narrow a union of models
    """The Zarr format version, `2`.

    A class constant. Comparing it narrows a union of models.
    """
    node_type: Final[Literal["array"]] = "array"  # noqa: PYI064 - as above
    """The kind of node, `"array"`.

    A class constant. Comparing it narrows a union of models. A v2 document does not
    write this member. Its `.zarray` store key says the node is an array.
    """

    def __init__(self, document: object, context: ZarrV2Context = CORE_V2_CONTEXT) -> None:
        require_context(context, ZarrV2Context)
        reading, members = read_array_v2(document, context)
        if members is None:
            raise MetadataValidationError(reading.problems)
        self._adopt(members.document, context, reading, members)

    @classmethod
    def _of(
        cls,
        document: dict[str, JSONValue],
        context: ZarrV2Context,
        reading: ZarrV2ArrayMetadataReading,
        members: ArrayMembersV2,
    ) -> ZarrV2ArrayMetadata:
        """Build a model from a reading that found no problems, without reading again.

        The readers in this package build models through this method. pyright reports
        these calls as private use.
        """
        model = object.__new__(cls)
        model._adopt(document, context, reading, members)
        return model

    def _adopt(
        self,
        document: dict[str, JSONValue],
        context: ZarrV2Context,
        reading: ZarrV2ArrayMetadataReading,
        members: ArrayMembersV2,
    ) -> None:
        self._document = document
        self._context = context
        self._reading = dataclasses.replace(reading, metadata=self)
        self._members = members
        # The members the model exposes, read-only at every level.
        self._shown = (
            frozen(members.fill_value),
            frozen({} if members.attributes is UNSET else members.attributes),
            frozen(members.extra_fields),
        )

    # --- the pair ---------------------------------------------------------

    @property
    def context(self) -> ZarrV2Context:
        """The context the document was read in.

        `replace` reads new members in it.
        """
        return self._context

    @property
    def reading(self) -> ZarrV2ArrayMetadataReading:
        """The reading this model was built from.

        It holds the dtype, the compressor and each filter as the context read them. It
        has no problems, and its `metadata` is this model.
        """
        return self._reading

    def to_json(self) -> ZarrV2ArrayMetadataJSON:
        """Return the merged document as new JSON.

        The result shares no objects with the model. Each JSON array is a tuple and each
        object a new `dict`. `json.dumps` writes the result, but it does not compare
        equal to what `json.loads` returns. To compare a model with a document, compare
        models: `from_json(document) == model`.

        `attributes` is included when the document has it, even empty. The stored
        `.zarray` excludes it. `to_key_value` splits the document as a store holds it
        (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L323-L330).

        Returns
        -------
        ZarrV2ArrayMetadataJSON
            The `.zarray` members, plus `attributes` when the document has it.
        """
        return cast("ZarrV2ArrayMetadataJSON", copied(self._document))

    def to_key_value(
        self, writer: JSONWriterLike = DEFAULT_JSON_WRITER
    ) -> Mapping[ZarrV2ArrayMetadataStoreKey | ZarrV2AttributesStoreKey, bytes]:
        """Return the document as a store holds it.

        Parameters
        ----------
        writer : JSONWriter or Mapping, optional
            The writer that encodes the JSON, or a mapping of its settings. Defaults to
            `DEFAULT_JSON_WRITER`.

        Returns
        -------
        Mapping of str to bytes
            `.zarray` without the attributes, and `.zattrs` with the attributes when the
            document has them, even if empty.

        Raises
        ------
        TypeError
            If `writer` is not a `JSONWriter` or a mapping of its settings, names an
            unknown setting, or gives a setting a value of the wrong type.
        ValueError
            If `writer` gives a setting a value it does not allow, or if the document
            holds a NaN or an infinity and the writer's `allow_nan` is false.
        """
        writes = JSONWriter.from_dict(writer)
        zarray = {key: value for key, value in self._document.items() if key != "attributes"}
        out: dict[ZarrV2ArrayMetadataStoreKey | ZarrV2AttributesStoreKey, bytes] = {
            ZARR_V2_ARRAY_METADATA_STORE_KEY: writes.encode(zarray)
        }
        if "attributes" in self._document:
            out[ZARR_V2_ATTRIBUTES_STORE_KEY] = writes.encode(self._document["attributes"])
        return out

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._document!r}, context={self._context!r})"

    def _canonical_document(self) -> Mapping[str, JSONValue]:
        """Return the document in its simplest equivalent spelling.

        This is the one place that decides what a v2 array document means. The model's
        key holds this document as JSON text.
        """
        compressor, filters = self.compressor, self.filters
        spelled: dict[str, JSONValue] = {
            "dtype": simplest(self.dtype),
            "fill_value": spelled_canonically(self.dtype, self._members.fill_value),
            "compressor": None if compressor is None else simplest(compressor),
            "filters": None if filters is None else tuple(simplest(entry) for entry in filters),
        }
        return canonical_members(
            self._document,
            spelled,
            empty=("attributes",),
            defaults={"dimension_separator": ZARR_V2_ARRAY_DEFAULT_DIMENSION_SEPARATOR},
        )

    def _claims(self) -> Claims:
        """Return the claim the context made for each name the document uses."""
        return claims_of(self._reading.declarations())

    def __reduce__(self) -> tuple[type[ZarrV2ArrayMetadata], tuple[object, ZarrV2Context]]:
        return type(self), (self._document, self._context)

    # --- typed views ------------------------------------------------------

    @property
    def shape(self) -> tuple[int, ...]:
        """The length of each dimension."""
        return self._members.shape

    @property
    def chunks(self) -> tuple[int, ...]:
        """The length of a chunk along each dimension."""
        return self._members.chunks

    @property
    def fill_value(self) -> JSONValue:
        """The fill value as JSON, not decoded to a scalar.

        JSON arrays are tuples. The value is read-only at every level. None is the
        document's `null`.
        """
        return self._shown[0]

    @property
    def order(self) -> ZarrV2ArrayOrder:
        """The layout of elements within a chunk, `"C"` or `"F"`."""
        return self._members.order

    @property
    def dimension_separator(self) -> ZarrV2ArrayDimensionSeparator:
        """The separator between chunk indices in a chunk key.

        `"."` when the document writes none.
        """
        return self._members.dimension_separator

    @property
    def unclaimed_declarations(self) -> dict[Loc, UnclaimedDeclaration]:
        """The declarations that nothing in the context claims, by location.

        The mapping is empty when the context claims the dtype and every codec. Each
        location is the one `reading.declarations()` gives. A field type of a struct
        dtype is located at its record and position.

        Use it to decide whether a reader can open the array. A reader cannot decode
        data with a dtype or a codec it does not understand, and the context is what the
        reader understands. The model only reports these declarations. Refusing to open
        is up to the reader.
        """
        return unclaimed_declarations_of(self._reading.declarations())

    @property
    def attributes(self) -> Mapping[str, JSONValue]:
        """The user attributes that `.zattrs` holds, read-only at every level.

        Empty when there is no `.zattrs`.
        """
        return self._shown[1]

    @property
    def extra_fields(self) -> Mapping[str, JSONValue]:
        """The members the spec does not define, as JSON, read-only at every level.

        `replace` takes the same values in its `extra_fields`.
        """
        return self._shown[2]

    @property
    def dtype(self) -> AcceptedDeclaration[ZarrV2DataTypeDefinition[Any]] | UnclaimedDeclaration:
        """The `dtype` declaration, accepted or unclaimed.

        An `AcceptedDeclaration` when a definition in the context claims the typestr.
        An `UnclaimedDeclaration` when nothing in the context claims it.
        """
        return held(self._reading.dtype)

    @property
    def compressor(
        self,
    ) -> AcceptedDeclaration[ZarrV2CodecDefinition[Any]] | UnclaimedDeclaration | None:
        """The `compressor` declaration, accepted or unclaimed.

        None when the document writes `null`.
        """
        compressor = self._reading.compressor
        return None if compressor is None else held(compressor)

    @property
    def filters(
        self,
    ) -> tuple[AcceptedDeclaration[ZarrV2CodecDefinition[Any]] | UnclaimedDeclaration, ...] | None:
        """The `filters` declarations in order, each accepted or unclaimed.

        None when the document writes `null`. An empty tuple when the document writes an
        empty array.
        """
        filters = self._reading.filters
        if filters is None:
            return None
        if filters is UNSET:
            msg = "expected filters a read found nothing wrong with, got UNSET"
            raise TypeError(msg)
        return tuple(held(entry) for entry in filters)

    # --- changing ---------------------------------------------------------

    def replace(self, **members: Unpack[ZarrV2ArrayMetadataUpdate]) -> ZarrV2ArrayMetadata:
        """Return this model with some of the document's members replaced.

        The new document is read in this model's context. Members that depend on each
        other must be passed together, for example a `dtype` with a fill value of that
        dtype.

        Parameters
        ----------
        **members : ZarrV2ArrayMetadataUpdate
            The members to set, each as JSON. A member given as `UNSET` is removed. See
            `ZarrV2ArrayMetadataUpdate`.

        Returns
        -------
        ZarrV2ArrayMetadata
            The model of the new document.

        Raises
        ------
        TypeError
            If a member name is unknown, or a declaration object is given in place of
            JSON. Also if `extra_fields` is not a mapping with string keys, or holds a
            member that the spec defines or that `replace` takes by name.
        MetadataValidationError
            If the resulting document has a problem.
        """
        changes = member_changes(
            members, ZarrV2ArrayMetadataUpdate, _ARRAY_METADATA_STANDARD_KEYS_V2
        )
        document: dict[str, object] = {**self._document, **changes}
        for key, value in changes.items():
            if value is UNSET:
                del document[key]
        return type(self)(document, context=self._context)

    def __replace__(self, /, **members: Unpack[ZarrV2ArrayMetadataUpdate]) -> ZarrV2ArrayMetadata:
        """Return `self.replace(**members)`.

        `copy.replace(model, **members)` (Python 3.13) calls this method. It calls
        `replace`, so a subclass that overrides `replace` also changes `copy.replace`.
        """
        return self.replace(**members)

    def canonicalize(self) -> ZarrV2ArrayMetadata:
        """Return this model with its document in its simplest equivalent spelling.

        The result equals this model. Every model equal to this one, in this context,
        gives the same document. `to_json` of each result is the same JSON, apart from
        the order of the members of an object. Pass `JSONWriter(sort_keys=True)` to
        `to_key_value` to get identical bytes for equal models. Those bytes are a key
        for what the document means.

        The dtype, the compressor and each filter are written as `canonical_of` writes
        them. The fill value is written as `canonical_fill_value` writes it for the
        dtype. A `dimension_separator` of `"."` and empty `attributes` are left out,
        because a document without them means the same. Everything else is kept
        unchanged: `shape`, `chunks`, `order`, the attributes, the members the spec does
        not define, and every declaration that nothing in the context claims.

        Returns
        -------
        ZarrV2ArrayMetadata
            The model of the canonical document, read in this model's context.
        """
        return type(self)(self._normal_form, context=self._context)

    def with_context(self, context: ZarrV2Context = CORE_V2_CONTEXT) -> ZarrV2ArrayMetadata:
        """Return this document read in another context.

        `context` may claim names that this model's context left unclaimed, leave
        unclaimed names that it claimed, or claim them with a different definition. The
        existing reading is reused when `context` reads every claim identically.

        Parameters
        ----------
        context : ZarrV2Context, optional
            The context to read the document in. Defaults to `CORE_V2_CONTEXT`.

        Returns
        -------
        ZarrV2ArrayMetadata
            The model of this document in `context`.

        Raises
        ------
        TypeError
            If `context` is not a `ZarrV2Context`.
        MetadataValidationError
            If the document has a problem in `context`.
        """
        require_context(context, ZarrV2Context)
        if disagreements(context, self._model_claims).agrees:
            return self._carried_to(self._of(self._document, context, self._reading, self._members))
        return type(self)(self._document, context=context)

    def refined_in(self, context: ZarrV2Context = CORE_V2_CONTEXT) -> ZarrV2ArrayMetadata:
        """Return this document read in a context that contradicts none of its claims.

        `context` may claim names that this model's context left unclaimed. The method
        differs from `with_context` only in raising `ScopeConflictError`.

        Parameters
        ----------
        context : ZarrV2Context, optional
            The context to read the document in. Defaults to `CORE_V2_CONTEXT`.

        Returns
        -------
        ZarrV2ArrayMetadata
            The model of this document in `context`.

        Raises
        ------
        TypeError
            If `context` is not a `ZarrV2Context`.
        ScopeConflictError
            If `context` reads a typestr or codec id with a different definition, or
            with no definition, where this model's context read it with one. The error
            names each one and its location in the document.
        MetadataValidationError
            If a definition that `context` claims rejects a declaration in the document.
        """
        require_context(context, ZarrV2Context)
        found = disagreements(context, self._model_claims)
        if len(found.conflicts) != 0:
            raise ScopeConflictError(
                located_conflicts(self._reading.declarations(), found.conflicts)
            )
        return self.with_context(context)

    def refines(self, other: ZarrV2ArrayMetadata) -> bool:
        """Return whether this model is `other` with at least as many names claimed.

        All of the following must hold:

        - `other` is of this model's exact class.
        - Every name that `other`'s context claimed is claimed here by the same
          definition. Names that `other` left unclaimed are not compared.
        - `other`'s document, read in this model's context, equals this model. The fill
          value is therefore compared in the spelling of this model's dtype.

        Parameters
        ----------
        other : ZarrV2ArrayMetadata
            The model to compare with.

        Returns
        -------
        bool
            False, without raising, when a condition fails. That includes an `other`
            whose document has a problem in this model's context, such as a fill value
            that this model's dtype rejects.
        """
        return self._refines(other, lambda: other.with_context(self._context))

    # --- constructors -----------------------------------------------------

    @classmethod
    def create_default(
        cls,
        *,
        context: ZarrV2Context = CORE_V2_CONTEXT,
        **overrides: Unpack[ZarrV2ArrayMetadataUpdate],
    ) -> ZarrV2ArrayMetadata:
        """Return a scalar `|u1` array with `overrides` applied, read in `context`.

        The default members are `shape` `()`, `chunks` `()`, `dtype` `"|u1"`,
        `fill_value` `0`, `order` `"C"`, `compressor` `null` and `filters` `null`.
        `dimension_separator` is left out of the document, which means `"."`.

        Two members are derived from another member, unless they are given:

        - `chunks`, from `shape`: one chunk covering the array, with a length of 1 for a
          dimension of length 0. One chunk is the simplest that fits, not a
          recommendation. A large array wants smaller chunks.
        - `fill_value`, from `dtype`: the dtype's default, from its
          `fill_value_default`, such as `0`, `false` or `""`. It is `null`, meaning no
          fill value, for a dtype that has no default (such as `|O`) or that nothing in
          `context` claims. The default dtype gets `0` in such a context.

        A member given with a problem derives nothing. The members derived from it keep
        their defaults.

        Parameters
        ----------
        context : ZarrV2Context, optional
            The context to read the document in. Defaults to `CORE_V2_CONTEXT`.
        **overrides : ZarrV2ArrayMetadataUpdate
            The document members to set. See `replace`. `UNSET` drops a member.

        Returns
        -------
        ZarrV2ArrayMetadata
            The model of the resulting document.

        Raises
        ------
        TypeError
            If `context` is not a `ZarrV2Context`, or `overrides` holds what `replace`
            refuses with `TypeError`.
        MetadataValidationError
            If the resulting document has a problem. The error has a note naming each
            member that was not given and its value. `chunks` given without `shape`
            must therefore have no dimensions, because the default shape has none.
        """
        require_context(context, ZarrV2Context)
        given = member_changes(
            overrides, ZarrV2ArrayMetadataUpdate, _ARRAY_METADATA_STANDARD_KEYS_V2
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
        cls, data: object, *, context: ZarrV2Context = CORE_V2_CONTEXT
    ) -> ZarrV2ArrayMetadata:
        """Return the model of a decoded v2 array document.

        Equivalent to `ZarrV2ArrayMetadata(data, context)`. To get the problems of an
        invalid document without raising, use `read_array_metadata_v2`.

        Parameters
        ----------
        data : object
            The decoded JSON of the document, not JSON text: the `.zarray` members, with
            the attributes under `attributes`.
        context : ZarrV2Context, optional
            The context to read the document in. Defaults to `CORE_V2_CONTEXT`.

        Returns
        -------
        ZarrV2ArrayMetadata
            The model of `data` in `context`.

        Raises
        ------
        TypeError
            If `context` is not a `ZarrV2Context`.
        MetadataValidationError
            If the document has a problem. The error holds every problem.
        """
        return cls(data, context=context)

    @classmethod
    def from_key_value(
        cls, mapping: Mapping[StoreKey, bytes], *, context: ZarrV2Context = CORE_V2_CONTEXT
    ) -> ZarrV2ArrayMetadata:
        """Return the model of the array stored at `.zarray` in a mapping.

        Parameters
        ----------
        mapping : Mapping of str to bytes
            Store keys and the bytes stored at them. `.zarray` is required. The
            attributes are read from `.zattrs` when that key exists. Every other key is
            ignored, including a `.zgroup`. `node_metadata_from_key_value_v2` reports a
            `.zgroup` beside the `.zarray` as a problem.
        context : ZarrV2Context, optional
            The context to read the document in. Defaults to `CORE_V2_CONTEXT`.

        Returns
        -------
        ZarrV2ArrayMetadata
            The model of the merged document in `context`.

        Raises
        ------
        TypeError
            If `context` is not a `ZarrV2Context`. Raised before any bytes are decoded.
        MetadataValidationError
            If `.zarray` is missing, a value is not bytes holding JSON, `.zarray` holds
            `attributes`, or the document has a problem. Each problem is located under
            its store key.
        """
        require_context(context, ZarrV2Context)
        files, problems = decoded_node_files_v2(
            mapping, (ZARR_V2_ARRAY_METADATA_STORE_KEY, ZARR_V2_ATTRIBUTES_STORE_KEY)
        )
        if len(problems) != 0:
            raise MetadataValidationError(problems)
        if ZARR_V2_ARRAY_METADATA_STORE_KEY not in files:
            raise missing_store_key(ZARR_V2_ARRAY_METADATA_STORE_KEY)
        reading = read_array_node_v2(files, context)
        if reading.metadata is None:
            raise MetadataValidationError(reading.problems)
        return reading.metadata


_FIXED_MEMBERS: Final[Mapping[str, object]] = MappingProxyType({"zarr_format": 2})
"""The members every document of the model has."""

_DEFAULT_MEMBERS: Final[Mapping[str, object]] = MappingProxyType(
    {
        "shape": (),
        "chunks": (),
        "dtype": "|u1",
        "fill_value": 0,
        "order": "C",
        "compressor": None,
        "filters": None,
    }
)
"""The document of `ZarrV2ArrayMetadata.create_default` given no overrides.

A scalar `|u1` array, without its `zarr_format` member.
"""


def _derived_chunks(document: Mapping[str, object], context: ZarrV2Context) -> object:
    """Return one chunk covering an array of the document's `shape`.

    A dimension of length 0 gets a chunk length of 1. When `shape` has a problem,
    the document's `chunks` is returned unchanged, and the read reports the problem.
    """
    lengths, _ = dimension_lengths(document, "shape")
    if lengths is None:
        return document["chunks"]
    return tuple(max(length, 1) for length in lengths)


def _derived_fill_value(document: Mapping[str, object], context: ZarrV2Context) -> object:
    """Return the default fill value of the document's `dtype` in `context`.

    None, the document's `null` (no fill value), when the dtype has no default or
    nothing in `context` claims it. The document's `fill_value` is returned unchanged
    in that case for the default dtype. It is also returned unchanged when `dtype` has
    a problem, and the read reports the problem.
    """
    dtype, problems = resolve(document["dtype"], ZarrV2DataTypeDefinition, context)
    if len(problems) != 0:
        return document["fill_value"]
    found = default_fill_value(dtype)
    if found is UNSET:
        default, _ = resolve(_DEFAULT_MEMBERS["dtype"], ZarrV2DataTypeDefinition, context)
        return document["fill_value"] if dtype == default else None
    return found


_DERIVED_MEMBERS: Final[Mapping[str, Callable[[Mapping[str, object], ZarrV2Context], object]]] = (
    MappingProxyType(
        {
            "chunks": _derived_chunks,
            "fill_value": _derived_fill_value,
        }
    )
)
"""The members that `ZarrV2ArrayMetadata.create_default` derives from another member."""


def default_array_metadata_v2(
    *, context: ZarrV2Context = CORE_V2_CONTEXT, **members: Unpack[ZarrV2ArrayMetadataUpdate]
) -> ZarrV2ArrayMetadataJSON:
    """Return the document that `ZarrV2ArrayMetadata.create_default` reads.

    The members that are not given are defaults, or are derived from `shape` and
    `dtype`. They are derived once, when this function is called. Changing `shape` or
    `dtype` in the document afterwards does not change them.

    The document is not read, so it may have a problem for a reader to report. Each
    object and array in it is a copy, which the caller may change. A value that is not
    JSON is held as given.

    Parameters
    ----------
    context : ZarrV2Context, optional
        The context to find the definition of the `dtype` in. Defaults to
        `CORE_V2_CONTEXT`.
    **members : ZarrV2ArrayMetadataUpdate
        The members to set. They are what `replace` takes, including `UNSET` to drop a
        member.

    Returns
    -------
    ZarrV2ArrayMetadataJSON
        The document.

    Raises
    ------
    TypeError
        If `context` is not a `ZarrV2Context`, or `members` holds what `replace`
        refuses with `TypeError`.
    MetadataValidationError
        If the document would have no value for a required member, such as a `dtype`
        given as `UNSET`.
    """
    require_context(context, ZarrV2Context)
    document = default_document(
        context,
        fixed=_FIXED_MEMBERS,
        defaults=_DEFAULT_MEMBERS,
        derived=_DERIVED_MEMBERS,
        given=member_changes(members, ZarrV2ArrayMetadataUpdate, _ARRAY_METADATA_STANDARD_KEYS_V2),
    )
    return cast(
        "ZarrV2ArrayMetadataJSON",
        whole_document(document, ZarrV2ArrayMetadataJSON.__required_keys__),
    )
