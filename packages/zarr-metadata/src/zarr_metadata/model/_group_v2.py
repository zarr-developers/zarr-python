"""Models and readers for Zarr v2 groups, nodes and consolidated metadata."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Literal, cast

from typing_extensions import TypeAliasType, TypedDict, Unpack

from zarr_metadata._common import JSONValue
from zarr_metadata._hierarchy import NodeType, tree_problems
from zarr_metadata._json import (
    MetadataValidationError,
    ValidationProblem,
    copied,
    frozen,
    is_json_object,
    is_object,
    missing_key,
    not_an_object,
    object_at,
    prefixed,
    refine_json,
    said,
    shown,
    with_input,
)
from zarr_metadata._sentinel import UNSET
from zarr_metadata.definition._claims import Conflict, ContextConflictError, claims_of
from zarr_metadata.definition._context import disagreements, require_context
from zarr_metadata.definition._definition import typed_document
from zarr_metadata.model._array_v2 import (
    ARRAY_FILE_ATTRIBUTES,
    ZarrV2ArrayMetadata,
    ZarrV2ArrayMetadataReading,
    decoded_node_files_v2,
    in_files,
    missing_store_key,
    node_document_v2,
    read_array_node_v2,
    read_array_v2,
)
from zarr_metadata.model._json_writer import DEFAULT_JSON_WRITER, JSONWriter, JSONWriterLike
from zarr_metadata.model._keyed import Keyed
from zarr_metadata.model._shared import (
    StoreKey,
    canonical_members,
    check_literal,
    default_document,
    load_store_json,
    located_conflicts,
    member_changes,
    reading_of,
    refined_document,
    unexpected_keys,
    whole_document,
)
from zarr_metadata.v2._context import ZarrV2Context
from zarr_metadata.v2.array import ZARR_V2_ARRAY_METADATA_STORE_KEY
from zarr_metadata.v2.attributes import ZARR_V2_ATTRIBUTES_STORE_KEY
from zarr_metadata.v2.consolidated import ZARR_V2_CONSOLIDATED_METADATA_STORE_KEY
from zarr_metadata.v2.definition import CORE_V2_CONTEXT
from zarr_metadata.v2.group import ZARR_V2_GROUP_METADATA_STORE_KEY, ZarrV2GroupMetadataJSON

if TYPE_CHECKING:
    from collections.abc import Iterator

    from zarr_metadata._typed_json import Loc
    from zarr_metadata.definition._claims import Claims
    from zarr_metadata.definition._definition import ResolvedDeclaration, UnclaimedDeclaration
    from zarr_metadata.v2.attributes import ZarrV2AttributesStoreKey
    from zarr_metadata.v2.consolidated import ZarrV2ConsolidatedMetadataStoreKey
    from zarr_metadata.v2.group import ZarrV2GroupMetadataStoreKey


@dataclass(frozen=True, slots=True)
class GroupMembersV2:
    """The refined members of a v2 group document that a read found no problems with."""

    attributes: Mapping[str, JSONValue] | UNSET
    """The attributes.

    `UNSET` when the document has none, which means the node has no `.zattrs`.
    """
    document: dict[str, JSONValue]
    """The refined document that the model holds.

    Each member is as the read refined it, in the order the document writes them.
    """


def read_group_v2(
    value: object,
) -> tuple[tuple[ValidationProblem, ...], GroupMembersV2 | None]:
    """Read `value`, a v2 group document, without building a model.

    The document is in the merged form: the `.zgroup` members, plus an optional
    `attributes` object from `.zattrs`. Its TypedDict types each member. A group has no
    declarations and no member that depends on another, so no context is needed. The
    TypedDict is closed ("Other keys MUST NOT be present",
    https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L313),
    so any other member is a problem.

    Parameters
    ----------
    value : object
        The document, of any type.

    Returns
    -------
    tuple of (tuple of ValidationProblem, GroupMembersV2 or None)
        The problems, located in the document, and the refined members. The members
        are None when the document has a problem.
    """
    if not is_object(value):
        return not_an_object(value), None
    typed = typed_document(value, ZarrV2GroupMetadataJSON, ())
    problems = with_input(typed.problems, value)
    document = typed.document
    if document is None:
        return problems, None
    return problems, GroupMembersV2(
        attributes=document.get("attributes", UNSET),
        document=refined_document(value, document, {}),
    )


_GROUP_FILE_ATTRIBUTES: Final = ValidationProblem(
    ("attributes",),
    f"unexpected key 'attributes' in {ZARR_V2_GROUP_METADATA_STORE_KEY}: a group's attributes "
    f"belong in {ZARR_V2_ATTRIBUTES_STORE_KEY}",
    "invalid_value",
)
"""The problem of a `.zgroup` that holds `attributes`, which belong in `.zattrs`.

Its kind is `invalid_value`, the kind a `.zarray` gets for the same member. The member
is not unknown: it is taken by the attributes. A caller who tolerates an unknown member
would drop the attributes this one holds.
"""


@dataclass(frozen=True, slots=True)
class ZarrV2GroupMetadataReading:
    """The reading of a Zarr v2 group document: its problems, or its model.

    A reader fills exactly one of `problems` and `metadata`. A group has no
    declarations, so the reading does not depend on the context.
    """

    problems: tuple[ValidationProblem, ...] = ()
    """Every problem found in the document. Empty when the document is valid."""
    metadata: ZarrV2GroupMetadata | None = None
    """The model of the document when there is no problem, otherwise None."""

    def declarations(self) -> Iterator[tuple[Loc, ResolvedDeclaration[Any]]]:
        """Return the declarations as read, which are none for a group.

        Returns
        -------
        Iterator of (Loc, ResolvedDeclaration)
            Always empty, because a group has no declarations.
        """
        return iter(())

    def __reduce__(self) -> str | tuple[object, ...]:
        # Same as the other readings: pickle through the model, when there is one.
        if self.metadata is not None:
            return (reading_of, (self.metadata,))
        return object.__reduce__(self)


def read_group_metadata_v2(
    value: object, *, context: ZarrV2Context = CORE_V2_CONTEXT
) -> ZarrV2GroupMetadataReading:
    """Read a Zarr v2 group document, returning its problems instead of raising.

    `value` is in the merged form: the `.zgroup` members, plus an optional `attributes`
    object from `.zattrs`. Any other member is a problem.

    Parameters
    ----------
    value : object
        The document to read.
    context : ZarrV2Context, optional
        The context the model holds. Defaults to `CORE_V2_CONTEXT`. A group has no
        declarations, so `context` does not affect the reading.

    Returns
    -------
    ZarrV2GroupMetadataReading
        Every problem found, or the model when there is none.

    Raises
    ------
    TypeError
        If `context` is not a `ZarrV2Context`.
    """
    require_context(context, ZarrV2Context)
    problems, members = read_group_v2(value)
    if members is None:
        return ZarrV2GroupMetadataReading(problems=problems)
    # The document was read above, so the model is built without reading
    # it again, as for a group in a `.zmetadata`.
    return ZarrV2GroupMetadata._of(members, context).reading  # pyright: ignore[reportPrivateUsage]


@dataclass(frozen=True, slots=True)
class ZarrV2UnknownNodeMetadataReading:
    """The reading of node files that hold both a `.zarray` and a `.zgroup`, or neither.

    It always has a problem and never a model. The problem says which case applies.
    """

    problems: tuple[ValidationProblem, ...]
    """The problems that say why the files describe no node."""

    @property
    def metadata(self) -> None:
        """The model, which is always None because there is no node to model."""
        return None

    def declarations(self) -> Iterator[tuple[Loc, ResolvedDeclaration[Any]]]:
        """Return the declarations as read, which are none.

        Returns
        -------
        Iterator of (Loc, ResolvedDeclaration)
            Always empty, because no document is read.
        """
        return iter(())


ZarrV2NodeMetadataReading = TypeAliasType(
    "ZarrV2NodeMetadataReading",
    ZarrV2ArrayMetadataReading | ZarrV2GroupMetadataReading | ZarrV2UnknownNodeMetadataReading,
)
"""The reading of a v2 node that `read_node_metadata_v2` returns.

It is the reading of an array, of a group, or of files that describe neither.
"""


def read_node_metadata_v2(
    files: Mapping[str, object], *, context: ZarrV2Context = CORE_V2_CONTEXT
) -> ZarrV2NodeMetadataReading:
    """Read the Zarr v2 node that `files` describe, as the node type the files declare.

    A v2 document does not name its node type. The file name does. A `.zarray` makes the
    node an array, read as `read_array_metadata_v2` reads it. A `.zgroup` makes it a
    group, read as `read_group_metadata_v2` reads it. In both cases the attributes come
    from `.zattrs`.

    Parameters
    ----------
    files : Mapping of str to object
        The decoded JSON of each of the node's files, keyed by file name: `.zarray` or
        `.zgroup`, and `.zattrs` when there is one. Any other key is ignored. The JSON
        can come from a store, or from the entries of a `.zmetadata`.
    context : ZarrV2Context, optional
        The context an array's declarations are read in. Defaults to `CORE_V2_CONTEXT`.

    Returns
    -------
    ZarrV2NodeMetadataReading
        The reading of the array or of the group. A `ZarrV2UnknownNodeMetadataReading`
        with one problem when `files` hold both a `.zarray` and a `.zgroup`, or neither.

    Raises
    ------
    TypeError
        If `context` is not a `ZarrV2Context`.

    See Also
    --------
    node_metadata_from_key_value_v2 : Decode the bytes a store holds, then read them.
    read_node_metadata_v3 : The v3 counterpart, which reads one `zarr.json`.

    Notes
    -----
    A `.zarray` or `.zgroup` that holds `attributes` itself gives the reading of its
    node type with no model. That problem comes first, followed by the problems of the
    rest of the file.

    Each problem is located in the file that holds it, such as `(".zarray", "order")` or
    `(".zattrs", "x")`. The declarations of an array's reading are located the same way:
    the `at` of the reading is `(".zarray",)`. The `reading` of a model locates
    declarations in the merged document instead, at `("dtype",)`.
    """
    require_context(context, ZarrV2Context)
    is_array = ZARR_V2_ARRAY_METADATA_STORE_KEY in files
    is_group = ZARR_V2_GROUP_METADATA_STORE_KEY in files
    if is_array and is_group:
        both = ValidationProblem(
            (ZARR_V2_GROUP_METADATA_STORE_KEY,),
            f"a node is an array or a group, not both: a {ZARR_V2_ARRAY_METADATA_STORE_KEY} is beside it",
            "invalid_value",
        )
        return ZarrV2UnknownNodeMetadataReading((both,))
    if is_array:
        return read_array_node_v2(files, context)
    if is_group:
        return _read_group_node_v2(files, context)
    neither = ValidationProblem(
        (),
        f"expected a {ZARR_V2_ARRAY_METADATA_STORE_KEY} or a {ZARR_V2_GROUP_METADATA_STORE_KEY}",
        "missing_key",
    )
    return ZarrV2UnknownNodeMetadataReading((neither,))


def _read_group_node_v2(
    files: Mapping[str, object], context: ZarrV2Context
) -> ZarrV2GroupMetadataReading:
    """Read the v2 group node in `files`, locating each problem in its file.

    `files` must hold a `.zgroup`. The reading is the one `read_node_metadata_v2`
    returns for a group.
    """
    document, problems = node_document_v2(
        files, ZARR_V2_GROUP_METADATA_STORE_KEY, _GROUP_FILE_ATTRIBUTES
    )
    reading = read_group_metadata_v2(document, context=context)
    problems = (*problems, *in_files(reading.problems, ZARR_V2_GROUP_METADATA_STORE_KEY, files))
    if len(problems) != 0:
        return ZarrV2GroupMetadataReading(problems=problems)
    return reading


def node_metadata_from_key_value_v2(
    mapping: Mapping[StoreKey, bytes], *, context: ZarrV2Context = CORE_V2_CONTEXT
) -> ZarrV2NodeMetadata:
    """Return the model of the Zarr v2 node whose files are in `mapping`.

    Each file is decoded, then read as `read_node_metadata_v2` reads it.

    Parameters
    ----------
    mapping : Mapping of str to bytes
        The keys and bytes of a store. Only `.zarray`, `.zgroup` and `.zattrs` are read.
        Any other key is ignored.
    context : ZarrV2Context, optional
        The context an array's declarations are read in. Defaults to `CORE_V2_CONTEXT`.

    Returns
    -------
    ZarrV2NodeMetadata
        The model of the array or of the group.

    Raises
    ------
    MetadataValidationError
        If a file is not bytes of JSON, if `mapping` holds both a `.zarray` and a
        `.zgroup` or neither, or if the node's document is not valid. Files that cannot
        be decoded are reported first, before anything is read. Otherwise the error
        holds every problem of the reading.
    TypeError
        If `context` is not a `ZarrV2Context`. This is checked before any bytes are
        decoded.
    """
    require_context(context, ZarrV2Context)
    files, problems = decoded_node_files_v2(mapping)
    if len(problems) != 0:
        raise MetadataValidationError(problems)
    reading = read_node_metadata_v2(files, context=context)
    if reading.metadata is None:
        raise MetadataValidationError(reading.problems)
    return reading.metadata


class ZarrV2GroupMetadataUpdate(TypedDict, total=False):
    """The members that `ZarrV2GroupMetadata.replace` and `create_default` accept."""

    attributes: Mapping[str, JSONValue] | UNSET
    """The user attributes, in the form a `.zattrs` holds them.

    `UNSET` removes the member. The group then has no `.zattrs`.
    """


class ZarrV2GroupMetadata(Keyed):
    """The model of a Zarr v2 group document, with the context it holds.

    The model holds the merged document: the `.zgroup` members, plus `attributes` when a
    `.zattrs` exists. The `attributes` property is empty when no `.zattrs` exists. The
    document still tells the two cases apart: `to_json` and `to_key_value` write
    `attributes` and `.zattrs` only when a `.zattrs` exists, even an empty one.

    A group has no declarations, so the context does not affect how the document is
    read. The model holds one for consistency with the other models.

    Two groups are equal when their attributes are the same JSON. A group with no
    `.zattrs` equals a group with an empty one. Equality ignores the context and the
    order of the members of an object.

    Parameters
    ----------
    document : object
        The group document in the merged form.
    context : ZarrV2Context, optional
        The context the model holds. Defaults to `CORE_V2_CONTEXT`.

    Raises
    ------
    MetadataValidationError
        If `document` is not valid. The error holds every problem.
    TypeError
        If `context` is not a `ZarrV2Context`.
    """

    __slots__ = ("_context", "_document", "_members", "_shown")

    _context: ZarrV2Context
    _members: GroupMembersV2
    _document: dict[str, JSONValue]
    _shown: Mapping[str, JSONValue]

    zarr_format: Final[Literal[2]] = 2  # noqa: PYI064 - a bare Final does not narrow a union of models
    """The Zarr format version, `2`.

    A class constant. Comparing it narrows a union of models.
    """
    node_type: Final[Literal["group"]] = "group"  # noqa: PYI064 - as above
    """The kind of node, `"group"`.

    A class constant. Comparing it narrows a union of models. A v2 document does not
    write this member. Its `.zgroup` key says that the node is a group.
    """

    def __init__(self, document: object, context: ZarrV2Context = CORE_V2_CONTEXT) -> None:
        require_context(context, ZarrV2Context)
        problems, members = read_group_v2(document)
        if members is None:
            raise MetadataValidationError(problems)
        self._adopt(members, context)

    @classmethod
    def _of(cls, members: GroupMembersV2, context: ZarrV2Context) -> ZarrV2GroupMetadata:
        """Build a model from the members of a document that a read found no problems with.

        `members` is what `read_group_v2` returned. The document is not read again. The
        readers in this package build models through this method. Pyright reports these
        calls as private use.
        """
        model = object.__new__(cls)
        model._adopt(members, context)
        return model

    def _adopt(self, members: GroupMembersV2, context: ZarrV2Context) -> None:
        """Hold the members of a document that a read found no problems with.

        The refined document shares no objects with the input.
        """
        self._document = members.document
        self._context = context
        self._members = members
        # The attributes the model exposes, read-only at every level.
        self._shown = frozen({} if members.attributes is UNSET else members.attributes)

    @property
    def reading(self) -> ZarrV2GroupMetadataReading:
        """The reading that holds this model and no problems."""
        return ZarrV2GroupMetadataReading(metadata=self)

    @property
    def context(self) -> ZarrV2Context:
        """The context this model holds.

        It does not affect how a group is read. `replace` and `canonicalize` keep it.
        """
        return self._context

    @property
    def unclaimed_declarations(self) -> dict[Loc, UnclaimedDeclaration]:
        """The declarations that no definition in the context claims, by location.

        Always empty, because a v2 group has no declarations. The property exists so
        that a caller can ask any node the same question.
        """
        return {}

    @property
    def attributes(self) -> Mapping[str, JSONValue]:
        """The user attributes that `.zattrs` holds, read-only at every level.

        Empty when there is no `.zattrs`.
        """
        return self._shown

    def to_json(self) -> ZarrV2GroupMetadataJSON:
        """Return the merged document as written.

        `attributes` is included when set, even if empty. This is not the stored
        `.zgroup`, which excludes the attributes. `to_key_value` splits the document as
        a store holds it
        (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L313
        and
        https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L323-L330).

        Returns
        -------
        ZarrV2GroupMetadataJSON
            A copy that shares no objects with the model. Each JSON array is a tuple and
            each object a new `dict`. `json.dumps` writes the copy, but it does not
            equal what `json.loads` returns. To compare a model with a document, compare
            models: `from_json(document) == model`.
        """
        return cast("ZarrV2GroupMetadataJSON", copied(self._document))

    def to_key_value(
        self, writer: JSONWriterLike = DEFAULT_JSON_WRITER
    ) -> Mapping[ZarrV2GroupMetadataStoreKey | ZarrV2AttributesStoreKey, bytes]:
        """Return the document as a store holds it, encoded by `writer`.

        Parameters
        ----------
        writer : JSONWriter or mapping of its settings, optional
            How the JSON is encoded. Defaults to `DEFAULT_JSON_WRITER`.

        Returns
        -------
        Mapping of str to bytes
            `.zgroup` without the attributes. Also `.zattrs` with the attributes when
            they are set, even if empty.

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
        zgroup = {key: value for key, value in self._document.items() if key != "attributes"}
        out: dict[ZarrV2GroupMetadataStoreKey | ZarrV2AttributesStoreKey, bytes] = {
            ZARR_V2_GROUP_METADATA_STORE_KEY: writes.encode(zgroup)
        }
        if "attributes" in self._document:
            out[ZARR_V2_ATTRIBUTES_STORE_KEY] = writes.encode(self._document["attributes"])
        return out

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._document!r}, context={self._context!r})"

    def _canonical_document(self) -> Mapping[str, JSONValue]:
        """Return the document in its simplest equivalent spelling.

        `attributes` is left out when empty. No `.zattrs` and an empty one both mean
        that the group has no attributes.
        """
        return canonical_members(self._document, {}, empty=("attributes",))

    def _claims(self) -> Claims:
        """Return the claims the context made for the names the document uses.

        Always empty, because a group document has no declarations.
        """
        return {}

    def __reduce__(self) -> tuple[type[ZarrV2GroupMetadata], tuple[object, ZarrV2Context]]:
        return type(self), (self._document, self._context)

    def replace(self, **members: Unpack[ZarrV2GroupMetadataUpdate]) -> ZarrV2GroupMetadata:
        """Return this model with the given members replaced.

        Parameters
        ----------
        **members : ZarrV2GroupMetadataUpdate
            The members to replace. `attributes` replaces the attributes of the
            document. `UNSET` removes them.

        Returns
        -------
        ZarrV2GroupMetadata
            The new model, which holds this model's context.

        Raises
        ------
        MetadataValidationError
            If the resulting document has a problem.
        TypeError
            If a member is not one that `ZarrV2GroupMetadataUpdate` declares, or its
            value is a declaration instead of JSON.
        """
        changes = member_changes(members, ZarrV2GroupMetadataUpdate, frozenset())
        document: dict[str, object] = {**self._document, **changes}
        for key, value in changes.items():
            if value is UNSET:
                del document[key]
        return type(self)(document, context=self._context)

    def __replace__(self, /, **members: Unpack[ZarrV2GroupMetadataUpdate]) -> ZarrV2GroupMetadata:
        """Return `self.replace(**members)`, for `copy.replace` (Python 3.13).

        `copy.replace(model, **members)` calls this method. It calls `replace`. A
        subclass that overrides `replace` therefore changes what `copy.replace` does
        too.
        """
        return self.replace(**members)

    def canonicalize(self) -> ZarrV2GroupMetadata:
        """Return this model with its document in its simplest equivalent spelling.

        For a group this drops `attributes` when they are empty, because a group with no
        `.zattrs` means the same. Every model equal to this one gives the same document,
        apart from the order of the members of an object. Pass
        `JSONWriter(sort_keys=True)` to `to_key_value` to fix that order too.

        Returns
        -------
        ZarrV2GroupMetadata
            A model equal to this one, which holds this model's context.
        """
        return type(self)(self._normal_form, context=self._context)

    def with_context(self, context: ZarrV2Context = CORE_V2_CONTEXT) -> ZarrV2GroupMetadata:
        """Return this group holding `context`.

        The document is not read again, because a group has no declarations.

        Parameters
        ----------
        context : ZarrV2Context, optional
            The context the returned model holds. Defaults to `CORE_V2_CONTEXT`.

        Returns
        -------
        ZarrV2GroupMetadata
            A model equal to this one.

        Raises
        ------
        TypeError
            If `context` is not a `ZarrV2Context`.
        """
        require_context(context, ZarrV2Context)
        return self._carried_to(self._of(self._members, context))

    def refined_in(self, context: ZarrV2Context = CORE_V2_CONTEXT) -> ZarrV2GroupMetadata:
        """Return this group holding `context`, refusing a context that conflicts.

        On the other models, `refined_in` raises `ContextConflictError` when `context`
        contradicts a claim the model holds. A group has no declarations, so no context
        conflicts with it. For a group this is the same as `with_context`.

        Parameters
        ----------
        context : ZarrV2Context, optional
            The context the returned model holds. Defaults to `CORE_V2_CONTEXT`.

        Returns
        -------
        ZarrV2GroupMetadata
            A model equal to this one.

        Raises
        ------
        TypeError
            If `context` is not a `ZarrV2Context`.
        """
        return self.with_context(context)

    def refines(self, other: ZarrV2GroupMetadata) -> bool:
        """Return whether this model holds everything `other` holds.

        For a group this is the same as `==`. In general, a model refines another when
        two things hold. Its context claims every name the other's context claimed, with
        the same definition. The other's document, read in this model's context, equals
        this model. A group has no declarations, so only the attributes are compared,
        and no `.zattrs` counts as empty attributes.

        Parameters
        ----------
        other : ZarrV2GroupMetadata
            The model to compare with.

        Returns
        -------
        bool
            True when this model equals `other`. False, without raising, when `other`
            is not of this model's exact class.
        """
        return self._refines(other, lambda: other.with_context(self._context))

    @classmethod
    def create_default(
        cls,
        *,
        context: ZarrV2Context = CORE_V2_CONTEXT,
        **overrides: Unpack[ZarrV2GroupMetadataUpdate],
    ) -> ZarrV2GroupMetadata:
        """Return a group with no `.zattrs`, with `overrides` applied.

        Parameters
        ----------
        context : ZarrV2Context, optional
            The context the model holds. Defaults to `CORE_V2_CONTEXT`.
        **overrides : ZarrV2GroupMetadataUpdate
            The members to set. `attributes` gives the group a `.zattrs` with those
            attributes. `UNSET` leaves the group without one.

        Returns
        -------
        ZarrV2GroupMetadata
            The new model.

        Raises
        ------
        MetadataValidationError
            If the resulting document has a problem.
        TypeError
            If an override is not a member that `ZarrV2GroupMetadataUpdate` declares,
            its value is a declaration instead of JSON, or `context` is not a
            `ZarrV2Context`.
        """
        require_context(context, ZarrV2Context)
        return cls(_default_document(context, overrides), context=context)

    @classmethod
    def from_json(
        cls, data: object, *, context: ZarrV2Context = CORE_V2_CONTEXT
    ) -> ZarrV2GroupMetadata:
        """Return the model of `data`, a decoded v2 group document.

        Equivalent to `ZarrV2GroupMetadata(data, context)`.

        Parameters
        ----------
        data : object
            The decoded JSON of the document, not JSON text. It is in the merged form,
            with the attributes under `attributes`.
        context : ZarrV2Context, optional
            The context the model holds. Defaults to `CORE_V2_CONTEXT`.

        Returns
        -------
        ZarrV2GroupMetadata
            The model.

        Raises
        ------
        MetadataValidationError
            If `data` is not valid. The error holds every problem.
        TypeError
            If `context` is not a `ZarrV2Context`.
        """
        return cls(data, context=context)

    @classmethod
    def from_key_value(
        cls, mapping: Mapping[StoreKey, bytes], *, context: ZarrV2Context = CORE_V2_CONTEXT
    ) -> ZarrV2GroupMetadata:
        """Return the model of the group at `.zgroup` in `mapping`.

        The attributes come from `.zattrs` when that key exists. Every other key is
        ignored, including a `.zarray`. `node_metadata_from_key_value_v2` reports a
        `.zarray` beside the `.zgroup` as a problem.

        Parameters
        ----------
        mapping : Mapping of str to bytes
            The keys and bytes of a store.
        context : ZarrV2Context, optional
            The context the model holds. Defaults to `CORE_V2_CONTEXT`.

        Returns
        -------
        ZarrV2GroupMetadata
            The model.

        Raises
        ------
        MetadataValidationError
            If `.zgroup` is missing, a file is not bytes of JSON, `.zgroup` holds
            `attributes`, or the document is not valid. The error holds every problem
            the read finds.
        TypeError
            If `context` is not a `ZarrV2Context`. This is checked before any bytes are
            decoded.
        """
        require_context(context, ZarrV2Context)
        files, problems = decoded_node_files_v2(
            mapping, (ZARR_V2_GROUP_METADATA_STORE_KEY, ZARR_V2_ATTRIBUTES_STORE_KEY)
        )
        if len(problems) != 0:
            raise MetadataValidationError(problems)
        if ZARR_V2_GROUP_METADATA_STORE_KEY not in files:
            raise missing_store_key(ZARR_V2_GROUP_METADATA_STORE_KEY)
        reading = _read_group_node_v2(files, context)
        if reading.metadata is None:
            raise MetadataValidationError(reading.problems)
        return reading.metadata


def _default_document(
    context: ZarrV2Context, members: ZarrV2GroupMetadataUpdate
) -> dict[str, object]:
    return default_document(
        context,
        fixed={"zarr_format": 2},
        defaults={},
        derived={},
        given=member_changes(members, ZarrV2GroupMetadataUpdate, frozenset()),
    )


def default_group_metadata_v2(
    *, context: ZarrV2Context = CORE_V2_CONTEXT, **members: Unpack[ZarrV2GroupMetadataUpdate]
) -> ZarrV2GroupMetadataJSON:
    """Return the document that `ZarrV2GroupMetadata.create_default` reads.

    The document is not read, so it may have a problem for a reader to report. Each
    object and array in it is a copy, which the caller may change. A value that is not
    JSON is held as given.

    Parameters
    ----------
    context : ZarrV2Context, optional
        Does not change the document. It is taken so that every `default_*` function is
        called the same way. Defaults to `CORE_V2_CONTEXT`.
    **members : ZarrV2GroupMetadataUpdate
        The members to set. `UNSET` leaves the member out.

    Returns
    -------
    ZarrV2GroupMetadataJSON
        The document.

    Raises
    ------
    TypeError
        If `context` is not a `ZarrV2Context`, or `members` holds what `replace`
        refuses with `TypeError`.
    """
    require_context(context, ZarrV2Context)
    document = _default_document(context, members)
    return cast(
        "ZarrV2GroupMetadataJSON",
        whole_document(document, ZarrV2GroupMetadataJSON.__required_keys__),
    )


ZarrV2NodeMetadata = TypeAliasType("ZarrV2NodeMetadata", ZarrV2ArrayMetadata | ZarrV2GroupMetadata)
"""The model of one v2 node: an array or a group.

`node_metadata_from_key_value_v2` returns one, and a `ZarrV2ConsolidatedMetadata` holds
one for each node.
"""


@dataclass(frozen=True, slots=True)
class ZarrV2ConsolidatedMetadataReading:
    """The reading of a Zarr v2 `.zmetadata` document: its problems, or its model.

    A reader fills exactly one of `problems` and `metadata`.
    """

    problems: tuple[ValidationProblem, ...] = ()
    """Every problem found in the document. Empty when the document is valid."""
    metadata: ZarrV2ConsolidatedMetadata | None = None
    """The model of the document when there is no problem, otherwise None."""

    def declarations(self) -> Iterator[tuple[Loc, ResolvedDeclaration[Any]]]:
        """Yield each declaration of each array node, located in the `.zmetadata`.

        Nothing is yielded when there is no model, and nothing for a group, which has no
        declarations.

        Yields
        ------
        tuple of (Loc, ResolvedDeclaration)
            The location and the declaration as read. The location is under the node's
            `.zarray` entry, at the key the document writes for it.
        """
        if self.metadata is None:
            return
        yield from self.metadata._located_declarations()  # pyright: ignore[reportPrivateUsage]

    def __reduce__(self) -> str | tuple[object, ...]:
        # Same as the other readings: pickle through the model, when there is one.
        if self.metadata is not None:
            return (reading_of, (self.metadata,))
        return object.__reduce__(self)


def read_consolidated_metadata_v2(
    value: object, *, context: ZarrV2Context = CORE_V2_CONTEXT
) -> ZarrV2ConsolidatedMetadataReading:
    """Read a Zarr v2 `.zmetadata` document, returning its problems instead of raising.

    `ZarrV2ConsolidatedMetadata(value, context)` reads the same way and raises the
    problems. Problems in the document's own members and in entries that are not JSON
    are reported first. When there are none, every misnamed entry key, every invalid
    node and every break in the hierarchy is reported together.

    Parameters
    ----------
    value : object
        The document to read.
    context : ZarrV2Context, optional
        The context the nodes are read in. Defaults to `CORE_V2_CONTEXT`.

    Returns
    -------
    ZarrV2ConsolidatedMetadataReading
        Every problem the read finds, or the model when there is none.

    Raises
    ------
    TypeError
        If `context` is not a `ZarrV2Context`.
    """
    require_context(context, ZarrV2Context)
    document, nodes, files, problems = _read_consolidated_v2(value, context)
    if len(problems) != 0:
        return ZarrV2ConsolidatedMetadataReading(problems=problems)
    model = ZarrV2ConsolidatedMetadata._of(document, context, nodes, files)  # pyright: ignore[reportPrivateUsage]
    return model.reading


class ZarrV2ConsolidatedMetadata(Keyed):
    """The model of a Zarr v2 `.zmetadata` document and the context of its nodes.

    `metadata` maps the path of each node to its model in this context. A path is
    written without the leading `/`, and the root's path is `""`: the node at `/a/b` is
    at `a/b`. Each node is a `.zarray` or `.zgroup` entry, merged with its sibling
    `.zattrs`. A `.zattrs` with no sibling is kept but does not form a node. Any other
    entry must be JSON, and is kept.

    `to_json` returns the entries keyed by file (`"a/.zarray"`, `"a/.zattrs"`, ...) as
    written. The document therefore still tells which nodes have a `.zattrs`.

    Two documents are equal when they hold the same paths, the nodes at each path are
    equal, and the other entries are the same JSON. The model has no `replace` and no
    `create_default`.

    Parameters
    ----------
    document : object
        The `.zmetadata` document.
    context : ZarrV2Context, optional
        The context the nodes are read in. Defaults to `CORE_V2_CONTEXT`.

    Raises
    ------
    MetadataValidationError
        If `document` is not valid. The error holds every problem, each located under
        its entry.
    TypeError
        If `context` is not a `ZarrV2Context`.
    """

    __slots__ = ("_context", "_document", "_files", "_metadata")

    _context: ZarrV2Context
    _document: dict[str, JSONValue]
    _files: dict[str, dict[str, str]]
    _metadata: dict[str, ZarrV2NodeMetadata]

    zarr_consolidated_format: Final = 1
    """The version of the consolidated metadata format, `1`."""

    def __init__(self, document: object, context: ZarrV2Context = CORE_V2_CONTEXT) -> None:
        require_context(context, ZarrV2Context)
        read, nodes, files, problems = _read_consolidated_v2(document, context)
        if len(problems) != 0:
            raise MetadataValidationError(problems)
        self._adopt(read, context, nodes, files)

    @classmethod
    def _of(
        cls,
        document: dict[str, JSONValue],
        context: ZarrV2Context,
        metadata: dict[str, ZarrV2NodeMetadata],
        files: dict[str, dict[str, str]],
    ) -> ZarrV2ConsolidatedMetadata:
        """Build a model of a document that a read found no problems with.

        The model holds the nodes that read built, and the entry key of each node's
        files. The readers in this package build models through this method. Pyright
        reports these calls as private use.
        """
        model = object.__new__(cls)
        model._adopt(document, context, metadata, files)
        return model

    def _adopt(
        self,
        document: dict[str, JSONValue],
        context: ZarrV2Context,
        metadata: dict[str, ZarrV2NodeMetadata],
        files: dict[str, dict[str, str]],
    ) -> None:
        self._document = document
        self._context = context
        self._metadata = metadata
        # The entry key of each file of each node, by node path and then by
        # file name, as the document writes it.
        self._files = files

    @property
    def reading(self) -> ZarrV2ConsolidatedMetadataReading:
        """The reading that holds this model and no problems."""
        return ZarrV2ConsolidatedMetadataReading(metadata=self)

    @property
    def context(self) -> ZarrV2Context:
        """The context the nodes were read in."""
        return self._context

    @property
    def metadata(self) -> Mapping[str, ZarrV2NodeMetadata]:
        """A read-only view of the model of each node, keyed by the node's path.

        A path has no leading `/`. The root's path is `""`.
        """
        return MappingProxyType(self._metadata)

    def to_json(self) -> dict[str, JSONValue]:
        """Return the `.zmetadata` document as written.

        Returns
        -------
        dict of str to JSONValue
            A copy that shares no objects with the model. Each JSON array is a tuple and
            each object a new `dict`. `json.dumps` writes the copy, but it does not
            equal what `json.loads` returns. To compare a model with a document, compare
            models: `from_json(document) == model`.
        """
        return cast("dict[str, JSONValue]", copied(self._document))

    def to_key_value(
        self, writer: JSONWriterLike = DEFAULT_JSON_WRITER
    ) -> Mapping[ZarrV2ConsolidatedMetadataStoreKey, bytes]:
        """Return the document as a store holds it, encoded by `writer`.

        Parameters
        ----------
        writer : JSONWriter or mapping of its settings, optional
            How the JSON is encoded. Defaults to `DEFAULT_JSON_WRITER`.

        Returns
        -------
        Mapping of str to bytes
            The JSON bytes of the document, at the key `.zmetadata`.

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
        return {ZARR_V2_CONSOLIDATED_METADATA_STORE_KEY: writes.encode(self._document)}

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._document!r}, context={self._context!r})"

    def _canonical_document(self) -> Mapping[str, JSONValue]:
        """Return the document with each node in its simplest equivalent spelling.

        Each node is written as its normal form writes it. Its `.zarray` or `.zgroup`
        entry is written without the attributes. Its `.zattrs` entry holds them, or is
        left out when they are empty.
        """
        entries = dict(object_at(self._document, "metadata"))
        for path, node in self._metadata.items():
            names = self._files[path]
            written = dict(node._normal_form)
            attributes = written.pop("attributes", None)
            for name, key in names.items():
                if name != ZARR_V2_ATTRIBUTES_STORE_KEY:
                    entries[key] = written
                elif attributes is None:
                    del entries[key]
                else:
                    entries[key] = attributes
        return {**self._document, "metadata": entries}

    def _claims(self) -> Claims:
        """Return the claims the context made for each name the document uses."""
        return claims_of(self._located_declarations())

    def _located_declarations(self) -> Iterator[tuple[Loc, ResolvedDeclaration[Any]]]:
        """Yield each declaration of each array node, as read, located in the document.

        The location is under the node's `.zarray` entry, at the key the document writes
        for it.
        """
        for path, node in self._metadata.items():
            if isinstance(node, ZarrV2ArrayMetadata):
                key = self._files[path][ZARR_V2_ARRAY_METADATA_STORE_KEY]
                for loc, declaration in node.reading.declarations():
                    yield ("metadata", key, *loc), declaration

    def __reduce__(self) -> tuple[type[ZarrV2ConsolidatedMetadata], tuple[object, ZarrV2Context]]:
        return type(self), (self._document, self._context)

    def canonicalize(self) -> ZarrV2ConsolidatedMetadata:
        """Return this document with each node in its simplest equivalent spelling.

        Each node is written as its own `canonicalize` writes it. Its `.zarray` or
        `.zgroup` entry is written without the attributes. Its `.zattrs` entry holds
        them, or is left out when they are empty. Every other entry is kept as written.

        Every model equal to this one, in this context, gives the same document, apart
        from the order of the members of an object. A `JSONWriter(sort_keys=True)` sorts
        those.

        Returns
        -------
        ZarrV2ConsolidatedMetadata
            A model equal to this one, read in this model's context.
        """
        return type(self)(self._normal_form, context=self._context)

    def with_context(self, context: ZarrV2Context = CORE_V2_CONTEXT) -> ZarrV2ConsolidatedMetadata:
        """Return this document with every node read in `context`.

        The move is made even when `context` gives a name another definition. Use
        `refined_in` to refuse that. The existing readings are reused when `context`
        reads every claim of every node identically.

        Parameters
        ----------
        context : ZarrV2Context, optional
            The context to read the nodes in. Defaults to `CORE_V2_CONTEXT`.

        Returns
        -------
        ZarrV2ConsolidatedMetadata
            The model of this document in `context`.

        Raises
        ------
        MetadataValidationError
            If a node has a problem in `context`.
        TypeError
            If `context` is not a `ZarrV2Context`.
        """
        require_context(context, ZarrV2Context)
        if disagreements(context, self._model_claims).agrees:
            moved = {path: node.with_context(context) for path, node in self._metadata.items()}
            return self._carried_to(self._of(self._document, context, moved, self._files))
        return type(self)(self._document, context=context)

    def refined_in(self, context: ZarrV2Context = CORE_V2_CONTEXT) -> ZarrV2ConsolidatedMetadata:
        """Return this document read in `context`, refusing a context that conflicts.

        `context` may claim names that this model's context left unclaimed. It must not
        give a claimed name a different definition, or none.

        Parameters
        ----------
        context : ZarrV2Context, optional
            The context to read the nodes in. Defaults to `CORE_V2_CONTEXT`.

        Returns
        -------
        ZarrV2ConsolidatedMetadata
            The model of this document in `context`.

        Raises
        ------
        ContextConflictError
            If `context` contradicts a claim. The error names each conflict, located
            under the node's `.zarray` entry.
        MetadataValidationError
            If a declaration that `context` newly claims is not valid.
        TypeError
            If `context` is not a `ZarrV2Context`.
        """
        require_context(context, ZarrV2Context)
        conflicts: list[Conflict] = []
        for path, node in self._metadata.items():
            if not isinstance(node, ZarrV2ArrayMetadata):
                continue
            found = disagreements(context, claims_of(node.reading.declarations()))
            key = self._files[path][ZARR_V2_ARRAY_METADATA_STORE_KEY]
            conflicts.extend(
                dataclasses.replace(
                    conflict,
                    loc=("metadata", key, *(() if conflict.loc is None else conflict.loc)),
                )
                for conflict in located_conflicts(node.reading.declarations(), found.conflicts)
            )
        if len(conflicts) != 0:
            raise ContextConflictError(conflicts)
        return self.with_context(context)

    def refines(self, other: ZarrV2ConsolidatedMetadata) -> bool:
        """Return whether this model holds everything `other` holds.

        This model refines `other` when two things hold. Its context claims every name
        that `other`'s context claimed, with the same definition. The document of
        `other`, read in this model's context, equals this model. Both then hold the
        same paths, each node of this model refines the node of `other` at the same
        path, and the other entries are the same JSON.

        Parameters
        ----------
        other : ZarrV2ConsolidatedMetadata
            The model to compare with.

        Returns
        -------
        bool
            Whether this model refines `other`. False, without raising, when `other`
            is not of this model's exact class, or when its document has a problem in
            this model's context.
        """
        return self._refines(other, lambda: other.with_context(self._context))

    @classmethod
    def from_json(
        cls, data: object, *, context: ZarrV2Context = CORE_V2_CONTEXT
    ) -> ZarrV2ConsolidatedMetadata:
        """Return the model of `data`, a decoded `.zmetadata` document.

        Equivalent to `ZarrV2ConsolidatedMetadata(data, context)`.

        Parameters
        ----------
        data : object
            The decoded JSON of the document, not JSON text.
        context : ZarrV2Context, optional
            The context the nodes are read in. Defaults to `CORE_V2_CONTEXT`.

        Returns
        -------
        ZarrV2ConsolidatedMetadata
            The model.

        Raises
        ------
        MetadataValidationError
            If `data` is not valid. The error holds every problem.
        TypeError
            If `context` is not a `ZarrV2Context`.
        """
        return cls(data, context=context)

    @classmethod
    def from_key_value(
        cls, mapping: Mapping[StoreKey, bytes], *, context: ZarrV2Context = CORE_V2_CONTEXT
    ) -> ZarrV2ConsolidatedMetadata:
        """Return the model of the document at `.zmetadata` in `mapping`.

        Parameters
        ----------
        mapping : Mapping of str to bytes
            The keys and bytes of a store. Only `.zmetadata` is read.
        context : ZarrV2Context, optional
            The context the nodes are read in. Defaults to `CORE_V2_CONTEXT`.

        Returns
        -------
        ZarrV2ConsolidatedMetadata
            The model.

        Raises
        ------
        MetadataValidationError
            If `.zmetadata` is missing, its value is not bytes of JSON, or the document
            is not valid.
        TypeError
            If `context` is not a `ZarrV2Context`. This is checked before the bytes are
            decoded.
        """
        require_context(context, ZarrV2Context)
        return cls(
            load_store_json(mapping, ZARR_V2_CONSOLIDATED_METADATA_STORE_KEY), context=context
        )


_NODE_FILES: Final = (
    ZARR_V2_ARRAY_METADATA_STORE_KEY,
    ZARR_V2_GROUP_METADATA_STORE_KEY,
    ZARR_V2_ATTRIBUTES_STORE_KEY,
)


def _entries_by_path(
    entries: Mapping[str, JSONValue],
) -> tuple[dict[str, dict[str, str]], list[ValidationProblem]]:
    """Return the entry key of each node file, by node path and then by file name.

    Only `.zarray`, `.zgroup` and `.zattrs` entries are listed. A key that does not name
    its file by the node's path is left out and reported, because a reader would not
    find that entry.

    Parameters
    ----------
    entries : Mapping of str to JSONValue
        The entries of a `.zmetadata`, by key.

    Returns
    -------
    by_path : dict of str to dict of str to str
        The entry keys, by node path and then by file name.
    problems : list of ValidationProblem
        One problem for each misnamed key.
    """
    by_path: dict[str, dict[str, str]] = {}
    problems: list[ValidationProblem] = []
    for key in entries:
        path, _, name = key.rpartition("/")
        if name not in _NODE_FILES:
            continue
        faults = _key_faults(key)
        if len(faults) != 0:
            problems.append(
                ValidationProblem(
                    ("metadata", key),
                    f"expected the path of a node, got {key!r}, which {said(faults)}",
                    "invalid_value",
                )
            )
            continue
        by_path.setdefault(path, {})[name] = key
    return by_path, problems


def _key_faults(key: str) -> list[str]:
    """Return each reason `key` does not name a node's file by the node's path.

    `key` is the key of a node's file in a `.zmetadata`. A store names a node's file by
    the node's path: names joined by a single `/`, with no leading `/`. zarr-python 2.x
    looks an entry up by that key and never finds an entry written otherwise. Such a key
    is refused.
    """
    names = key.split("/")[:-1]
    faults: list[str] = []
    if key.startswith("/"):
        faults.append('starts with "/"')
        names = names[1:]
    if "" in names:
        faults.append('holds an empty name between two "/"')
    if any(name in (".", "..") for name in names):
        faults.append("has a '.' or '..' segment")
    return faults


def _read_consolidated_v2(
    data: object, context: ZarrV2Context
) -> tuple[
    dict[str, JSONValue],
    dict[str, ZarrV2NodeMetadata],
    dict[str, dict[str, str]],
    tuple[ValidationProblem, ...],
]:
    """Read `data`, a `.zmetadata` document, with its nodes read in `context`.

    Each entry is read as the kind of document its key names, and must be JSON. A
    `.zarray` or `.zgroup` entry is read as that document, merged with its sibling
    `.zattrs`. Its problems are located under its own entry, and problems with the
    attributes under the `.zattrs` entry.

    Returns
    -------
    document : dict of str to JSONValue
        The document as read, with its members in the order it writes them and each
        entry as read.
    nodes : dict of str to ZarrV2NodeMetadata
        The model of each node, by path. Empty when there is any problem.
    files : dict of str to dict of str to str
        The entry key of each node's files, by path and then by file name. Empty when
        there is any problem.
    problems : tuple of ValidationProblem
        Every problem, located in the document.
    """
    if not is_object(data):
        return {}, {}, {}, not_an_object(data)
    doc = data
    problems: list[ValidationProblem] = [
        missing_key((), key) for key in ("zarr_consolidated_format", "metadata") if key not in doc
    ]
    problems.extend(unexpected_keys(frozenset({"zarr_consolidated_format", "metadata"}), doc))
    problems.extend(check_literal(doc, "zarr_consolidated_format", 1))
    refined: dict[str, JSONValue] = {}
    if "metadata" in doc:
        entries = doc["metadata"]
        if not is_object(entries) or not all(isinstance(k, str) for k in entries):
            problems.append(
                ValidationProblem(
                    ("metadata",), "expected an object with string keys", "invalid_type"
                )
            )
        else:
            for key, value in entries.items():
                if not isinstance(key, str):
                    continue
                entry, found = refine_json(value, ("metadata", key))
                problems.extend(found)
                refined[key] = entry
    nodes: dict[str, ZarrV2NodeMetadata] = {}
    by_path: dict[str, dict[str, str]] = {}
    if len(problems) == 0:
        # A key that does not name its node's path is reported along with
        # the node problems. Every other node is still read, so a user sees
        # all problems at once.
        by_path, misnamed = _entries_by_path(refined)
        problems.extend(misnamed)
        for path, names in by_path.items():
            node, found = _read_node_v2(path, names, refined, context)
            problems.extend(found)
            if node is not None:
                nodes[path] = node
        problems.extend(_hierarchy_problems_v2(by_path))
    if len(problems) != 0:
        nodes = {}
    files = {path: by_path[path] for path in nodes}
    members: dict[str, JSONValue] = {"zarr_consolidated_format": 1, "metadata": refined}
    # The keys in the order the document writes them, as the v3 models keep them.
    document = {key: members[key] for key in doc if isinstance(key, str) and key in members}
    return document, nodes, files, with_input(problems, doc)


def _hierarchy_problems_v2(by_path: Mapping[str, Mapping[str, str]]) -> list[ValidationProblem]:
    """Return the reasons the nodes in a `.zmetadata` do not form a valid hierarchy.

    `tree_problems` checks the hierarchy. The paths are already checked against the v2
    rules. A node below an array is reported at its own entry. A missing group above a
    node is reported at the entry that group would have. A `.zattrs` with no sibling is
    not a node.
    """
    # The root is a group unless an entry says otherwise: a `.zmetadata`
    # does not have to list its own `.zgroup`.
    nodes: dict[str, NodeType] = {"/": "group"}
    for path, names in by_path.items():
        has_array = ZARR_V2_ARRAY_METADATA_STORE_KEY in names
        has_group = ZARR_V2_GROUP_METADATA_STORE_KEY in names
        if has_array and has_group:
            # Dual .zarray + .zgroup is reported by `_read_node_v2`; do not
            # classify as an array, which would trigger spurious "below an
            # array" errors on children.
            nodes[f"/{path}"] = "group"
        elif has_array:
            nodes[f"/{path}"] = "array"
        elif has_group:
            nodes[f"/{path}"] = "group"
    problems: list[ValidationProblem] = []
    for found in tree_problems(nodes):
        at = found.loc[0]
        path = at[1:] if isinstance(at, str) else ""
        names = by_path.get(path, {})
        key = names.get(
            ZARR_V2_ARRAY_METADATA_STORE_KEY,
            names.get(
                ZARR_V2_GROUP_METADATA_STORE_KEY,
                f"{path}/{ZARR_V2_GROUP_METADATA_STORE_KEY}"
                if path != ""
                else ZARR_V2_GROUP_METADATA_STORE_KEY,
            ),
        )
        problems.append(ValidationProblem(("metadata", key), found.message, found.kind))
    return problems


def _read_node_v2(
    path: str, names: Mapping[str, str], entries: Mapping[str, JSONValue], context: ZarrV2Context
) -> tuple[ZarrV2NodeMetadata | None, list[ValidationProblem]]:
    """Read the node at `path` from its `.zarray` or `.zgroup` entry and its `.zattrs`.

    Returns
    -------
    node : ZarrV2NodeMetadata or None
        The model. None when there is a problem, or when there is only a `.zattrs`.
    problems : list of ValidationProblem
        Every problem, located under the entries. Empty when there is only a `.zattrs`.
    """
    zarray = names.get(ZARR_V2_ARRAY_METADATA_STORE_KEY)
    zgroup = names.get(ZARR_V2_GROUP_METADATA_STORE_KEY)
    zattrs = names.get(ZARR_V2_ATTRIBUTES_STORE_KEY)
    if zarray is not None and zgroup is not None:
        return None, [
            ValidationProblem(
                ("metadata", zgroup),
                f"a node is an array or a group, not both: a {ZARR_V2_ARRAY_METADATA_STORE_KEY} is at "
                f"{path!r} too",
                "invalid_value",
            )
        ]
    key = zarray if zarray is not None else zgroup
    if key is None:
        if zattrs is not None and not is_json_object(entries[zattrs]):
            return None, [
                ValidationProblem(
                    ("metadata", zattrs),
                    f"expected an object, got {shown(entries[zattrs])}",
                    "invalid_type",
                )
            ]
        return None, []
    document = entries[key]
    if not is_json_object(document):
        return None, [
            ValidationProblem(
                ("metadata", key), f"expected an object, got {shown(document)}", "invalid_type"
            )
        ]
    merged = dict(document)
    beside: list[ValidationProblem] = []
    if "attributes" in merged:
        # The same problem the node reader reports for the file, at the
        # entry. The rest of the entry is still read, for its own problems.
        found = ARRAY_FILE_ATTRIBUTES if zarray is not None else _GROUP_FILE_ATTRIBUTES
        beside.append(dataclasses.replace(found, loc=("metadata", key, *found.loc)))
        del merged["attributes"]
    if zattrs is not None:
        merged["attributes"] = entries[zattrs]

    if zarray is not None:
        reading, members = read_array_v2(merged, context)
        if members is None or len(beside) != 0:
            return None, [*beside, *prefixed("metadata", in_files(reading.problems, key, entries))]
        return ZarrV2ArrayMetadata._of(members.document, context, reading, members), []  # pyright: ignore[reportPrivateUsage]
    found, members = read_group_v2(merged)
    if members is None or len(beside) != 0:
        return None, [*beside, *prefixed("metadata", in_files(found, key, entries))]
    return ZarrV2GroupMetadata._of(members, context), []  # pyright: ignore[reportPrivateUsage]
