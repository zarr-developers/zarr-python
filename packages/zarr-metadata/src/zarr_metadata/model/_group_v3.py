"""Zarr v3 group models, consolidated metadata models, and readers of any `zarr.json`.

These share a module because they depend on each other:

- Consolidated metadata lists the documents of arrays and groups.
- Each listed document is read as a node of either type.
- A group's `replace` takes a consolidated metadata model.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Literal, cast

from typing_extensions import TypeAliasType, TypedDict, Unpack

from zarr_metadata._common import JSONValue
from zarr_metadata._json import (
    MetadataValidationError,
    ValidationProblem,
    copied,
    frozen,
    is_object,
    json_text,
    missing_key,
    nested_past_the_levels,
    non_string_key,
    not_an_object,
    outside_of,
    prefixed,
    refine_json,
    said,
    shown,
    with_input,
    within,
)
from zarr_metadata._json import prefixed as _prefix
from zarr_metadata._sentinel import UNSET
from zarr_metadata._typed_json import check
from zarr_metadata.definition._claims import (
    Conflict,
    ContextConflictError,
    claims_of,
    definition_said,
    kind_name,
)
from zarr_metadata.definition._context import disagreements, require_context
from zarr_metadata.definition._definition import (
    UnclaimedDeclaration,
    declarations_of,
    held,
    typed_document,
)
from zarr_metadata.model._array_v3 import (
    ArrayMembersV3,
    ZarrV3ArrayMetadata,
    ZarrV3ArrayMetadataReading,
    array_key_of,
    must_understand_subset,
    no_extra_fields,
    read_array_metadata_v3,
    read_array_v3,
    read_extra_fields_v3,
)
from zarr_metadata.model._json_writer import DEFAULT_JSON_WRITER, JSONWriter, JSONWriterLike
from zarr_metadata.model._keyed import Keyed
from zarr_metadata.model._shared import (
    StoreKey,
    assess_metadata,
    canonical_members,
    check_literal,
    default_document,
    load_store_json,
    located_conflicts,
    member_changes,
    missing_keys,
    reading_of,
    refined_document,
    simplest_members,
    unclaimed_declarations_of,
    whole_document,
)
from zarr_metadata.v3._common import (
    ZARR_V3_NODE_TYPE,
    ZarrV3ExtensionField,
    ZarrV3NodeType,
    is_zarr_v3_node_type,
)
from zarr_metadata.v3._context import ZarrV3Context
from zarr_metadata.v3._core import CORE_AND_EXTENSIONS_CONTEXT
from zarr_metadata.v3._definition import GroupExtraFieldDefinition
from zarr_metadata.v3._hierarchy import hierarchy_problems, path_faults
from zarr_metadata.v3.consolidated import (
    ZARR_V3_CONSOLIDATED_METADATA_KEY,
    ZarrV3ConsolidatedMetadataEnvelopeJSON,
    ZarrV3ConsolidatedMetadataJSON,
)
from zarr_metadata.v3.group import ZARR_V3_GROUP_METADATA_STORE_KEY, ZarrV3GroupMetadataJSON

if TYPE_CHECKING:
    from collections.abc import Iterator

    from zarr_metadata._hierarchy import NodeType
    from zarr_metadata._typed_json import Loc
    from zarr_metadata.definition._claims import Claims
    from zarr_metadata.definition._definition import AcceptedDeclaration, ResolvedDeclaration
    from zarr_metadata.v3.array import ZarrV3ArrayMetadataJSON
    from zarr_metadata.v3.group import ZarrV3GroupMetadataStoreKey


# Unlike the node aliases below, this one holds its union as a string: the
# JSON TypedDicts are imported only for type checking, and the models are
# defined later in this module.
ZarrV3NodeMetadataInput = TypeAliasType(
    "ZarrV3NodeMetadataInput",
    "ZarrV3ArrayMetadataJSON | ZarrV3GroupMetadataJSON | ZarrV3ArrayMetadata | ZarrV3GroupMetadata",
)
"""An entry of consolidated metadata as `ZarrV3ConsolidatedMetadata` accepts it.

The entry is a node's document, or a model of one.

An `Input` type is what a constructor accepts. A `JSON` TypedDict is what a document
writes. An `Update` type is what `replace` and `create_default` take. Only an `Input` may
hold a model.
"""


class ZarrV3ConsolidatedMetadataInput(TypedDict, closed=True):
    """The `consolidated_metadata` member as `ZarrV3ConsolidatedMetadata` accepts it.

    The member has the form a document writes. Each entry of `metadata` is a document
    or a node model.

    A node model is accepted when the context of the consolidated metadata reads each
    name the model's document uses by the same definition. It is also accepted when
    that context claims a name the model's context left unclaimed. The model's
    document is then read again in that context.

    A node model is refused, with a problem at its path, in two cases:

    - The two contexts read a name by different definitions.
    - The context of the consolidated metadata leaves unclaimed a name the model's
      context claimed.
    """

    kind: Literal["inline"]
    """How the entries are carried, always `"inline"`.

    The entries are in the group's own document.
    """
    must_understand: Literal[False]
    """The `must_understand` value, always `False`.

    A reader that does not recognize consolidated metadata may ignore it.
    """
    metadata: Mapping[str, ZarrV3NodeMetadataInput]
    """The document of each node below the group, or a model of one, by path.

    A path is relative to the group and has no leading `/`.
    """


class ZarrV3GroupMetadataUpdate(TypedDict, total=False, closed=True):
    """The members that `replace` and `create_default` of `ZarrV3GroupMetadata` take.

    Each member has the form a document writes it in. `UNSET` removes a member.
    """

    attributes: Mapping[str, JSONValue] | UNSET
    """The user attributes, written as the `attributes` member.

    `UNSET` removes the member. The group then has no attributes.
    """
    consolidated_metadata: (
        ZarrV3ConsolidatedMetadataJSON
        | Mapping[str, JSONValue]
        | ZarrV3ConsolidatedMetadata
        | UNSET
    )
    """The `consolidated_metadata` member, the documents of the nodes below the group.

    The value is one of:

    - The member as the reference implementation writes it.
    - Any JSON object, such as another group's `consolidated_metadata`. A group checks
      only the member's envelope, and only in a context that claims the member.
    - A `ZarrV3ConsolidatedMetadata`. Its models are read in the group's context and
      its document is written. See `ZarrV3ConsolidatedMetadataInput`.
    - `UNSET`, to remove the member.

    A group does not read the documents its consolidated metadata lists. Build a
    `ZarrV3ConsolidatedMetadata` to check them before they are written.
    """
    extra_fields: Mapping[str, ZarrV3ExtensionField | UNSET]
    """The members the spec does not define, by key.

    Each member given is set, or removed when its value is `UNSET`. Every other extra
    field is kept.

    A key raises `TypeError` when the spec defines it or `replace` takes it by name. A
    value that is a declaration also raises `TypeError`. The values of
    `ZarrV3GroupMetadata.extra_fields` are declarations. Give each member's JSON
    instead.
    """


class ZarrV3GroupMetadata(Keyed):
    """A v3 group document and the context it was read in.

    `to_json` returns the validated document. `attributes` and `consolidated_metadata`
    are read-only views of its members. Each member the spec does not define is an
    extra field, in `extra_fields`.

    A model is only built by reading. The constructor reads `document` in `context`.

    Parameters
    ----------
    document : object
        The group document, as decoded JSON.
    context : ZarrV3Context, optional
        The context to read the document in. Defaults to
        `CORE_AND_EXTENSIONS_CONTEXT`.

    Raises
    ------
    MetadataValidationError
        If the document has a problem. The error holds every problem.
    TypeError
        If `context` is not a `ZarrV3Context`.

    Notes
    -----
    A member the spec does not define is not a problem when nothing in the context
    claims it. `unclaimed_declarations` lists each such member a reader must
    understand. `read_openable_node_metadata_v3` reports each one as a problem.

    `CORE_CONTEXT` reads a `consolidated_metadata` member as the envelope the core spec
    fixes. No definition reads the documents the member lists. They follow a
    convention of the reference implementation, not the core spec. To read them, call
    `consolidated()`, or pass the member to `ZarrV3ConsolidatedMetadata` or
    `read_consolidated_metadata_v3`. `read_node_metadata_v3` reads one listed document.

    In a context that claims the member, a `consolidated_metadata` of `null` is a
    problem, because the spec requires an object. zarr-python 3.0 and 3.1 wrote that
    value. Use `read_repaired_node_metadata_v3` to read such a document.
    """

    __slots__ = ("_context", "_document", "_members", "_reading", "_shown")

    zarr_format: Final[Literal[3]] = 3  # noqa: PYI064 - a bare Final does not narrow a union of models
    """The Zarr format version, `3`.

    A class constant. Comparing it narrows a union of models.
    """
    node_type: Final[Literal["group"]] = "group"  # noqa: PYI064 - as above
    """The kind of node, `"group"`.

    A class constant. Comparing it narrows a union of models.
    """

    def __init__(
        self, document: object, context: ZarrV3Context = CORE_AND_EXTENSIONS_CONTEXT
    ) -> None:
        require_context(context, ZarrV3Context)
        reading, members = read_group_v3(document, context)
        if members is None or len(reading.problems) != 0:
            raise MetadataValidationError(reading.problems)
        self._adopt(_document_of(members), context, reading, members)

    @classmethod
    def _of(
        cls,
        document: dict[str, JSONValue],
        context: ZarrV3Context,
        reading: ZarrV3GroupMetadataReading,
        members: GroupMembersV3,
    ) -> ZarrV3GroupMetadata:
        """Build the model of a document that a read found no problems with.

        The model holds `reading`, and the document is not read again. The readers
        in this package build models through this method. Pyright reports these
        calls as private use.
        """
        model = object.__new__(cls)
        model._adopt(document, context, reading, members)
        return model

    def _adopt(
        self,
        document: dict[str, JSONValue],
        context: ZarrV3Context,
        reading: ZarrV3GroupMetadataReading,
        members: GroupMembersV3,
    ) -> None:
        self._document = document
        self._context = context
        self._members = members
        if members.attributes is None:
            msg = "a group model holds members a read found nothing wrong with"
            raise TypeError(msg)
        # The members the model exposes, read-only at every level.
        self._shown = (
            frozen(members.attributes),
            frozen(members.extra_fields),
            UNSET if members.consolidated is UNSET else frozen(members.consolidated),
            MappingProxyType({key: held(extra) for key, extra in reading.extra_fields.items()}),
        )
        # The reading holds this model, no matter how the model was built.
        self._reading = dataclasses.replace(reading, metadata=self)

    # --- the pair ---------------------------------------------------------

    @property
    def context(self) -> ZarrV3Context:
        """The context the document was read in.

        `replace` reads new members in it.
        """
        return self._context

    @property
    def reading(self) -> ZarrV3GroupMetadataReading:
        """The `ZarrV3GroupMetadataReading` of this document in `context`.

        It holds the extra fields, no problems, and this model as `metadata`.
        """
        return self._reading

    def to_json(self) -> ZarrV3GroupMetadataJSON:
        """Return the validated document, with its members in the order written.

        Each JSON array is a tuple, and each JSON object a new `dict`.
        `json.dumps` writes the result, but the result does not equal what
        `json.loads` returns. To compare a model with a document, compare models:
        `from_json(document) == model`.

        Returns
        -------
        ZarrV3GroupMetadataJSON
            The document. It shares no objects with the model.
        """
        return cast("ZarrV3GroupMetadataJSON", copied(self._document))

    def to_key_value(
        self, writer: JSONWriterLike = DEFAULT_JSON_WRITER
    ) -> Mapping[ZarrV3GroupMetadataStoreKey, bytes]:
        """Return the document as a store holds it, as JSON bytes at `zarr.json`.

        Parameters
        ----------
        writer : JSONWriter or mapping of its settings, optional
            How the JSON is spelled. Defaults to `DEFAULT_JSON_WRITER`. Its
            `allow_nan` setting decides whether a float that is NaN or an infinity
            is written as a bare token or refused.

        Returns
        -------
        Mapping of str to bytes
            One entry: the encoded document at the store key `zarr.json`.

        Raises
        ------
        TypeError
            If `writer` is neither, holds an unknown setting, or holds a setting
            of the wrong type.
        ValueError
            If a setting of `writer` has a value it does not allow, or the document
            holds a NaN or infinite float and `allow_nan` is off.
        """
        writes = JSONWriter.from_dict(writer)
        return {ZARR_V3_GROUP_METADATA_STORE_KEY: writes.encode(self._document)}

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._document!r}, context={self._context!r})"

    def _canonical_document(self) -> Mapping[str, JSONValue]:
        """Return the document in its simplest equivalent spelling.

        This is the one place that decides what a v3 group document means. The
        model's key is built from this document as JSON text.
        """
        spelled = simplest_members(self._reading.extra_fields)
        return canonical_members(self._document, spelled, empty=("attributes",))

    def _claims(self) -> Claims:
        """Return the claims the context made for each name the document uses."""
        return claims_of(self._reading.declarations())

    def __reduce__(self) -> tuple[type[ZarrV3GroupMetadata], tuple[object, ZarrV3Context]]:
        # Pickle the pair, and read it again on load.
        return type(self), (self._document, self._context)

    # --- typed views ------------------------------------------------------

    @property
    def attributes(self) -> Mapping[str, JSONValue]:
        """The attributes, read-only at every level.

        Empty when the document writes none.
        """
        return self._shown[0]

    @property
    def extra_fields(
        self,
    ) -> Mapping[str, AcceptedDeclaration[GroupExtraFieldDefinition[Any]] | UnclaimedDeclaration]:
        """The context's reading of each member the spec does not define, by key.

        A value is an `AcceptedDeclaration` when a definition in the context claims
        the key, and an `UnclaimedDeclaration` otherwise. `CORE_CONTEXT` claims
        `consolidated_metadata`, for example. The values are declarations, not the
        JSON that `replace(extra_fields=...)` takes.
        """
        return self._shown[3]

    @property
    def consolidated_metadata(self) -> Mapping[str, JSONValue] | UNSET:
        """The `consolidated_metadata` member, read-only at every level.

        `UNSET` when the document has no such member, or its value is not an
        object. A value that is not an object is possible only in a context that
        leaves the member unclaimed.

        The documents the member lists are not read. `consolidated()` reads them
        all, and `read_node_metadata_v3` reads one.
        """
        return self._shown[2]

    @property
    def must_understand_fields(self) -> dict[str, ZarrV3ExtensionField]:
        """The unclaimed extra fields a reader must understand, by key, as written.

        These are the members of `extra_fields` that no definition in the context
        claims and that do not say `"must_understand": false`. The spec treats such
        a member as `must_understand: true`
        (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1571-L1578).
        The context is what the reader recognizes. A compliant reader MUST fail to
        open the group when this is not empty. The model only reports these fields.
        Refusing to open is up to the reader.

        `unclaimed_declarations` reports the same members as declarations, by
        location, with every other unclaimed declaration a reader must understand.
        """
        return must_understand_subset(self.extra_fields, self._shown[1])

    @property
    def unclaimed_declarations(self) -> dict[Loc, UnclaimedDeclaration]:
        """Each declaration no definition in the context claims, by its location.

        Declarations at any depth are included. An extra field that says
        `"must_understand": false` is left out, with every declaration inside it.
        A reader may ignore such a member whole. A codec or a storage transformer
        that says `"must_understand": false` is left out the same way. An extra field
        can hold one.

        The spec requires a reader to refuse a node with a declaration it does not
        understand, and the context is what the reader understands. The model only
        reports these declarations. Refusing to open is up to the reader. To check a
        document with such a declaration left out, pass the revised document to
        `read_openable_node_metadata_v3`.

        The declarations of the documents that `consolidated_metadata` lists are
        not included, because the group does not read those documents.
        `consolidated()` reads them.
        """
        return unclaimed_declarations_of(self._reading.declarations())

    def consolidated(self) -> ZarrV3ConsolidatedMetadata | None:
        """Return the model of this group's `consolidated_metadata` member.

        A group opens without reading the documents the member lists. A listed
        document with a problem fails only here.

        Returns
        -------
        ZarrV3ConsolidatedMetadata or None
            The member, with every listed document read in this group's context.
            None when the document has no `consolidated_metadata` member.

        Raises
        ------
        MetadataValidationError
            If the member or a listed document has a problem. Each problem is
            located in this group's document, under `consolidated_metadata`. A
            member that is not an object is such a problem. That includes
            `"consolidated_metadata": null`, which zarr-python 3.0 and 3.1 wrote.
            `read_repaired_node_metadata_v3` removes it.
        """
        if ZARR_V3_CONSOLIDATED_METADATA_KEY not in self._document:
            return None
        try:
            return ZarrV3ConsolidatedMetadata(
                self._document[ZARR_V3_CONSOLIDATED_METADATA_KEY], context=self._context
            )
        except MetadataValidationError as error:
            raise MetadataValidationError(
                prefixed(ZARR_V3_CONSOLIDATED_METADATA_KEY, error.problems)
            ) from error

    # --- changing ---------------------------------------------------------

    def replace(self, **members: Unpack[ZarrV3GroupMetadataUpdate]) -> ZarrV3GroupMetadata:
        """Return this model with `members` replacing the document's members.

        The changed document is read in this model's context.

        Parameters
        ----------
        **members : members of ZarrV3GroupMetadataUpdate
            Each member in the form a document writes it. `UNSET` removes a member,
            and does nothing for a member the document lacks. A member the spec
            does not define goes in `extra_fields`. A `ZarrV3ConsolidatedMetadata`
            given as `consolidated_metadata` is read in this model's context and
            written as its document.

        Returns
        -------
        ZarrV3GroupMetadata
            The model of the changed document.

        Raises
        ------
        TypeError
            If a member is one `replace` does not take, a key of `extra_fields` is
            one the spec defines or `replace` takes by name, or a value is a
            declaration instead of JSON.
        MetadataValidationError
            If the resulting document has a problem, such as a listed model that
            conflicts with this model's context.
        """
        changes = member_changes(
            members, ZarrV3GroupMetadataUpdate, GroupExtraFieldDefinition.spec_members
        )
        document: dict[str, object] = {**self._document, **_written(changes, self._context)}
        for key, value in changes.items():
            if value is UNSET:
                del document[key]
        return type(self)(document, context=self._context)

    def __replace__(self, /, **members: Unpack[ZarrV3GroupMetadataUpdate]) -> ZarrV3GroupMetadata:
        """Return `self.replace(**members)`.

        `copy.replace(model, **members)` (Python 3.13) calls this method. A
        subclass that overrides `replace` changes what `copy.replace` does too.
        """
        return self.replace(**members)

    def canonicalize(self) -> ZarrV3GroupMetadata:
        """Return this model with its document in its simplest equivalent spelling.

        The document is read in this model's context. The result equals this
        model. Every model equal to this one, in this context, gives the same
        document. `to_json` of each result is the same JSON, apart from the order
        of the members of an object. `to_key_value` sorts them with
        `JSONWriter(sort_keys=True)`.

        An empty `attributes` member is left out, because a document without it
        means the same. Each extra field a definition in the context claims is
        written as `canonical_of` writes it. Everything else is kept as written.

        The documents `consolidated_metadata` lists are kept as written, because a
        group does not read them. `consolidated().canonicalize()` returns them in
        their simplest spelling. A group holding that result may not equal this
        one, because a group compares its listing as written.

        Returns
        -------
        ZarrV3GroupMetadata
            The model of the respelled document.
        """
        return type(self)(self._normal_form, context=self._context)

    def with_context(
        self, context: ZarrV3Context = CORE_AND_EXTENSIONS_CONTEXT
    ) -> ZarrV3GroupMetadata:
        """Return this document read in `context`.

        The result need not equal this model. `context` may read a name by another
        definition, or leave it unclaimed. Use `refined_in` to forbid that. The
        existing reading is reused when `context` reads every claim identically.

        Parameters
        ----------
        context : ZarrV3Context, optional
            The context to read the document in. Defaults to
            `CORE_AND_EXTENSIONS_CONTEXT`.

        Returns
        -------
        ZarrV3GroupMetadata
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
    ) -> ZarrV3GroupMetadata:
        """Return this document read in `context`, refusing a contradicted claim.

        `context` may claim names this model's context left unclaimed. It must
        read every claimed name by the same definition.

        The group does not read the documents its `consolidated_metadata` lists,
        and this method does not check them. `consolidated()` on the result reads
        them in `context`. `ZarrV3ConsolidatedMetadata.refined_in` checks that they
        read the same there.

        Parameters
        ----------
        context : ZarrV3Context, optional
            The context to read the document in. Defaults to
            `CORE_AND_EXTENSIONS_CONTEXT`.

        Returns
        -------
        ZarrV3GroupMetadata
            The model of this document in `context`.

        Raises
        ------
        ContextConflictError
            If `context` reads a claimed name by a different definition, or by
            none. The error names each one and its location.
        MetadataValidationError
            If a definition that `context` claims rejects what was written under
            its name.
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

    def refines(self, other: ZarrV3GroupMetadata) -> bool:
        """Return whether this model is `other` read with at least as much knowledge.

        Both conditions must hold:

        - This model's context read every name that `other`'s context read, by the
          same definition.
        - `other.with_context(self.context)` equals this model.

        The group does not read the documents its `consolidated_metadata` lists.
        They are compared as written.

        Parameters
        ----------
        other : ZarrV3GroupMetadata
            The model to compare with.

        Returns
        -------
        bool
            Whether this model refines `other`. False, without raising, when `other`
            is not of this model's exact class, or when its document has a problem
            in this model's context.
        """
        return self._refines(other, lambda: other.with_context(self._context))

    # --- constructors -----------------------------------------------------

    @classmethod
    def create_default(
        cls,
        *,
        context: ZarrV3Context = CORE_AND_EXTENSIONS_CONTEXT,
        **overrides: Unpack[ZarrV3GroupMetadataUpdate],
    ) -> ZarrV3GroupMetadata:
        """Return a group with no attributes, with `overrides` applied.

        Parameters
        ----------
        context : ZarrV3Context, optional
            The context to read the document in. Defaults to
            `CORE_AND_EXTENSIONS_CONTEXT`.
        **overrides : members of ZarrV3GroupMetadataUpdate
            The document members to set. See `replace`. A
            `ZarrV3ConsolidatedMetadata` is accepted as `consolidated_metadata`. A
            member given as `UNSET` is left out.

        Returns
        -------
        ZarrV3GroupMetadata
            The model of the resulting document, read in `context`.

        Raises
        ------
        TypeError
            If `context` is not a `ZarrV3Context`, or `overrides` holds a member or
            value that `replace` refuses.
        MetadataValidationError
            If the resulting document has a problem.
        """
        require_context(context, ZarrV3Context)
        return cls(_default_document(context, overrides), context=context)

    @classmethod
    def from_json(
        cls, data: object, *, context: ZarrV3Context = CORE_AND_EXTENSIONS_CONTEXT
    ) -> ZarrV3GroupMetadata:
        """Return the model of `data`, a v3 group document read in `context`.

        Equivalent to `ZarrV3GroupMetadata(data, context)`.

        Parameters
        ----------
        data : object
            The decoded JSON of the document, not JSON text.
        context : ZarrV3Context, optional
            The context to read the document in. Defaults to
            `CORE_AND_EXTENSIONS_CONTEXT`.

        Returns
        -------
        ZarrV3GroupMetadata
            The model of the document.

        Raises
        ------
        MetadataValidationError
            If the document has a problem. The error holds every problem the read
            finds.
        TypeError
            If `context` is not a `ZarrV3Context`.
        """
        return cls(data, context=context)

    @classmethod
    def from_key_value(
        cls,
        mapping: Mapping[StoreKey, bytes],
        *,
        context: ZarrV3Context = CORE_AND_EXTENSIONS_CONTEXT,
    ) -> ZarrV3GroupMetadata:
        """Return the model of the group document at `zarr.json` in `mapping`.

        Parameters
        ----------
        mapping : Mapping of str to bytes
            The bytes a store holds, by store key.
        context : ZarrV3Context, optional
            The context to read the document in. Defaults to
            `CORE_AND_EXTENSIONS_CONTEXT`.

        Returns
        -------
        ZarrV3GroupMetadata
            The model of the document.

        Raises
        ------
        MetadataValidationError
            If the key is missing, its value is not bytes, its bytes are not JSON,
            or the document is not valid.
        TypeError
            If `context` is not a `ZarrV3Context`. This is checked before any bytes
            are decoded.
        """
        require_context(context, ZarrV3Context)
        return cls(load_store_json(mapping, ZARR_V3_GROUP_METADATA_STORE_KEY), context=context)


def _default_document(
    context: ZarrV3Context, members: ZarrV3GroupMetadataUpdate
) -> dict[str, object]:
    given = member_changes(
        members, ZarrV3GroupMetadataUpdate, GroupExtraFieldDefinition.spec_members
    )
    return default_document(
        context,
        fixed={"zarr_format": 3, "node_type": "group"},
        defaults={},
        derived={},
        given=_written(given, context),
    )


def default_group_metadata_v3(
    *,
    context: ZarrV3Context = CORE_AND_EXTENSIONS_CONTEXT,
    **members: Unpack[ZarrV3GroupMetadataUpdate],
) -> ZarrV3GroupMetadataJSON:
    """Return the document that `ZarrV3GroupMetadata.create_default` reads.

    The document is not read, so it may have a problem for a reader to report. Each
    object and array in it is a copy, which the caller may change. A value that is not
    JSON is held as given.

    Parameters
    ----------
    context : ZarrV3Context, optional
        The context to read a given `ZarrV3ConsolidatedMetadata` in. Defaults to
        `CORE_AND_EXTENSIONS_CONTEXT`.
    **members : ZarrV3GroupMetadataUpdate
        The members to set. They are what `replace` takes, including `UNSET` to drop a
        member and a `ZarrV3ConsolidatedMetadata` as `consolidated_metadata`, whose
        document is written.

    Returns
    -------
    ZarrV3GroupMetadataJSON
        The document.

    Raises
    ------
    TypeError
        If `context` is not a `ZarrV3Context`, or `members` holds what `replace`
        refuses with `TypeError`.
    MetadataValidationError
        If a given `ZarrV3ConsolidatedMetadata` has a problem in `context`.
    """
    require_context(context, ZarrV3Context)
    document = _default_document(context, members)
    return cast(
        "ZarrV3GroupMetadataJSON",
        whole_document(document, ZarrV3GroupMetadataJSON.__required_keys__),
    )


def _written(members: Mapping[str, object], context: ZarrV3Context) -> dict[str, object]:
    """Return `members` with a consolidated metadata model replaced by its document.

    The models that the consolidated metadata lists are first read in `context` (see
    `ZarrV3ConsolidatedMetadataInput`). The group then never writes a listing that its
    own context reads differently.

    Parameters
    ----------
    members : Mapping of str to object
        The members given to `replace` or `create_default` of a group.
    context : ZarrV3Context
        The context the group is read in.

    Returns
    -------
    dict of str to object
        The members. A `ZarrV3ConsolidatedMetadata` given as `consolidated_metadata`
        is replaced by its document.

    Raises
    ------
    MetadataValidationError
        If a listed model has a problem in `context`. Each problem is located in the
        group.
    """
    given = members.get(ZARR_V3_CONSOLIDATED_METADATA_KEY)
    if not isinstance(given, ZarrV3ConsolidatedMetadata):
        return dict(members)
    if given.context != context:
        try:
            given = ZarrV3ConsolidatedMetadata(
                {**given.to_json(), "metadata": dict(given.metadata)}, context=context
            )
        except MetadataValidationError as error:
            raise MetadataValidationError(
                prefixed(ZARR_V3_CONSOLIDATED_METADATA_KEY, error.problems)
            ) from error
    return {**members, ZARR_V3_CONSOLIDATED_METADATA_KEY: given.to_json()}


class ZarrV3ConsolidatedMetadata(Keyed):
    """A group's inline `consolidated_metadata` member with every listed document read.

    The model also holds the context the documents were read in. It follows the
    reference-implementation convention of embedding consolidated metadata in a
    group's `zarr.json`. A group's own read checks only the member's envelope. This
    model checks:

    - The envelope: `kind` is `"inline"` and `must_understand` is `False`.
    - Each path. A document is stored at its node's path without the leading `/`: the
      node at `/a/b` is at `a/b`.
    - Each listed document, read once as the array or group its `node_type` declares.
    - The hierarchy. The documents and the group form a hierarchy with the group as
      its root.
    - Each listed group's own listing, in a context that claims
      `consolidated_metadata`. A node it lists must be listed here too, with the same
      node type and the same document.

    Build this model to check consolidated metadata before
    `ZarrV3GroupMetadata.replace` writes it into a group. `metadata` maps each path to
    the model of the document at that path. A model is only built by reading.

    Parameters
    ----------
    member : ZarrV3ConsolidatedMetadataInput
        The member in the form a document writes it. An entry of its `metadata` may be
        a `ZarrV3ArrayMetadata` or a `ZarrV3GroupMetadata` in place of a document.
    context : ZarrV3Context, optional
        The context to read each document in. Defaults to
        `CORE_AND_EXTENSIONS_CONTEXT`.

    Raises
    ------
    MetadataValidationError
        If the member has a problem. The error holds every problem, located in the
        member.
    TypeError
        If `context` is not a `ZarrV3Context`.
    """

    __slots__ = ("_context", "_document", "_metadata")

    kind: Final = "inline"
    """How the entries are carried, always `"inline"`.

    The entries are in the group's own document.
    """
    must_understand: Final = False
    """The `must_understand` value, always `False`.

    A reader that does not recognize consolidated metadata may ignore it.
    """

    def __init__(
        self, member: object, context: ZarrV3Context = CORE_AND_EXTENSIONS_CONTEXT
    ) -> None:
        require_context(context, ZarrV3Context)
        # The member is always under a group's key, even when read on its
        # own, so nesting depth is counted from there, as in the group.
        readings, members, document, problems = _read_consolidated_v3(
            member, context, (ZARR_V3_CONSOLIDATED_METADATA_KEY,)
        )
        if len(problems) != 0 or document is None:
            raise MetadataValidationError(problems)
        self._adopt(document, context, _nested_models(context, readings, members))

    @classmethod
    def _of(
        cls,
        document: dict[str, JSONValue],
        context: ZarrV3Context,
        metadata: dict[str, ZarrV3NodeMetadata],
    ) -> ZarrV3ConsolidatedMetadata:
        """Build the model of a member that a read found no problems with.

        The model holds the models that read built. The readers in this package
        build models through this method. Pyright reports these calls as private
        use.
        """
        model = object.__new__(cls)
        model._adopt(document, context, metadata)
        return model

    def _adopt(
        self,
        document: dict[str, JSONValue],
        context: ZarrV3Context,
        metadata: dict[str, ZarrV3NodeMetadata],
    ) -> None:
        self._document = document
        self._context = context
        self._metadata = metadata

    @property
    def reading(self) -> ZarrV3ConsolidatedMetadataReading:
        """The `ZarrV3ConsolidatedMetadataReading` of this member.

        It holds no problems, and this model as `metadata`.
        """
        return ZarrV3ConsolidatedMetadataReading(metadata=self)

    @property
    def context(self) -> ZarrV3Context:
        """The context every listed document was read in."""
        return self._context

    @property
    def metadata(self) -> Mapping[str, ZarrV3NodeMetadata]:
        """A read-only mapping from the path of each listed node to its model.

        A path is relative to the group and has no leading `/`. A value is a
        `ZarrV3ArrayMetadata` or a `ZarrV3GroupMetadata`.
        """
        return MappingProxyType(self._metadata)

    def to_json(self) -> ZarrV3ConsolidatedMetadataJSON:
        """Return the validated member, with its members in the order written.

        Each JSON array is a tuple, and each JSON object a new `dict`.
        `json.dumps` writes the result, but the result does not equal what
        `json.loads` returns. To compare a model with a document, compare models:
        `from_json(document) == model`.

        Returns
        -------
        ZarrV3ConsolidatedMetadataJSON
            The member. It shares no objects with the model.
        """
        return cast("ZarrV3ConsolidatedMetadataJSON", copied(self._document))

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._document!r}, context={self._context!r})"

    def _canonical_document(self) -> Mapping[str, JSONValue]:
        """Return the member with each listed document in its simplest spelling.

        Each document is written as its node's normal form writes it.
        """
        metadata: dict[str, JSONValue] = {
            path: dict(node._normal_form) for path, node in self._metadata.items()
        }
        return {**self._document, "metadata": metadata}

    def _claims(self) -> Claims:
        """Return the claims the context made for each name the documents use."""
        return claims_of(
            located for node in self._metadata.values() for located in node.reading.declarations()
        )

    def __reduce__(self) -> tuple[type[ZarrV3ConsolidatedMetadata], tuple[object, ZarrV3Context]]:
        return type(self), (self._document, self._context)

    def canonicalize(self) -> ZarrV3ConsolidatedMetadata:
        """Return this member with each listed document in its simplest spelling.

        Each document is written as its node's `canonicalize` writes it. The
        member is then read in this model's context. A listed group's own
        `consolidated_metadata` is kept as written. See
        `ZarrV3GroupMetadata.canonicalize`.

        The result equals this model. Every model equal to this one, in this
        context, gives the same member, apart from the order of the members of an
        object. A `JSONWriter(sort_keys=True)` sorts them.

        Returns
        -------
        ZarrV3ConsolidatedMetadata
            The model of the respelled member.
        """
        return type(self)(self._normal_form, context=self._context)

    def with_context(
        self, context: ZarrV3Context = CORE_AND_EXTENSIONS_CONTEXT
    ) -> ZarrV3ConsolidatedMetadata:
        """Return this member with every document read in `context`.

        The result need not equal this model. `context` may read a name by another
        definition, or leave it unclaimed. Use `refined_in` to forbid that. The
        existing readings are reused when `context` reads every claim of every
        document identically.

        Parameters
        ----------
        context : ZarrV3Context, optional
            The context to read each document in. Defaults to
            `CORE_AND_EXTENSIONS_CONTEXT`.

        Returns
        -------
        ZarrV3ConsolidatedMetadata
            The model of this member in `context`.

        Raises
        ------
        MetadataValidationError
            If a document has a problem in `context`.
        TypeError
            If `context` is not a `ZarrV3Context`.
        """
        require_context(context, ZarrV3Context)
        if disagreements(context, self._model_claims).agrees:
            moved = {path: node.with_context(context) for path, node in self._metadata.items()}
            return self._carried_to(self._of(self._document, context, moved))
        return type(self)(self._document, context=context)

    def refined_in(
        self, context: ZarrV3Context = CORE_AND_EXTENSIONS_CONTEXT
    ) -> ZarrV3ConsolidatedMetadata:
        """Return this member read in `context`, refusing a contradicted claim.

        Every document is read in `context`. `context` may claim names this
        model's context left unclaimed. It must read every claimed name by the
        same definition.

        Parameters
        ----------
        context : ZarrV3Context, optional
            The context to read each document in. Defaults to
            `CORE_AND_EXTENSIONS_CONTEXT`.

        Returns
        -------
        ZarrV3ConsolidatedMetadata
            The model of this member in `context`.

        Raises
        ------
        ContextConflictError
            If `context` reads a claimed name by a different definition, or by
            none. The error names each conflict, located at the document's path.
        MetadataValidationError
            If a definition that `context` newly claims rejects what a document
            wrote.
        TypeError
            If `context` is not a `ZarrV3Context`.
        """
        require_context(context, ZarrV3Context)
        conflicts = [
            dataclasses.replace(
                conflict, loc=("metadata", path, *(() if conflict.loc is None else conflict.loc))
            )
            for path, node in self._metadata.items()
            for conflict in located_conflicts(
                node.reading.declarations(),
                disagreements(context, claims_of(node.reading.declarations())).conflicts,
            )
        ]
        if len(conflicts) != 0:
            raise ContextConflictError(conflicts)
        return self.with_context(context)

    def refines(self, other: ZarrV3ConsolidatedMetadata) -> bool:
        """Return whether this model is `other` read with at least as much knowledge.

        Both conditions must hold:

        - This model's context read every name that `other`'s context read, by the
          same definition.
        - `other.with_context(self.context)` equals this model.

        Every document this model holds then refines the document `other` holds at
        the same path, and both hold the same paths.

        Parameters
        ----------
        other : ZarrV3ConsolidatedMetadata
            The model to compare with.

        Returns
        -------
        bool
            Whether this model refines `other`. False, without raising, when `other`
            is not of this model's exact class, or when its member has a problem in
            this model's context.
        """
        return self._refines(other, lambda: other.with_context(self._context))

    @classmethod
    def from_json(
        cls, data: object, *, context: ZarrV3Context = CORE_AND_EXTENSIONS_CONTEXT
    ) -> ZarrV3ConsolidatedMetadata:
        """Return the model of `data`, a group's `consolidated_metadata` member.

        Equivalent to `ZarrV3ConsolidatedMetadata(data, context)`.

        Parameters
        ----------
        data : object
            The decoded JSON of the member, not JSON text.
        context : ZarrV3Context, optional
            The context to read each document in. Defaults to
            `CORE_AND_EXTENSIONS_CONTEXT`. Each document is read once, as the array
            or group its `node_type` declares.

        Returns
        -------
        ZarrV3ConsolidatedMetadata
            The model of the member.

        Raises
        ------
        MetadataValidationError
            If the member has a problem. The error holds every problem found.
        TypeError
            If `context` is not a `ZarrV3Context`.
        """
        return cls(data, context=context)


@dataclass(frozen=True, slots=True)
class ZarrV3GroupMetadataReading:
    """The reading of a v3 group document in a context.

    It holds every problem, each extra field, and the model when there are no
    problems. Readers return it instead of raising.
    """

    problems: tuple[ValidationProblem, ...] = ()
    """Every reason the document is not valid."""
    metadata: ZarrV3GroupMetadata | None = None
    """The document's model. None when the document has a problem."""
    extra_fields: Mapping[str, ResolvedDeclaration[GroupExtraFieldDefinition[Any]]] = (
        dataclasses.field(default_factory=no_extra_fields)
    )
    """The context's reading of each member the spec does not define, by key.

    A value is an `AcceptedDeclaration`, an `UnclaimedDeclaration` when no
    definition in the context claims the key, or a `RefusedDeclaration` when the
    definition that claims the key rejected the member.
    """

    def declarations(self) -> Iterator[tuple[Loc, ResolvedDeclaration[Any]]]:
        """Yield the context's reading of each declaration in the document.

        Each extra field is a declaration at its key. Every declaration nested in
        an extra field is yielded too.

        Yields
        ------
        tuple of Loc and ResolvedDeclaration
            The location of a declaration in the document, and the declaration.
        """
        for key, extra in self.extra_fields.items():
            yield from declarations_of(extra, (key,))

    def __reduce__(self) -> str | tuple[object, ...]:
        # Same as the other readings: pickle through the model, when there
        # is one. A read-only view does not pickle, so the extra fields go
        # as a dict.
        if self.metadata is not None:
            return (reading_of, (self.metadata,))
        return (_group_reading, (self.problems, dict(self.extra_fields)))


def _group_reading(
    problems: tuple[ValidationProblem, ...],
    extra_fields: dict[str, ResolvedDeclaration[GroupExtraFieldDefinition[Any]]],
) -> ZarrV3GroupMetadataReading:
    """Rebuild a group reading that has no model, with read-only extra fields.

    The arguments are the values `ZarrV3GroupMetadataReading.__reduce__` returns.
    """
    return ZarrV3GroupMetadataReading(
        problems=problems, extra_fields=MappingProxyType(extra_fields)
    )


@dataclass(frozen=True, slots=True)
class ZarrV3ConsolidatedMetadataReading:
    """The reading of a group's `consolidated_metadata` member in a context.

    It holds every problem the read found, and the model when there are none.
    """

    problems: tuple[ValidationProblem, ...] = ()
    """Every reason the member is not valid, each located from the member.

    A problem in a listed document is at `("metadata", path, ...)`.
    """
    metadata: ZarrV3ConsolidatedMetadata | None = None
    """The member's model. None when the member has a problem."""

    def declarations(self) -> Iterator[tuple[Loc, ResolvedDeclaration[Any]]]:
        """Yield each declaration of each listed document, located in the member.

        Nothing is yielded when there is no model.

        Yields
        ------
        tuple of Loc and ResolvedDeclaration
            The location of a declaration, and the declaration as read. The
            location starts with `"metadata"` and the document's path.
        """
        if self.metadata is None:
            return
        for path, node in self.metadata.metadata.items():
            for loc, declaration in node.reading.declarations():
                yield ("metadata", path, *loc), declaration

    def __reduce__(self) -> str | tuple[object, ...]:
        # Same as the other readings: pickle through the model, when there is one.
        if self.metadata is not None:
            return (reading_of, (self.metadata,))
        return object.__reduce__(self)


def read_consolidated_metadata_v3(
    value: object, *, context: ZarrV3Context = CORE_AND_EXTENSIONS_CONTEXT
) -> ZarrV3ConsolidatedMetadataReading:
    """Read `value`, a group's `consolidated_metadata` member, in `context`.

    This is the form of `ZarrV3ConsolidatedMetadata(value, context)` that returns
    problems instead of raising them.

    Parameters
    ----------
    value : object
        The member, of any type.
    context : ZarrV3Context, optional
        The context to read each document in. Defaults to
        `CORE_AND_EXTENSIONS_CONTEXT`.

    Returns
    -------
    ZarrV3ConsolidatedMetadataReading
        Every problem the read finds, and the model when there are none.

    Raises
    ------
    TypeError
        If `context` is not a `ZarrV3Context`.
    """
    require_context(context, ZarrV3Context)
    readings, members, document, problems = _read_consolidated_v3(
        value, context, (ZARR_V3_CONSOLIDATED_METADATA_KEY,)
    )
    if len(problems) != 0 or document is None:
        return ZarrV3ConsolidatedMetadataReading(problems=problems)
    model = ZarrV3ConsolidatedMetadata._of(  # pyright: ignore[reportPrivateUsage]
        document, context, _nested_models(context, readings, members)
    )
    return model.reading


@dataclass(frozen=True, slots=True)
class ZarrV3UnknownNodeMetadataReading:
    """The reading of a v3 document that is neither an array nor a group.

    The document's `node_type` is missing, or is neither `"array"` nor `"group"`, or
    the value is not an object. Only its `zarr_format` is read, and the problems
    report it.

    A document in another format is then reported as such. zarr-python 2's draft of
    v3 wrote a root `zarr.json` whose `zarr_format` is a URL, and a v2 document names
    format 2.
    """

    problems: tuple[ValidationProblem, ...]
    """Every reason the document is not an array or a group."""

    @property
    def metadata(self) -> None:
        """The model, always None.

        Without a node type there is no model to choose.
        """
        return None

    def declarations(self) -> Iterator[tuple[Loc, ResolvedDeclaration[Any]]]:
        """Return an empty iterator, because no declaration is read.

        Returns
        -------
        Iterator
            An iterator that yields nothing.
        """
        return iter(())


ZarrV3NodeMetadataReading = TypeAliasType(
    "ZarrV3NodeMetadataReading",
    ZarrV3ArrayMetadataReading | ZarrV3GroupMetadataReading | ZarrV3UnknownNodeMetadataReading,
)
"""The reading of a v3 `zarr.json` that `read_node_metadata_v3` returns.

The document is read as the array or group its `node_type` declares, or as neither.
"""


def read_node_metadata_v3(
    value: object, *, context: ZarrV3Context = CORE_AND_EXTENSIONS_CONTEXT
) -> ZarrV3NodeMetadataReading:
    """Read `value`, a v3 `zarr.json`, in `context` as the node type it declares.

    An array is read by `read_array_metadata_v3`, and a group by
    `read_group_metadata_v3`. No caller has to read `node_type` from unvalidated JSON.

    Parameters
    ----------
    value : object
        The document, of any type.
    context : ZarrV3Context, optional
        The context to read the document in. Defaults to
        `CORE_AND_EXTENSIONS_CONTEXT`.

    Returns
    -------
    ZarrV3NodeMetadataReading
        The reading of the array or group. A `ZarrV3UnknownNodeMetadataReading` when
        the document declares neither, or `value` is not an object. Its problems
        include any problem with `zarr_format`. A document in another format is then
        reported as not v3.

    Raises
    ------
    TypeError
        If `context` is not a `ZarrV3Context`.
    """
    require_context(context, ZarrV3Context)
    node_type, problems = _node_type(value)
    if node_type == "array":
        return read_array_metadata_v3(value, context=context)
    if node_type == "group":
        return read_group_metadata_v3(value, context=context)
    return ZarrV3UnknownNodeMetadataReading(problems)


def read_openable_node_metadata_v3(
    value: object, *, context: ZarrV3Context = CORE_AND_EXTENSIONS_CONTEXT
) -> ZarrV3NodeMetadataReading:
    """Read `value`, a v3 `zarr.json`, and report the declarations `context` does not claim.

    `value` is read in `context` as `read_node_metadata_v3` reads it, and the problems
    of that reading are kept.

    The spec requires a reader to refuse a node with a declaration it does not
    understand. `read_node_metadata_v3` accepts these as `UnclaimedDeclaration`s, to
    keep the format open. This reader reports a problem of kind `unclaimed_declaration`
    at the location of each unclaimed declaration that a reader must understand. It
    reports another for each unclaimed declaration at or inside a codec or storage
    transformer that says `"must_understand": false`. The `ctx` of that problem lists
    the locations of the declarations the caller could leave out, under `optional_at`.
    An extra field that says `"must_understand": false` is ignored whole, with every
    declaration in it. A declaration that holds a value that is not JSON must be
    understood, even when it says `"must_understand": false`. The reading has no model
    when any problem is reported.

    The caller decides what to leave out. To check the result, pass the revised document
    to this function. Locations refer to the document passed in.

    Only metadata is checked. Stored chunks are not read, and neither are the documents
    a group's `consolidated_metadata` lists.

    Parameters
    ----------
    value : object
        The v3 `zarr.json` document, of any type.
    context : ZarrV3Context, optional
        The context to read the document in. Defaults to
        `CORE_AND_EXTENSIONS_CONTEXT`.

    Returns
    -------
    ZarrV3NodeMetadataReading
        The reading of `read_node_metadata_v3`, with the added problems.

    Raises
    ------
    TypeError
        If `context` is not a `ZarrV3Context`.
    """
    reading = read_node_metadata_v3(value, context=context)
    if isinstance(reading, ZarrV3UnknownNodeMetadataReading):
        return reading

    assessment = assess_metadata(reading.declarations(), reading.problems)
    added: list[ValidationProblem] = []
    for item in assessment.unresolved:
        # Keep the existing waiver for optional top-level extra fields.
        if any(len(loc) == 1 and loc[0] in reading.extra_fields for loc in item.optional_at):
            continue
        declaration = item.declaration
        reason = (
            ". Supply a definition or metadata with an allowed omission"
            if item.optional_at
            else ", which a reader must understand to open the node"
        )
        added.append(
            ValidationProblem(
                item.loc,
                f"nothing in the context claims the {kind_name(declaration.read_as)} "
                f"{declaration.name!r}{reason}",
                "unclaimed_declaration",
                ctx={"optional_at": item.optional_at} if item.optional_at else {},
            )
        )
    if not added:
        return reading
    problems = (*assessment.problems, *with_input(added, value))
    return dataclasses.replace(reading, problems=problems, metadata=None)


ZarrV3NodeMetadata = TypeAliasType("ZarrV3NodeMetadata", ZarrV3ArrayMetadata | ZarrV3GroupMetadata)
"""The model of a v3 `zarr.json`.

An array model or a group model, as the document's `node_type` declares.
"""


def node_metadata_from_json_v3(
    data: object, *, context: ZarrV3Context = CORE_AND_EXTENSIONS_CONTEXT
) -> ZarrV3NodeMetadata:
    """Return the model of `data`, a v3 `zarr.json`, as the node type it declares.

    Parameters
    ----------
    data : object
        The document, as decoded JSON.
    context : ZarrV3Context, optional
        The context to read the document in. Defaults to
        `CORE_AND_EXTENSIONS_CONTEXT`.

    Returns
    -------
    ZarrV3NodeMetadata
        What `ZarrV3ArrayMetadata.from_json` or `ZarrV3GroupMetadata.from_json`
        returns.

    Raises
    ------
    MetadataValidationError
        If `read_node_metadata_v3` finds a problem, including a `node_type` that is
        neither array nor group. The error holds every problem.
    TypeError
        If `context` is not a `ZarrV3Context`.
    """
    require_context(context, ZarrV3Context)
    reading = read_node_metadata_v3(data, context=context)
    if reading.metadata is None:
        raise MetadataValidationError(reading.problems)
    return reading.metadata


def node_metadata_from_key_value_v3(
    mapping: Mapping[StoreKey, bytes], *, context: ZarrV3Context = CORE_AND_EXTENSIONS_CONTEXT
) -> ZarrV3NodeMetadata:
    """Return the model of the document at `zarr.json` in `mapping`.

    The document is read as `node_metadata_from_json_v3` reads it.

    Parameters
    ----------
    mapping : Mapping of str to bytes
        The bytes a store holds, by store key.
    context : ZarrV3Context, optional
        The context to read the document in. Defaults to
        `CORE_AND_EXTENSIONS_CONTEXT`.

    Returns
    -------
    ZarrV3NodeMetadata
        The array model or group model, as the document's `node_type` declares.

    Raises
    ------
    MetadataValidationError
        If the key is missing, its value is not bytes, its bytes are not JSON, or the
        document is not a valid array or group.
    TypeError
        If `context` is not a `ZarrV3Context`.
    """
    require_context(context, ZarrV3Context)
    # Array documents and group documents are both stored at `zarr.json`.
    document = load_store_json(mapping, ZARR_V3_GROUP_METADATA_STORE_KEY)
    return node_metadata_from_json_v3(document, context=context)


def _read_node_v3(
    value: object, context: ZarrV3Context, at: tuple[str | int, ...] = ()
) -> tuple[ZarrV3NodeMetadataReading, ArrayMembersV3 | GroupMembersV3 | None]:
    """Read `value` as `read_node_metadata_v3` does, without building models.

    Parameters
    ----------
    value : object
        The document, of any type.
    context : ZarrV3Context
        The context to read the document in.
    at : tuple of str or int, optional
        The location of `value` within the input document. Nesting depth is counted
        from the root of the input document.

    Returns
    -------
    tuple
        The reading, and the refined members of the array or group. The members are
        None for a document that is neither. A document nested too deep is not read.
        Its problem is the one `_refine` reports for a container at that depth.
    """
    past = nested_past_the_levels(value, at)
    if past is not None:
        return ZarrV3UnknownNodeMetadataReading(within((past,), at)), None
    node_type, problems = _node_type(value)
    if node_type == "array":
        return read_array_v3(value, context, at=at)
    if node_type == "group":
        return read_group_v3(value, context, at=at)
    return ZarrV3UnknownNodeMetadataReading(problems), None


def _node_type(value: object) -> tuple[ZarrV3NodeType | None, tuple[ValidationProblem, ...]]:
    """Return the node type `value` declares, or the problems when it declares none.

    When a document declares no valid node type, its `zarr_format` is checked too. A
    document in another format is then reported as not v3.

    Parameters
    ----------
    value : object
        The document, of any type.

    Returns
    -------
    tuple
        The node type, one of `ZARR_V3_NODE_TYPE`, and no problems. None, with the
        problems, when `value` declares none of them or is not an object.
    """
    if not is_object(value):
        return None, not_an_object(value)
    document = value
    node_type = document.get("node_type")
    if is_zarr_v3_node_type(node_type):
        return node_type, ()
    problems = [
        *missing_keys(frozenset({"zarr_format"}), document),
        *check_literal(document, "zarr_format", 3),
    ]
    if "node_type" not in document:
        problems.append(missing_key((), "node_type"))
    else:
        problems.append(outside_of(("node_type",), node_type, ZARR_V3_NODE_TYPE))
    return None, with_input(problems, document)


@dataclass(frozen=True, slots=True)
class GroupMembersV3:
    """The refined members of a v3 group document."""

    attributes: Mapping[str, JSONValue] | None
    """The attributes, empty when the document writes none.

    None when the document is not the group TypedDict (`TypedDocument.document`).
    """
    extra_fields: dict[str, JSONValue]
    """Each member the spec does not define that is JSON, by key."""
    consolidated: dict[str, JSONValue] | UNSET
    """The refined `consolidated_metadata` member, with its listed documents not read.

    `UNSET` when the document writes none, or the member is not a JSON object.
    """
    document: dict[str, JSONValue] | None
    """The refined document that the model holds.

    Each member is as the read refined it, in the order the document writes them.
    None when the read found a problem.
    """


def read_group_metadata_v3(
    value: object, *, context: ZarrV3Context = CORE_AND_EXTENSIONS_CONTEXT
) -> ZarrV3GroupMetadataReading:
    """Read `value`, a v3 group document, in `context`.

    This is the form of `ZarrV3GroupMetadata(value, context)` that returns problems
    instead of raising them.

    A member the spec does not define is allowed, and is read into `extra_fields`. A
    reader must understand each unclaimed one that does not say
    `"must_understand": false`. The model reports these as `must_understand_fields`,
    and `read_openable_node_metadata_v3` reports each one as a problem.

    A `consolidated_metadata` member that `context` claims is checked against the
    envelope the core spec fixes. `CORE_CONTEXT` claims it. The documents it lists are
    not read. `read_consolidated_metadata_v3` reads them.

    Parameters
    ----------
    value : object
        The document, of any type.
    context : ZarrV3Context, optional
        The context to read the document in. Defaults to
        `CORE_AND_EXTENSIONS_CONTEXT`.

    Returns
    -------
    ZarrV3GroupMetadataReading
        Every problem, and the model when there are none.

    Raises
    ------
    TypeError
        If `context` is not a `ZarrV3Context`.
    """
    require_context(context, ZarrV3Context)
    reading, members = read_group_v3(value, context)
    if members is None or members.document is None:
        return reading
    return ZarrV3GroupMetadata._of(members.document, context, reading, members).reading  # pyright: ignore[reportPrivateUsage]


def read_group_v3(
    value: object, context: ZarrV3Context, *, at: tuple[str | int, ...] = ()
) -> tuple[ZarrV3GroupMetadataReading, GroupMembersV3 | None]:
    """Read `value`, a v3 group document, in `context`, without building a model.

    Each member the spec does not define is read as an extra field of the group, by
    the definition in `context` that claims its key.

    Parameters
    ----------
    value : object
        The document, of any type.
    context : ZarrV3Context
        The context to read the document in.
    at : tuple of str or int, optional
        The location of this document within the input document. Nesting depth is
        counted from the root of the input document.

    Returns
    -------
    tuple
        The reading and the refined members. The members are None when `value` is not
        an object.
    """
    if not is_object(value):
        return ZarrV3GroupMetadataReading(problems=not_an_object(value)), None
    # As for an array: the TypedDict types each member first, then each
    # member the spec does not define is read as the context reads it.
    typed = typed_document(value, ZarrV3GroupMetadataJSON, at)
    found: list[ValidationProblem] = list(typed.problems)
    extra_fields, extra, others = read_extra_fields_v3(
        typed.extension_fields, GroupExtraFieldDefinition, context, at
    )
    found.extend(others)
    typed_group = typed.document
    attributes = None if typed_group is None else typed_group.get("attributes", {})
    member = extra_fields.get(ZARR_V3_CONSOLIDATED_METADATA_KEY)
    consolidated: dict[str, JSONValue] | UNSET = member if isinstance(member, dict) else UNSET
    reading = ZarrV3GroupMetadataReading(
        problems=with_input(found, value), extra_fields=MappingProxyType(extra)
    )
    # The document the model holds: each member as it was refined above,
    # in the document's order, built from what was read instead of being
    # refined again.
    document = (
        None
        if typed_group is None or len(found) != 0
        else refined_document(value, typed_group, extra_fields)
    )
    return reading, GroupMembersV3(attributes, extra_fields, consolidated, document)


_CONSOLIDATED_ENVELOPE: Final[dict[str, JSONValue]] = {"kind": "inline", "must_understand": False}
"""The values the convention fixes for `kind` and `must_understand`."""


def _envelope_problems(member: Mapping[object, object], at: Loc) -> tuple[ValidationProblem, ...]:
    """Return why `member` is not the envelope the core spec fixes.

    The member is checked by `ZarrV3ConsolidatedMetadataEnvelopeJSON`, the type that
    the group's extension field checks it by. The entries of `metadata` are left out,
    because each is read as a document.

    Parameters
    ----------
    member : Mapping
        A `consolidated_metadata` object.
    at : Loc
        The location of `member` in the input document.

    Returns
    -------
    tuple of ValidationProblem
        The problems, each located in the member.
    """
    entries = member.get("metadata")
    envelope: Mapping[object, object] = {**member, "metadata": {}} if is_object(entries) else member
    _, found = check(envelope, ZarrV3ConsolidatedMetadataEnvelopeJSON, at)
    return within(found, at)


def _read_node_model(
    entry: ZarrV3ArrayMetadata | ZarrV3GroupMetadata, context: ZarrV3Context, at: Loc
) -> tuple[ZarrV3NodeMetadataReading, ArrayMembersV3 | GroupMembersV3 | None]:
    """Read `entry`, a node model given in place of a listed document, in `context`.

    A model may join consolidated metadata when `context` reads each of its claims by
    the same definition, or claims more.

    Parameters
    ----------
    entry : ZarrV3ArrayMetadata or ZarrV3GroupMetadata
        The node model.
    context : ZarrV3Context
        The context of the consolidated metadata.
    at : Loc
        The location of the entry in the input document.

    Returns
    -------
    tuple
        The reading and the refined members, in one of three forms:

        - The model's own reading, when `context` reads every one of its claims
          identically. A document nested too deep at `at` is read again instead.
        - A new read of the model's document, when `context` claims more. A problem
          found by a newly claiming definition is reported at its location.
        - A reading with problems, and None for the members, when `context` reads a
          name by a different definition, or by none.
    """
    document = entry.to_json()
    found = disagreements(context, claims_of(entry.reading.declarations()))
    if len(found.conflicts) != 0:
        # Read the document again in this context, so the reading belongs to
        # it, like every other reading the consolidated metadata holds.
        # The conflicts become its problems, each at the declaration's location.
        reading, _ = _read_node_v3(document, context, at)
        written = {loc: declaration.name for loc, declaration in entry.reading.declarations()}
        problems = tuple(
            ValidationProblem(
                conflict.loc if conflict.loc is not None else (),
                _conflict_said(
                    conflict, None if conflict.loc is None else written.get(conflict.loc)
                ),
                "invalid_value",
            )
            for conflict in located_conflicts(entry.reading.declarations(), found.conflicts)
        )
        # List the conflicts first: they are the cause of what the re-read finds.
        return _with_problems(reading, (*problems, *reading.problems)), None
    if found.agrees:
        # Use the model's own reading, unless the document is nested too
        # deep at its listed location. In that case, a read from that
        # location reports the problem.
        _, past = refine_json(document, at)
        if len(past) != 0:
            return _read_node_v3(document, context, at)
        moved = entry.with_context(context)
        return moved.reading, moved._members  # pyright: ignore[reportPrivateUsage]
    return _read_node_v3(document, context, at)


def _conflict_said(conflict: Conflict, written: str | None) -> str:
    """Return the message for a model entry whose context conflicts with the listing's.

    The message states the kind, the name as the document writes it, and the
    definition that read it. It then states how the context of the consolidated
    metadata reads the name: by another definition, or by none. When the two
    definitions print the same, the message says only that they differ.

    Parameters
    ----------
    conflict : Conflict
        The conflict between the entry's context and that of the consolidated metadata.
    written : str or None
        The name as the document writes it. None to use the name the definition is
        filed under.

    Returns
    -------
    str
        The message.
    """
    kind, filed = conflict.key
    name = filed if written is None else written
    claimed = definition_said(conflict.claimed)
    head = (
        "expected a document read in the context of the consolidated metadata, got a model that "
        f"reads the {kind_name(kind)} {name!r}"
    )
    if conflict.found is None:
        return f"{head} by {claimed}, which that context leaves unclaimed"
    found = definition_said(conflict.found)
    if claimed == found:
        return f"{head} by another definition than the one that context reads it by, {found}"
    return f"{head} by {claimed}, which that context reads by {found}"


def _with_problems(
    reading: ZarrV3NodeMetadataReading, problems: tuple[ValidationProblem, ...]
) -> ZarrV3NodeMetadataReading:
    """Return `reading` with `problems` as its problems and no model.

    `reading` is a read of a document in the context of the consolidated metadata.
    """
    if isinstance(reading, (ZarrV3GroupMetadataReading, ZarrV3ArrayMetadataReading)):
        return dataclasses.replace(reading, problems=problems, metadata=None)
    return dataclasses.replace(reading, problems=problems)


@dataclass(frozen=True, slots=True)
class _Listing:
    """The documents that a listed group lists in its own `consolidated_metadata`.

    It holds the reading of each document, and the members of each that a model can
    be built from. Both are keyed by path.
    """

    readings: Mapping[str, ZarrV3NodeMetadataReading]
    members: Mapping[str, ArrayMembersV3 | GroupMembersV3]


def _read_consolidated_v3(
    value: object, context: ZarrV3Context, at: tuple[str | int, ...] = ()
) -> tuple[
    dict[str, ZarrV3NodeMetadataReading],
    dict[str, ArrayMembersV3 | GroupMembersV3],
    dict[str, JSONValue] | None,
    tuple[ValidationProblem, ...],
]:
    """Read an inline `consolidated_metadata` member in `context`, with its documents.

    A listed group that has its own listing has that listing read the same way, and
    checked against this one. Each container the reader descends into (the member,
    its `metadata`, and each document) is checked at its location. A chain of
    documents is then bounded by the maximum nesting depth.

    Parameters
    ----------
    value : object
        The member, of any type.
    context : ZarrV3Context
        The context to read each document in.
    at : tuple of str or int, optional
        The location of the member within the input document.

    Returns
    -------
    tuple
        Four values:

        - The reading of each listed document, by path. Each document is read once,
          by the reader that `read_node_metadata_v3` uses.
        - The members of each document that a model can be built from, by path.
        - The refined member, with each document as its read refined it. None when
          there are problems.
        - Every problem, located in the member.
    """
    past = nested_past_the_levels(value, at)
    if past is not None:
        return {}, {}, None, within((past,), at)
    if not is_object(value):
        return (
            {},
            {},
            None,
            with_input((ValidationProblem((), "expected an object", "invalid_type"),), value),
        )
    env = value
    problems = list(_envelope_problems(env, at))
    readings: dict[str, ZarrV3NodeMetadataReading] = {}
    members: dict[str, ArrayMembersV3 | GroupMembersV3] = {}
    listings: dict[str, _Listing] = {}
    node_types: dict[str, NodeType | None] = {}
    entries = env.get("metadata")
    claims_listings = (
        context.claimant(GroupExtraFieldDefinition, ZARR_V3_CONSOLIDATED_METADATA_KEY) is not None
    )
    past = nested_past_the_levels(entries, (*at, "metadata"))
    if is_object(entries) and past is not None:
        problems.extend(within((past,), at))
    elif is_object(entries):
        for key, entry in entries.items():
            if not isinstance(key, str):
                problems.append(non_string_key(key, ("metadata",)))
                continue
            faults = _key_problems(key)
            problems.extend(faults)
            here = (*at, "metadata", key)
            if isinstance(entry, (ZarrV3ArrayMetadata, ZarrV3GroupMetadata)):
                readings[key], child = _read_node_model(entry, context, here)
            else:
                readings[key], child = _read_node_v3(entry, context, here)
            if child is not None:
                members[key] = child
            problems.extend(_prefix("metadata", _prefix(key, readings[key].problems)))
            if (
                isinstance(child, GroupMembersV3)
                and child.document is not None
                and child.consolidated is not UNSET
                and claims_listings
            ):
                # A listed group with no problem of its own, which lists
                # documents too, in a context that reads a listing: read its
                # listing, located in its document. In a context that leaves
                # the member unclaimed, the listed group does not read it,
                # so neither does this.
                nested, nested_members, _, inside = _read_consolidated_v3(
                    child.consolidated, context, (*here, ZARR_V3_CONSOLIDATED_METADATA_KEY)
                )
                listings[key] = _Listing(nested, nested_members)
                problems.extend(
                    _prefix(
                        "metadata", _prefix(key, _prefix(ZARR_V3_CONSOLIDATED_METADATA_KEY, inside))
                    )
                )
            if len(faults) == 0:
                node_types[key] = _node_type_of(readings[key])
    problems.extend(_hierarchy_problems(node_types))
    for key, listing in listings.items():
        if key in node_types:
            problems.extend(_nested_listing_problems(key, listing, readings, members, node_types))
    refined: dict[str, JSONValue] | None = None
    if len(problems) == 0:
        # There are no problems, so every entry has members and a
        # document. The envelope has the declared values, in the member's
        # key order.
        documents = {
            path: _document_of(members[path]) for path in cast("Mapping[str, object]", entries)
        }
        held: dict[str, JSONValue] = {**_CONSOLIDATED_ENVELOPE, "metadata": documents}
        refined = {key: held[key] for key in cast("Mapping[str, object]", env)}
    # Each problem carries the value found at its location, as every other
    # reader's problems do.
    return readings, members, refined, with_input(problems, value)


def _document_of(members: ArrayMembersV3 | GroupMembersV3) -> dict[str, JSONValue]:
    """Return the refined document held by `members`.

    Parameters
    ----------
    members : ArrayMembersV3 or GroupMembersV3
        The members of a node that a read found no problems with.

    Returns
    -------
    dict of str to JSONValue
        The refined document.

    Raises
    ------
    TypeError
        If the members hold no document. A read that found no problems rules that out.
    """
    if members.document is None:
        msg = "expected the members of a document a read found nothing wrong with"
        raise TypeError(msg)
    return members.document


def _key_problems(key: str) -> list[ValidationProblem]:
    """Return why `key` is not a valid key for a document in consolidated metadata.

    Consolidated metadata holds the hierarchy below its group, with the group as the
    root. The reference implementation stores the document of each node at the node's
    path in that hierarchy, without the leading `/`: the node at `/a/b` is at the key
    `a/b`.

    Parameters
    ----------
    key : str
        The key of an entry of `metadata`.

    Returns
    -------
    list of ValidationProblem
        One problem at the key. Empty when the key is valid.
    """
    faults = _below_faults(key)
    if len(faults) == 0:
        return []
    message = f"expected the path of a node below the group, got {shown(key)}, which {said(faults)}"
    return [ValidationProblem(("metadata", key), message, "invalid_value")]


def _nested_listing_problems(
    key: str,
    listing: _Listing,
    readings: Mapping[str, ZarrV3NodeMetadataReading],
    members: Mapping[str, ArrayMembersV3 | GroupMembersV3],
    node_types: Mapping[str, NodeType | None],
) -> list[ValidationProblem]:
    """Check a listed group's own listing against the outer group's flat listing.

    The reference implementation lists every node below the group in the group's own
    listing, as a flat mapping. It gives each group it lists an empty listing of its
    own. Every node that a listed group lists must then also be listed by the outer
    group, at the joined key, and both readings must give the same node type and the
    same document:

    - The reference reader would drop a node that only the nested listing has.
    - A node listed with another type contradicts the tree.
    - A node listed with a different document would give a reader two answers for one
      node.

    Only the entries of this listing are checked. Deeper listings are checked when
    the listing that holds them is read. A document with its own problem is reported
    for that problem.

    Parameters
    ----------
    key : str
        The path of the listed group in the outer listing.
    listing : _Listing
        The group's own consolidated listing, as read.
    readings : Mapping of str to ZarrV3NodeMetadataReading
        The reading of each document the outer group lists, by path.
    members : Mapping of str to ArrayMembersV3 or GroupMembersV3
        The members of each document the outer group lists, by path.
    node_types : Mapping of str to NodeType or None
        The node type of each document the outer group lists, by path.

    Returns
    -------
    list of ValidationProblem
        The problems, each located at the nested entry.
    """
    problems: list[ValidationProblem] = []
    for path, entry in listing.readings.items():
        if len(_below_faults(path)) != 0:
            # The nested listing's own read reports a key that is not a node path.
            continue
        joined = f"{key}/{path}"
        here = ("metadata", key, ZARR_V3_CONSOLIDATED_METADATA_KEY, "metadata", path)
        if joined not in node_types:
            message = (
                f"expected a node the group lists, got {shown(f'/{joined}')}, which "
                f"{shown(f'/{key}')} lists alone"
            )
            problems.append(ValidationProblem(here, message, "invalid_value"))
            continue
        flat, nested = node_types[joined], _node_type_of(entry)
        if flat is not None and nested is not None and flat != nested:
            message = (
                f"expected {_an(flat)}, as the group lists {shown(f'/{joined}')}, got {_an(nested)}"
            )
            problems.append(ValidationProblem(here, message, "invalid_value"))
            continue
        own = listing.members.get(path)
        flat_members = members.get(joined)
        # A document with a problem of its own may still have members (a
        # group whose attributes are not an object has them, without the
        # attributes), so the problems decide whether the two are compared.
        # An unknown key leaves the rest of the document read, so a copy
        # with only that is still compared.
        if (
            own is not None
            and flat_members is not None
            and _read_whole(entry)
            and _read_whole(readings[joined])
            and not _read_alike(readings[joined], flat_members, entry, own)
        ):
            message = (
                f"expected the document the group lists at {shown(f'/{joined}')}, got one "
                "that reads otherwise: one node, one document"
            )
            problems.append(ValidationProblem(here, message, "invalid_value"))
    return problems


def _read_whole(reading: ZarrV3NodeMetadataReading) -> bool:
    """Return whether `reading` read every member of its document.

    True when its only problems are unknown keys. Those are reported and left out.
    """
    return all(found.kind == "unknown_key" for found in reading.problems)


def _read_alike(
    reading: ZarrV3NodeMetadataReading,
    members: ArrayMembersV3 | GroupMembersV3,
    other: ZarrV3NodeMetadataReading,
    other_members: ArrayMembersV3 | GroupMembersV3,
) -> bool:
    """Return whether two documents of one node read the same.

    Arrays are compared by their model keys. Groups are compared by their attributes
    and extra fields only. Each group's listing is checked separately, at its own
    location.
    """
    if isinstance(reading, ZarrV3ArrayMetadataReading) and isinstance(
        other, ZarrV3ArrayMetadataReading
    ):
        if not isinstance(members, ArrayMembersV3) or not isinstance(other_members, ArrayMembersV3):
            return True
        return array_key_of(reading, members) == array_key_of(other, other_members)
    if (
        isinstance(reading, ZarrV3GroupMetadataReading)
        and isinstance(other, ZarrV3GroupMetadataReading)
        and isinstance(members, GroupMembersV3)
        and isinstance(other_members, GroupMembersV3)
    ):
        return (json_text(members.attributes), _unlisted_declarations(reading)) == (
            json_text(other_members.attributes),
            _unlisted_declarations(other),
        )
    return True


def _unlisted_declarations(
    reading: ZarrV3GroupMetadataReading,
) -> dict[str, ResolvedDeclaration[GroupExtraFieldDefinition[Any]]]:
    """Return the extra field declarations of a group reading, without its own listing."""
    return {
        key: declaration
        for key, declaration in reading.extra_fields.items()
        if key != ZARR_V3_CONSOLIDATED_METADATA_KEY
    }


def _an(node_type: NodeType) -> str:
    return "an array" if node_type == "array" else "a group"


def _hierarchy_problems(node_types: Mapping[str, NodeType | None]) -> list[ValidationProblem]:
    """Return why the listed documents and their group do not form a valid hierarchy.

    The group is the root. `hierarchy_problems` does the check.

    Parameters
    ----------
    node_types : Mapping of str to NodeType or None
        The node type of each document by its key. None for a document with no node
        type the spec defines. It holds only keys that `_key_problems` finds no
        problems with.

    Returns
    -------
    list of ValidationProblem
        The problems, each at the key it is about.
    """
    nodes: dict[str, NodeType | None] = {"/": "group"}
    nodes.update((f"/{key}", node_type) for key, node_type in node_types.items())
    return [
        ValidationProblem(("metadata", cast("str", found.loc[0])[1:]), found.message, found.kind)
        for found in hierarchy_problems(nodes)
    ]


def _node_type_of(reading: ZarrV3NodeMetadataReading) -> NodeType | None:
    """Return the node type a document declares, as its reading shows.

    None when it declares none.
    """
    if isinstance(reading, ZarrV3ArrayMetadataReading):
        return "array"
    if isinstance(reading, ZarrV3GroupMetadataReading):
        return "group"
    return None


def _below_faults(path: str) -> list[str]:
    """Return each reason `path` is not a valid path of a node below a group.

    `path` is relative to the group.
    """
    if path == "":
        return ["is the group's own"]
    if path.startswith("/"):
        return ['starts with "/"']
    return path_faults(f"/{path}")


def _nested_models(
    context: ZarrV3Context,
    readings: Mapping[str, ZarrV3NodeMetadataReading],
    members: Mapping[str, ArrayMembersV3 | GroupMembersV3],
) -> dict[str, ZarrV3NodeMetadata]:
    """Return the model, in `context`, of each document a model can be built from.

    A model that a reading already holds is reused when it is in `context`. Otherwise
    the model is built from its reading and members, without reading the document
    again.

    Parameters
    ----------
    context : ZarrV3Context
        The context the documents were read in.
    readings : Mapping of str to ZarrV3NodeMetadataReading
        The reading of each listed document, by path.
    members : Mapping of str to ArrayMembersV3 or GroupMembersV3
        The members of each listed document that a model can be built from, by path.

    Returns
    -------
    dict of str to ZarrV3NodeMetadata
        The models, by path.
    """
    models: dict[str, ZarrV3NodeMetadata] = {}
    for path, child in members.items():
        reading = readings[path]
        held = reading.metadata
        if held is not None and held.context is context:
            models[path] = held
            continue
        if isinstance(reading, ZarrV3ArrayMetadataReading) and isinstance(child, ArrayMembersV3):
            models[path] = ZarrV3ArrayMetadata._of(  # pyright: ignore[reportPrivateUsage]
                child.document, context, reading, child
            )
        elif (
            isinstance(reading, ZarrV3GroupMetadataReading)
            and isinstance(child, GroupMembersV3)
            and child.document is not None
        ):
            models[path] = ZarrV3GroupMetadata._of(  # pyright: ignore[reportPrivateUsage]
                child.document, context, reading, child
            )
    return models
