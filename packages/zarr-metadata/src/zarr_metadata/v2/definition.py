"""The public module for reading Zarr v2 declarations against their definitions.

A v2 array document has two kinds of declaration: its `dtype`, and the codecs in
`compressor` and `filters`. `ZarrV2DataTypeDefinition` and `ZarrV2CodecDefinition` are
the two kinds.

Zarr v2 has no extension registry. `CORE_V2_CONTEXT` is the context this package
provides for it. It holds the data types that zarr-python 2.x writes, with one
definition per NumPy family. It also holds the codecs that numcodecs 0.16 configures,
with one definition per id that this package models.

`ZarrV2Context` is the class of a v2 context. It has a slot for each kind of v2
declaration, `data_types` and `codecs`. It has the `copy`, `union` and `claimant`
methods that `ZarrV3Context` has. A v2 reader raises `TypeError` for a v3 context.

To read one declaration, call `zarr_metadata.definition.resolve` with the declaration's
kind. `resolve("<f4", ZarrV2DataTypeDefinition, CORE_V2_CONTEXT)` returns an
`AcceptedDeclaration`, `UnclaimedDeclaration` or `RefusedDeclaration`, and every
problem.

A dtype reads as its family. The byte order, size and unit of the typestr are its
configuration. For example, `<f4` is `float` with `{"byteorder": "<", "itemsize": 4}`,
and its simplest spelling is the typestr again. A records array reads as `struct`, and
the type of each record is a nested declaration. A codec is read by its id, and its
other members are its parameters. A typestr with a type code that the spec does not
list, or a codec id that the package does not model, reads as an `UnclaimedDeclaration`.

The deprecated name `CORE_V2` resolves to `CORE_V2_CONTEXT` as a module attribute and
emits a `DeprecationWarning`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from zarr_metadata._renamed import renamed_context
from zarr_metadata.v2._context import ZarrV2Context, ZarrV2ContextSlots, ZarrV2Kind
from zarr_metadata.v2._core import CORE_V2_CONTEXT, RENAMED_CONTEXTS_V2
from zarr_metadata.v2._declaration_json import ZarrV2CodecDeclaration, ZarrV2DataTypeDeclaration
from zarr_metadata.v2._definition import ZarrV2CodecDefinition, ZarrV2DataTypeDefinition

__all__ = [
    "CORE_V2_CONTEXT",
    "ZarrV2CodecDeclaration",
    "ZarrV2CodecDefinition",
    "ZarrV2Context",
    "ZarrV2ContextSlots",
    "ZarrV2DataTypeDeclaration",
    "ZarrV2DataTypeDefinition",
    "ZarrV2Kind",
]


if not TYPE_CHECKING:
    # Hidden from type checkers, which would otherwise read every missing
    # name of this module as a context.
    def __getattr__(name: str) -> object:
        """Return `CORE_V2_CONTEXT` for the deprecated name `CORE_V2`.

        Emits a `DeprecationWarning`.

        Raises
        ------
        AttributeError
            If `name` is not a deprecated name.
        """
        return renamed_context(__name__, name, RENAMED_CONTEXTS_V2)
