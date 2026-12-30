"""The JSON shapes of a v2 dtype and a v2 codec, and the v2 declaration aliases.

`zarr_metadata.v2.data_type` and `zarr_metadata.v2.codec` export the shapes.
`zarr_metadata.v2.definition` exports the aliases. They are defined here so that
the array document and the definitions can import them without a cycle.
"""

from typing_extensions import TypeAliasType, TypedDict

from zarr_metadata._common import JSONValue

ZarrV2DataTypeMetadata = TypeAliasType(
    "ZarrV2DataTypeMetadata",
    str
    | tuple[
        tuple[str, "ZarrV2DataTypeMetadata"]
        | tuple[str, "ZarrV2DataTypeMetadata", tuple[int, ...]],
        ...,
    ],
)
"""The JSON shape of a v2 `dtype`, a typestr or an array of field records.

A typestr is a NumPy dtype string such as `"<f8"` or `"|S10"`. Its first
character is the byte order. An array of field records describes a structured
dtype. Each record is `[name, dtype]` or `[name, dtype, shape]`. The second form
is a subarray field. The dtype of a record may itself be an array of field
records.

`ZarrV2DataTypeDeclaration` has the same shape. It annotates a member that a
reader resolves as a declaration: the `dtype` of an array document, or the type
of a struct record.

See https://zarr-specs.readthedocs.io/en/latest/v2/v2.0.html#data-type-encoding
"""


class ZarrV2CodecMetadata(TypedDict, extra_items=JSONValue):
    """The JSON shape of a v2 codec, as `compressor` or an element of `filters`.

    It is an object whose `id` member names the codec. Its other members are the
    parameters of the codec, such as `cname` and `clevel` for blosc. Each may hold
    any JSON value.

    See the "compressor" and "filters" sections of
    https://zarr-specs.readthedocs.io/en/latest/v2/v2.0.html
    """

    id: str
    """The numcodecs id that names the codec, such as `"blosc"`.

    A reader refuses an empty id.
    """


ZarrV2DataTypeDeclaration = TypeAliasType("ZarrV2DataTypeDeclaration", ZarrV2DataTypeMetadata)
"""The alias that annotates a member holding a v2 dtype.

A document's `dtype` and the type of a struct record are annotated with it. It has
the shape of `ZarrV2DataTypeMetadata`. A reader resolves a member annotated with it
in the same context as the document or declaration that contains it.
"""

ZarrV2CodecDeclaration = TypeAliasType("ZarrV2CodecDeclaration", ZarrV2CodecMetadata)
"""The alias that annotates a member holding a v2 codec.

A document's `compressor` and each entry of its `filters` are annotated with it. It
has the shape of `ZarrV2CodecMetadata`. A reader resolves a member annotated with it
in the same context as the document or declaration that contains it.
"""


__all__ = [
    "ZarrV2CodecDeclaration",
    "ZarrV2CodecMetadata",
    "ZarrV2DataTypeDeclaration",
    "ZarrV2DataTypeMetadata",
]
