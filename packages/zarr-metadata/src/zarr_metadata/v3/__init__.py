"""The JSON types of Zarr v3 metadata, and every v3 definition and context.

The types defined for this module are the JSON of a declaration
(`ZarrV3DeclarationJSON`: a `ZarrV3ExtensionName` or a `ZarrV3NamedConfigJSON` object),
the JSON of a declaration that a reader must understand
(`ZarrV3MandatoryDeclarationJSON`, with `ZarrV3MandatoryNamedConfigJSON`), the JSON of
an extra field (`ZarrV3ExtensionField`), the node type (`ZarrV3NodeType`), and the node
name and path (`NodeName`, `NodePath`).

The other names live in submodules:

- `array`, `group` and `consolidated` hold the document types of each node.
- `codec`, `data_type`, `chunk_grid` and `chunk_key_encoding` hold the extensions: each
  definition, with its configuration types and constants.
- `definition` holds the kinds, the declaration aliases, `ZarrV3Kind`,
  `ZarrV3ContextSlots`, `ZarrV3Context` and the contexts this package provides.

This module also exports every v3 definition (`BYTES_CODEC`, `FLOAT64_DATA_TYPE`,
`REGULAR_CHUNK_GRID`, ...), the contexts `CORE_CONTEXT`, `CORE_AND_EXTENSIONS_CONTEXT`
and `ZARR_PYTHON_CONTEXT`, and the context class `ZarrV3Context`. One import is then
enough to build or update a context. Each is the same object as in its submodule. The
kinds, the declaration aliases, `ZarrV3Kind` and `ZarrV3ContextSlots` are only in
`zarr_metadata.v3.definition`.

The deprecated names `CORE` and `CORE_AND_EXTENSIONS` resolve to `CORE_CONTEXT` and
`CORE_AND_EXTENSIONS_CONTEXT` as module attributes and emit a `DeprecationWarning`.
"""

from typing import TYPE_CHECKING

from zarr_metadata._common import (
    ZarrV3ExtensionName,
    ZarrV3MandatoryNamedConfigJSON,
    ZarrV3NamedConfigJSON,
)
from zarr_metadata._renamed import renamed_context
from zarr_metadata.v3._common import (
    ZARR_V3_NODE_TYPE,
    ZarrV3DeclarationJSON,
    ZarrV3ExtensionField,
    ZarrV3MandatoryDeclarationJSON,
    ZarrV3NodeType,
    is_zarr_v3_node_type,
)
from zarr_metadata.v3._core import RENAMED_CONTEXTS
from zarr_metadata.v3._hierarchy import NodeName, NodePath
from zarr_metadata.v3.chunk_grid.rectilinear import RECTILINEAR_CHUNK_GRID
from zarr_metadata.v3.chunk_grid.regular import REGULAR_CHUNK_GRID
from zarr_metadata.v3.chunk_key_encoding.default import DEFAULT_CHUNK_KEY_ENCODING
from zarr_metadata.v3.chunk_key_encoding.v2 import V2_CHUNK_KEY_ENCODING
from zarr_metadata.v3.codec.blosc import BLOSC_CODEC
from zarr_metadata.v3.codec.bytes import BYTES_CODEC
from zarr_metadata.v3.codec.cast_value import CAST_VALUE_CODEC
from zarr_metadata.v3.codec.crc32c import CRC32C_CODEC
from zarr_metadata.v3.codec.gzip import GZIP_CODEC
from zarr_metadata.v3.codec.scale_offset import SCALE_OFFSET_CODEC
from zarr_metadata.v3.codec.sharding_indexed import SHARDING_INDEXED_CODEC
from zarr_metadata.v3.codec.transpose import TRANSPOSE_CODEC
from zarr_metadata.v3.codec.vlen_bytes import VLEN_BYTES_CODEC
from zarr_metadata.v3.codec.vlen_utf8 import VLEN_UTF8_CODEC
from zarr_metadata.v3.codec.zstd import ZSTD_CODEC
from zarr_metadata.v3.consolidated import CONSOLIDATED_METADATA_EXTRA_FIELD
from zarr_metadata.v3.data_type.bool import BOOL_DATA_TYPE
from zarr_metadata.v3.data_type.bytes import BYTES_DATA_TYPE
from zarr_metadata.v3.data_type.complex64 import COMPLEX64_DATA_TYPE
from zarr_metadata.v3.data_type.complex128 import COMPLEX128_DATA_TYPE
from zarr_metadata.v3.data_type.fixed_length_utf32 import FIXED_LENGTH_UTF32_DATA_TYPE
from zarr_metadata.v3.data_type.float16 import FLOAT16_DATA_TYPE
from zarr_metadata.v3.data_type.float32 import FLOAT32_DATA_TYPE
from zarr_metadata.v3.data_type.float64 import FLOAT64_DATA_TYPE
from zarr_metadata.v3.data_type.int8 import INT8_DATA_TYPE
from zarr_metadata.v3.data_type.int16 import INT16_DATA_TYPE
from zarr_metadata.v3.data_type.int32 import INT32_DATA_TYPE
from zarr_metadata.v3.data_type.int64 import INT64_DATA_TYPE
from zarr_metadata.v3.data_type.null_terminated_bytes import NULL_TERMINATED_BYTES_DATA_TYPE
from zarr_metadata.v3.data_type.numpy_datetime64 import NUMPY_DATETIME64_DATA_TYPE
from zarr_metadata.v3.data_type.numpy_timedelta64 import NUMPY_TIMEDELTA64_DATA_TYPE
from zarr_metadata.v3.data_type.raw import RAW_BYTES_DATA_TYPE
from zarr_metadata.v3.data_type.string import STRING_DATA_TYPE
from zarr_metadata.v3.data_type.struct import STRUCT_DATA_TYPE
from zarr_metadata.v3.data_type.uint8 import UINT8_DATA_TYPE
from zarr_metadata.v3.data_type.uint16 import UINT16_DATA_TYPE
from zarr_metadata.v3.data_type.uint32 import UINT32_DATA_TYPE
from zarr_metadata.v3.data_type.uint64 import UINT64_DATA_TYPE
from zarr_metadata.v3.data_type.variable_length_bytes import VARIABLE_LENGTH_BYTES_DATA_TYPE
from zarr_metadata.v3.data_type.zarr_python_raw_bytes import ZARR_PYTHON_RAW_BYTES_DATA_TYPE
from zarr_metadata.v3.definition import (
    CORE_AND_EXTENSIONS_CONTEXT,
    CORE_CONTEXT,
    ZARR_PYTHON_CONTEXT,
    ZarrV3Context,
)

__all__ = [
    "BLOSC_CODEC",
    "BOOL_DATA_TYPE",
    "BYTES_CODEC",
    "BYTES_DATA_TYPE",
    "CAST_VALUE_CODEC",
    "COMPLEX64_DATA_TYPE",
    "COMPLEX128_DATA_TYPE",
    "CONSOLIDATED_METADATA_EXTRA_FIELD",
    "CORE_AND_EXTENSIONS_CONTEXT",
    "CORE_CONTEXT",
    "CRC32C_CODEC",
    "DEFAULT_CHUNK_KEY_ENCODING",
    "FIXED_LENGTH_UTF32_DATA_TYPE",
    "FLOAT16_DATA_TYPE",
    "FLOAT32_DATA_TYPE",
    "FLOAT64_DATA_TYPE",
    "GZIP_CODEC",
    "INT8_DATA_TYPE",
    "INT16_DATA_TYPE",
    "INT32_DATA_TYPE",
    "INT64_DATA_TYPE",
    "NULL_TERMINATED_BYTES_DATA_TYPE",
    "NUMPY_DATETIME64_DATA_TYPE",
    "NUMPY_TIMEDELTA64_DATA_TYPE",
    "RAW_BYTES_DATA_TYPE",
    "RECTILINEAR_CHUNK_GRID",
    "REGULAR_CHUNK_GRID",
    "SCALE_OFFSET_CODEC",
    "SHARDING_INDEXED_CODEC",
    "STRING_DATA_TYPE",
    "STRUCT_DATA_TYPE",
    "TRANSPOSE_CODEC",
    "UINT8_DATA_TYPE",
    "UINT16_DATA_TYPE",
    "UINT32_DATA_TYPE",
    "UINT64_DATA_TYPE",
    "V2_CHUNK_KEY_ENCODING",
    "VARIABLE_LENGTH_BYTES_DATA_TYPE",
    "VLEN_BYTES_CODEC",
    "VLEN_UTF8_CODEC",
    "ZARR_PYTHON_CONTEXT",
    "ZARR_PYTHON_RAW_BYTES_DATA_TYPE",
    "ZARR_V3_NODE_TYPE",
    "ZSTD_CODEC",
    "NodeName",
    "NodePath",
    "ZarrV3Context",
    "ZarrV3DeclarationJSON",
    "ZarrV3ExtensionField",
    "ZarrV3ExtensionName",
    "ZarrV3MandatoryDeclarationJSON",
    "ZarrV3MandatoryNamedConfigJSON",
    "ZarrV3NamedConfigJSON",
    "ZarrV3NodeType",
    "is_zarr_v3_node_type",
]


if not TYPE_CHECKING:
    # Hidden from type checkers, which would otherwise read every missing
    # name of this module as a context.
    def __getattr__(name: str) -> object:
        """Return the context that a deprecated name refers to.

        The deprecated names are `CORE` and `CORE_AND_EXTENSIONS`. Emits a
        `DeprecationWarning`.

        Raises
        ------
        AttributeError
            If `name` is not a deprecated name.
        """
        return renamed_context(__name__, name, RENAMED_CONTEXTS)
