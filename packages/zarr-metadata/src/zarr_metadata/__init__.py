"""Types, models and readers for Zarr v2 and v3 metadata documents.

A convenience namespace that re-exports the names most code needs. Each name has one
home module, where its documentation lives:

- `zarr_metadata.v3` and `zarr_metadata.v2`: the JSON types of each document, extension
  and data type.
- `zarr_metadata.model`: the document models and their readers.
- `zarr_metadata.definition`: definitions, contexts and the declaration reader that both
  formats share.
- `zarr_metadata.problems`: the problems every reader reports.
- `zarr_metadata.typed_json`: `check`, the type checker for JSON.
- `zarr_metadata.json_schema`: JSON Schema output.
- `zarr_metadata.pydantic`: the optional pydantic field types.

For Zarr v3, the namespace holds the models and the JSON types of the documents,
codecs, chunk grids, chunk key encodings and data types. For Zarr v2, it holds the
models, the JSON types of the documents, the store keys, `ZarrV2CodecMetadata` and
`ZarrV2DataTypeMetadata`. The types of the individual v2 codecs and data types are in
`zarr_metadata.v2`.
"""

from importlib.metadata import version

from zarr_metadata.model import (
    UNSET,
    JSONWriter,
    JSONWriterLike,
    JSONWriterSchema,
    ZarrV2ArrayMetadata,
    ZarrV2ArrayMetadataUpdate,
    ZarrV2ConsolidatedMetadata,
    ZarrV2GroupMetadata,
    ZarrV2GroupMetadataUpdate,
    ZarrV3ArrayMetadata,
    ZarrV3ArrayMetadataUpdate,
    ZarrV3ConsolidatedMetadata,
    ZarrV3ConsolidatedMetadataInput,
    ZarrV3GroupMetadata,
    ZarrV3GroupMetadataUpdate,
    ZarrV3NodeMetadataInput,
)
from zarr_metadata.problems import MetadataValidationError, ProblemKind, ValidationProblem
from zarr_metadata.typed_json import JSONValue
from zarr_metadata.v2.array import (
    ZARR_V2_ARRAY_DEFAULT_DIMENSION_SEPARATOR,
    ZARR_V2_ARRAY_DIMENSION_SEPARATOR,
    ZARR_V2_ARRAY_METADATA_STORE_KEY,
    ZARR_V2_ARRAY_ORDER,
    ZarrV2ArrayDimensionSeparator,
    ZarrV2ArrayMetadataJSON,
    ZarrV2ArrayMetadataStoreKey,
    ZarrV2ArrayOrder,
    ZarrV2ZArrayJSON,
)
from zarr_metadata.v2.attributes import (
    ZARR_V2_ATTRIBUTES_STORE_KEY,
    ZarrV2AttributesStoreKey,
    ZarrV2ZAttrsJSON,
)
from zarr_metadata.v2.codec import ZarrV2CodecMetadata
from zarr_metadata.v2.consolidated import (
    ZARR_V2_CONSOLIDATED_METADATA_STORE_KEY,
    ZarrV2ConsolidatedMetadataJSON,
    ZarrV2ConsolidatedMetadataStoreKey,
)
from zarr_metadata.v2.data_type import ZarrV2DataTypeMetadata
from zarr_metadata.v2.group import (
    ZARR_V2_GROUP_METADATA_STORE_KEY,
    ZarrV2GroupMetadataJSON,
    ZarrV2GroupMetadataStoreKey,
    ZarrV2ZGroupJSON,
)
from zarr_metadata.v3 import (
    ZARR_V3_NODE_TYPE,
    ZarrV3DeclarationJSON,
    ZarrV3ExtensionField,
    ZarrV3ExtensionName,
    ZarrV3MandatoryDeclarationJSON,
    ZarrV3MandatoryNamedConfigJSON,
    ZarrV3NamedConfigJSON,
    ZarrV3NodeType,
)
from zarr_metadata.v3.array import (
    ZARR_V3_ARRAY_METADATA_STORE_KEY,
    ZarrV3ArrayMetadataJSON,
    ZarrV3ArrayMetadataStoreKey,
)
from zarr_metadata.v3.chunk_grid.rectilinear import (
    RECTILINEAR_CHUNK_GRID_NAME,
    RectilinearChunkGridMetadata,
    RectilinearChunkGridName,
)
from zarr_metadata.v3.chunk_grid.regular import (
    REGULAR_CHUNK_GRID_NAME,
    RegularChunkGridMetadata,
    RegularChunkGridName,
)
from zarr_metadata.v3.chunk_key_encoding.default import (
    DEFAULT_CHUNK_KEY_ENCODING_DEFAULT_SEPARATOR,
    DEFAULT_CHUNK_KEY_ENCODING_NAME,
    DEFAULT_CHUNK_KEY_ENCODING_SEPARATOR,
    DefaultChunkKeyEncodingMetadata,
    DefaultChunkKeyEncodingName,
    DefaultChunkKeyEncodingSeparator,
)
from zarr_metadata.v3.chunk_key_encoding.v2 import (
    V2_CHUNK_KEY_ENCODING_DEFAULT_SEPARATOR,
    V2_CHUNK_KEY_ENCODING_NAME,
    V2_CHUNK_KEY_ENCODING_SEPARATOR,
    V2ChunkKeyEncodingMetadata,
    V2ChunkKeyEncodingName,
    V2ChunkKeyEncodingSeparator,
)
from zarr_metadata.v3.codec.blosc import (
    BLOSC_CNAME,
    BLOSC_CODEC_NAME,
    BLOSC_SHUFFLE,
    BloscCName,
    BloscCodecMetadata,
    BloscCodecName,
    BloscShuffle,
)
from zarr_metadata.v3.codec.bytes import (
    BYTES_CODEC_NAME,
    ENDIANNESS,
    BytesCodecMetadata,
    BytesCodecName,
    Endianness,
)
from zarr_metadata.v3.codec.cast_value import (
    CAST_OUT_OF_RANGE_MODE,
    CAST_ROUNDING_MODE,
    CAST_VALUE_CODEC_NAME,
    CastOutOfRangeMode,
    CastRoundingMode,
    CastValueCodecMetadata,
    CastValueCodecName,
)
from zarr_metadata.v3.codec.crc32c import CRC32C_CODEC_NAME, Crc32cCodecMetadata, Crc32cCodecName
from zarr_metadata.v3.codec.gzip import GZIP_CODEC_NAME, GzipCodecMetadata, GzipCodecName
from zarr_metadata.v3.codec.scale_offset import (
    SCALE_OFFSET_CODEC_NAME,
    ScaleOffsetCodecMetadata,
    ScaleOffsetCodecName,
)
from zarr_metadata.v3.codec.sharding_indexed import (
    SHARDING_INDEX_LOCATION,
    SHARDING_INDEXED_CODEC_NAME,
    ShardingIndexedCodecMetadata,
    ShardingIndexedCodecName,
    ShardingIndexLocation,
)
from zarr_metadata.v3.codec.transpose import (
    TRANSPOSE_CODEC_NAME,
    TransposeCodecMetadata,
    TransposeCodecName,
)
from zarr_metadata.v3.codec.vlen_bytes import (
    VLEN_BYTES_CODEC_NAME,
    VlenBytesCodecMetadata,
    VlenBytesCodecName,
)
from zarr_metadata.v3.codec.vlen_utf8 import (
    VLEN_UTF8_CODEC_NAME,
    VlenUtf8CodecMetadata,
    VlenUtf8CodecName,
)
from zarr_metadata.v3.codec.zstd import ZSTD_CODEC_NAME, ZstdCodecMetadata, ZstdCodecName
from zarr_metadata.v3.consolidated import (
    ZARR_V3_CONSOLIDATED_METADATA_KEY,
    ZarrV3ConsolidatedMetadataEnvelopeJSON,
    ZarrV3ConsolidatedMetadataJSON,
)
from zarr_metadata.v3.data_type.bool import (
    BOOL_DATA_TYPE_NAME,
    BoolDataTypeName,
    BoolFillValue,
)
from zarr_metadata.v3.data_type.bytes import (
    BYTES_DATA_TYPE_NAME,
    BytesDataTypeName,
    BytesFillValue,
)
from zarr_metadata.v3.data_type.complex64 import (
    COMPLEX64_DATA_TYPE_NAME,
    Complex64DataTypeName,
    Complex64FillValue,
)
from zarr_metadata.v3.data_type.complex128 import (
    COMPLEX128_DATA_TYPE_NAME,
    Complex128DataTypeName,
    Complex128FillValue,
)
from zarr_metadata.v3.data_type.fixed_length_utf32 import (
    FIXED_LENGTH_UTF32_DATA_TYPE_NAME,
    FixedLengthUtf32DataTypeName,
    FixedLengthUtf32FillValue,
)
from zarr_metadata.v3.data_type.float16 import (
    FLOAT16_DATA_TYPE_NAME,
    Float16DataTypeName,
    Float16FillValue,
)
from zarr_metadata.v3.data_type.float32 import (
    FLOAT32_DATA_TYPE_NAME,
    Float32DataTypeName,
    Float32FillValue,
)
from zarr_metadata.v3.data_type.float64 import (
    FLOAT64_DATA_TYPE_NAME,
    Float64DataTypeName,
    Float64FillValue,
)
from zarr_metadata.v3.data_type.int8 import (
    INT8_DATA_TYPE_NAME,
    Int8DataTypeName,
    Int8FillValue,
)
from zarr_metadata.v3.data_type.int16 import (
    INT16_DATA_TYPE_NAME,
    Int16DataTypeName,
    Int16FillValue,
)
from zarr_metadata.v3.data_type.int32 import (
    INT32_DATA_TYPE_NAME,
    Int32DataTypeName,
    Int32FillValue,
)
from zarr_metadata.v3.data_type.int64 import (
    INT64_DATA_TYPE_NAME,
    Int64DataTypeName,
    Int64FillValue,
)
from zarr_metadata.v3.data_type.numpy_datetime64 import (
    NUMPY_DATETIME64_DATA_TYPE_NAME,
    NUMPY_TIME_UNIT,
    NumpyDatetime64DataTypeName,
    NumpyDatetime64FillValue,
    NumpyTimeUnit,
)
from zarr_metadata.v3.data_type.numpy_timedelta64 import (
    NUMPY_TIMEDELTA64_DATA_TYPE_NAME,
    NumpyTimedelta64DataTypeName,
    NumpyTimedelta64FillValue,
)
from zarr_metadata.v3.data_type.raw import RawBytesDataTypeName, RawBytesFillValue
from zarr_metadata.v3.data_type.string import (
    STRING_DATA_TYPE_NAME,
    StringDataTypeName,
    StringFillValue,
)
from zarr_metadata.v3.data_type.struct import (
    STRUCT_DATA_TYPE_NAME,
    StructDataTypeName,
    StructFillValue,
)
from zarr_metadata.v3.data_type.uint8 import (
    UINT8_DATA_TYPE_NAME,
    Uint8DataTypeName,
    Uint8FillValue,
)
from zarr_metadata.v3.data_type.uint16 import (
    UINT16_DATA_TYPE_NAME,
    Uint16DataTypeName,
    Uint16FillValue,
)
from zarr_metadata.v3.data_type.uint32 import (
    UINT32_DATA_TYPE_NAME,
    Uint32DataTypeName,
    Uint32FillValue,
)
from zarr_metadata.v3.data_type.uint64 import (
    UINT64_DATA_TYPE_NAME,
    Uint64DataTypeName,
    Uint64FillValue,
)
from zarr_metadata.v3.group import (
    ZARR_V3_GROUP_METADATA_STORE_KEY,
    ZarrV3GroupMetadataJSON,
    ZarrV3GroupMetadataStoreKey,
)

__version__ = version("zarr-metadata")
"""The installed version of the `zarr-metadata` distribution."""


__all__ = [
    "BLOSC_CNAME",
    "BLOSC_CODEC_NAME",
    "BLOSC_SHUFFLE",
    "BOOL_DATA_TYPE_NAME",
    "BYTES_CODEC_NAME",
    "BYTES_DATA_TYPE_NAME",
    "CAST_OUT_OF_RANGE_MODE",
    "CAST_ROUNDING_MODE",
    "CAST_VALUE_CODEC_NAME",
    "COMPLEX64_DATA_TYPE_NAME",
    "COMPLEX128_DATA_TYPE_NAME",
    "CRC32C_CODEC_NAME",
    "DEFAULT_CHUNK_KEY_ENCODING_DEFAULT_SEPARATOR",
    "DEFAULT_CHUNK_KEY_ENCODING_NAME",
    "DEFAULT_CHUNK_KEY_ENCODING_SEPARATOR",
    "ENDIANNESS",
    "FIXED_LENGTH_UTF32_DATA_TYPE_NAME",
    "FLOAT16_DATA_TYPE_NAME",
    "FLOAT32_DATA_TYPE_NAME",
    "FLOAT64_DATA_TYPE_NAME",
    "GZIP_CODEC_NAME",
    "INT8_DATA_TYPE_NAME",
    "INT16_DATA_TYPE_NAME",
    "INT32_DATA_TYPE_NAME",
    "INT64_DATA_TYPE_NAME",
    "NUMPY_DATETIME64_DATA_TYPE_NAME",
    "NUMPY_TIMEDELTA64_DATA_TYPE_NAME",
    "NUMPY_TIME_UNIT",
    "RECTILINEAR_CHUNK_GRID_NAME",
    "REGULAR_CHUNK_GRID_NAME",
    "SCALE_OFFSET_CODEC_NAME",
    "SHARDING_INDEXED_CODEC_NAME",
    "SHARDING_INDEX_LOCATION",
    "STRING_DATA_TYPE_NAME",
    "STRUCT_DATA_TYPE_NAME",
    "TRANSPOSE_CODEC_NAME",
    "UINT8_DATA_TYPE_NAME",
    "UINT16_DATA_TYPE_NAME",
    "UINT32_DATA_TYPE_NAME",
    "UINT64_DATA_TYPE_NAME",
    "UNSET",
    "V2_CHUNK_KEY_ENCODING_DEFAULT_SEPARATOR",
    "V2_CHUNK_KEY_ENCODING_NAME",
    "V2_CHUNK_KEY_ENCODING_SEPARATOR",
    "VLEN_BYTES_CODEC_NAME",
    "VLEN_UTF8_CODEC_NAME",
    "ZARR_V2_ARRAY_DEFAULT_DIMENSION_SEPARATOR",
    "ZARR_V2_ARRAY_DIMENSION_SEPARATOR",
    "ZARR_V2_ARRAY_METADATA_STORE_KEY",
    "ZARR_V2_ARRAY_ORDER",
    "ZARR_V2_ATTRIBUTES_STORE_KEY",
    "ZARR_V2_CONSOLIDATED_METADATA_STORE_KEY",
    "ZARR_V2_GROUP_METADATA_STORE_KEY",
    "ZARR_V3_ARRAY_METADATA_STORE_KEY",
    "ZARR_V3_CONSOLIDATED_METADATA_KEY",
    "ZARR_V3_GROUP_METADATA_STORE_KEY",
    "ZARR_V3_NODE_TYPE",
    "ZSTD_CODEC_NAME",
    "BloscCName",
    "BloscCodecMetadata",
    "BloscCodecName",
    "BloscShuffle",
    "BoolDataTypeName",
    "BoolFillValue",
    "BytesCodecMetadata",
    "BytesCodecName",
    "BytesDataTypeName",
    "BytesFillValue",
    "CastOutOfRangeMode",
    "CastRoundingMode",
    "CastValueCodecMetadata",
    "CastValueCodecName",
    "Complex64DataTypeName",
    "Complex64FillValue",
    "Complex128DataTypeName",
    "Complex128FillValue",
    "Crc32cCodecMetadata",
    "Crc32cCodecName",
    "DefaultChunkKeyEncodingMetadata",
    "DefaultChunkKeyEncodingName",
    "DefaultChunkKeyEncodingSeparator",
    "Endianness",
    "FixedLengthUtf32DataTypeName",
    "FixedLengthUtf32FillValue",
    "Float16DataTypeName",
    "Float16FillValue",
    "Float32DataTypeName",
    "Float32FillValue",
    "Float64DataTypeName",
    "Float64FillValue",
    "GzipCodecMetadata",
    "GzipCodecName",
    "Int8DataTypeName",
    "Int8FillValue",
    "Int16DataTypeName",
    "Int16FillValue",
    "Int32DataTypeName",
    "Int32FillValue",
    "Int64DataTypeName",
    "Int64FillValue",
    "JSONValue",
    "JSONWriter",
    "JSONWriterLike",
    "JSONWriterSchema",
    "MetadataValidationError",
    "NumpyDatetime64DataTypeName",
    "NumpyDatetime64FillValue",
    "NumpyTimeUnit",
    "NumpyTimedelta64DataTypeName",
    "NumpyTimedelta64FillValue",
    "ProblemKind",
    "RawBytesDataTypeName",
    "RawBytesFillValue",
    "RectilinearChunkGridMetadata",
    "RectilinearChunkGridName",
    "RegularChunkGridMetadata",
    "RegularChunkGridName",
    "ScaleOffsetCodecMetadata",
    "ScaleOffsetCodecName",
    "ShardingIndexLocation",
    "ShardingIndexedCodecMetadata",
    "ShardingIndexedCodecName",
    "StringDataTypeName",
    "StringFillValue",
    "StructDataTypeName",
    "StructFillValue",
    "TransposeCodecMetadata",
    "TransposeCodecName",
    "Uint8DataTypeName",
    "Uint8FillValue",
    "Uint16DataTypeName",
    "Uint16FillValue",
    "Uint32DataTypeName",
    "Uint32FillValue",
    "Uint64DataTypeName",
    "Uint64FillValue",
    "V2ChunkKeyEncodingMetadata",
    "V2ChunkKeyEncodingName",
    "V2ChunkKeyEncodingSeparator",
    "ValidationProblem",
    "VlenBytesCodecMetadata",
    "VlenBytesCodecName",
    "VlenUtf8CodecMetadata",
    "VlenUtf8CodecName",
    "ZarrV2ArrayDimensionSeparator",
    "ZarrV2ArrayMetadata",
    "ZarrV2ArrayMetadataJSON",
    "ZarrV2ArrayMetadataStoreKey",
    "ZarrV2ArrayMetadataUpdate",
    "ZarrV2ArrayOrder",
    "ZarrV2AttributesStoreKey",
    "ZarrV2CodecMetadata",
    "ZarrV2ConsolidatedMetadata",
    "ZarrV2ConsolidatedMetadataJSON",
    "ZarrV2ConsolidatedMetadataStoreKey",
    "ZarrV2DataTypeMetadata",
    "ZarrV2GroupMetadata",
    "ZarrV2GroupMetadataJSON",
    "ZarrV2GroupMetadataStoreKey",
    "ZarrV2GroupMetadataUpdate",
    "ZarrV2ZArrayJSON",
    "ZarrV2ZAttrsJSON",
    "ZarrV2ZGroupJSON",
    "ZarrV3ArrayMetadata",
    "ZarrV3ArrayMetadataJSON",
    "ZarrV3ArrayMetadataStoreKey",
    "ZarrV3ArrayMetadataUpdate",
    "ZarrV3ConsolidatedMetadata",
    "ZarrV3ConsolidatedMetadataEnvelopeJSON",
    "ZarrV3ConsolidatedMetadataInput",
    "ZarrV3ConsolidatedMetadataJSON",
    "ZarrV3DeclarationJSON",
    "ZarrV3ExtensionField",
    "ZarrV3ExtensionName",
    "ZarrV3GroupMetadata",
    "ZarrV3GroupMetadataJSON",
    "ZarrV3GroupMetadataStoreKey",
    "ZarrV3GroupMetadataUpdate",
    "ZarrV3MandatoryDeclarationJSON",
    "ZarrV3MandatoryNamedConfigJSON",
    "ZarrV3NamedConfigJSON",
    "ZarrV3NodeMetadataInput",
    "ZarrV3NodeType",
    "ZstdCodecMetadata",
    "ZstdCodecName",
    "__version__",
]
