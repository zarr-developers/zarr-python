"""
This module provides compatibility for [numcodecs][] in Zarr version 3.

These codecs were previously defined in [numcodecs][], and have now been moved to `zarr`.

```python
import numpy as np
import zarr
import zarr.codecs.numcodecs as numcodecs

store = zarr.storage.MemoryStore()
array = zarr.create_array(
    store=store,
    shape=(1024, 1024),
    chunks=(64, 64),
    dtype="uint32",
    filters=[numcodecs.Delta(dtype="uint32")],
    compressors=[numcodecs.BZ2(level=5)],
    overwrite=True
)
array[:] = np.arange(np.prod(array.shape), dtype=array.dtype).reshape(*array.shape)
```

!!! note
    Please note that the codecs in [zarr.codecs.numcodecs][] are not part of the Zarr version
    3 specification. Using these codecs might cause interoperability issues with other Zarr
    implementations.
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any, ClassVar, Self

import numpy as np

from zarr.abc.codec import ArrayArrayCodec, ArrayBytesCodec, BytesBytesCodec
from zarr.abc.metadata import Metadata
from zarr.core.array_spec import ArrayConfig, ArraySpec
from zarr.core.buffer import default_buffer_prototype
from zarr.core.buffer.cpu import as_numpy_array_wrapper
from zarr.core.common import JSON, parse_named_configuration, product
from zarr.core.decode_limit import decode_with_limit
from zarr.dtype import UInt8, ZDType, parse_dtype
from zarr.registry import get_numcodec

if TYPE_CHECKING:
    from zarr.abc.numcodec import Numcodec
    from zarr.core.buffer import Buffer, NDBuffer
    from zarr.core.metadata.v3 import ChunkGridMetadata

CODEC_PREFIX = "numcodecs."


def _expect_name_prefix(codec_name: str) -> str:
    if not codec_name.startswith(CODEC_PREFIX):
        raise ValueError(
            f"Expected name to start with '{CODEC_PREFIX}'. Got {codec_name} instead."
        )  # pragma: no cover
    return codec_name.removeprefix(CODEC_PREFIX)


def _parse_codec_configuration(data: dict[str, JSON]) -> dict[str, JSON]:
    parsed_name, parsed_configuration = parse_named_configuration(data)
    if not parsed_name.startswith(CODEC_PREFIX):
        raise ValueError(
            f"Expected name to start with '{CODEC_PREFIX}'. Got {parsed_name} instead."
        )  # pragma: no cover
    id = _expect_name_prefix(parsed_name)
    return {"id": id, **parsed_configuration}


@dataclass(frozen=True)
class _NumcodecsCodec(Metadata):
    codec_name: str
    codec_config: dict[str, JSON]

    def __init_subclass__(cls, *, codec_name: str | None = None, **kwargs: Any) -> None:
        """To be used only when creating the actual public-facing codec class."""
        super().__init_subclass__(**kwargs)
        if codec_name is not None:
            namespace = codec_name

            cls_name = f"{CODEC_PREFIX}{namespace}.{cls.__name__}"
            cls.codec_name = f"{CODEC_PREFIX}{namespace}"
            cls.__doc__ = f"""
            See [{cls_name}][] for more details and parameters.
            """

    def __init__(self, **codec_config: JSON) -> None:
        if not self.codec_name:
            raise ValueError(
                "The codec name needs to be supplied through the `codec_name` attribute."
            )  # pragma: no cover
        unprefixed_codec_name = _expect_name_prefix(self.codec_name)

        if "id" not in codec_config:
            codec_config = {"id": unprefixed_codec_name, **codec_config}
        elif codec_config["id"] != unprefixed_codec_name:
            raise ValueError(
                f"Codec id does not match {unprefixed_codec_name}. Got: {codec_config['id']}."
            )  # pragma: no cover

        object.__setattr__(self, "codec_config", codec_config)

    @cached_property
    def _codec(self) -> Numcodec:
        return get_numcodec(self.codec_config)  # type: ignore[arg-type]

    @classmethod
    def from_dict(cls, data: dict[str, JSON]) -> Self:
        codec_config = _parse_codec_configuration(data)
        return cls(**codec_config)

    def to_dict(self) -> dict[str, JSON]:
        codec_config = self.codec_config.copy()
        codec_config.pop("id", None)
        return {
            "name": self.codec_name,
            "configuration": codec_config,
        }

    def compute_encoded_size(self, input_byte_length: int, chunk_spec: ArraySpec) -> int:
        raise NotImplementedError  # pragma: no cover

    # Override __repr__ because dynamically constructed classes don't seem to work otherwise
    def __repr__(self) -> str:
        codec_config = self.codec_config.copy()
        codec_config.pop("id", None)
        return f"{self.__class__.__name__}(codec_name={self.codec_name!r}, codec_config={codec_config!r})"


def _dtype_mismatch(out: np.ndarray[Any, Any], dtype: np.dtype[Any], codec_name: str) -> ValueError:
    return ValueError(
        f"The {codec_name!r} codec decoded a chunk to data type {out.dtype}, which does not "
        f"match the expected data type {dtype}."
    )


def _with_byte_order_of(data: np.ndarray[Any, Any], dtype: np.dtype[Any]) -> np.ndarray[Any, Any]:
    """Return `data` with its values unchanged, stored in the byte order of `dtype`."""
    return data.astype(data.dtype.newbyteorder(dtype.byteorder), copy=False)


# The two functions below return the output of a numcodecs decoder with the shape and data type of
# `chunk_spec`, or raise ValueError. Never leave a difference in data type to NumPy to convert when
# the chunk is copied: that can change the values, and NumPy < 2.4.5 writes past the end of the
# output when it converts timedelta64 to a short string.
#
# Both accept any data type that casts as "equiv", which allows only a difference in byte order.
# That is safe to convert, and occurs because Zarr V3 metadata has no byte order: an array can be
# reopened with another one than the codec uses.


def _filter_output_as_chunk(
    out: np.ndarray[Any, Any], chunk_spec: ArraySpec, codec_name: str
) -> np.ndarray[Any, Any]:
    """
    Return the output of a filter as a chunk.

    The configuration of a filter names a data type of its own, and the encoder views the chunk as
    that data type. If the items have the same size, view the output as the data type of the chunk
    to undo it.
    """
    dtype = chunk_spec.dtype.to_native_dtype()
    if not np.can_cast(out.dtype, dtype, casting="equiv"):
        # the bytes of an array of objects or variable-length strings are references to memory
        is_reference = any(d.hasobject or d.kind == "T" for d in (out.dtype, dtype))
        if is_reference or out.dtype.itemsize != dtype.itemsize:
            raise _dtype_mismatch(out, dtype, codec_name)
        out = _with_byte_order_of(out, dtype).view(dtype)
    return out.reshape(chunk_spec.shape)


def _serializer_output_as_chunk(
    out: np.ndarray[Any, Any], chunk_spec: ArraySpec, codec_name: str
) -> np.ndarray[Any, Any]:
    """
    Return the output of a serializer (PCodec, ZFPY) as a chunk.

    An encoded chunk stores its own data type. That is the data type of the chunk, except that a
    signed integer of the same size stands in for:

    - datetime64 and timedelta64, which numcodecs passes to the serializer as int64.
    - float16, float32 and float64, because the `numcodecs.bitround` filter returns the bits of
      the rounded floats as integers. Whether that filter comes before the serializer is not
      known here, so this is accepted for every array of floats.

    Undo only those. Any other data type means that the chunk was not encoded for this array.
    """
    dtype = chunk_spec.dtype.to_native_dtype()
    if not np.can_cast(out.dtype, dtype, casting="equiv"):
        stored_as_int = dtype.kind in "mM" or dtype in (np.float16, np.float32, np.float64)
        if not stored_as_int or out.dtype != np.dtype(f"i{dtype.itemsize}"):
            raise _dtype_mismatch(out, dtype, codec_name)
        out = out.view(dtype)
    return out.reshape(chunk_spec.shape)


class _NumcodecsBytesBytesCodec(_NumcodecsCodec, BytesBytesCodec):
    _encoded_size_is_bounded: ClassVar[bool] = True

    def __init__(self, **codec_config: JSON) -> None:
        super().__init__(**codec_config)

    def _decode_sync(self, chunk_data: Buffer, chunk_spec: ArraySpec) -> Buffer:
        return as_numpy_array_wrapper(
            lambda data: decode_with_limit(self._codec, data, chunk_spec._decode_limit),
            chunk_data,
            chunk_spec.prototype,
        )

    def _encode_sync(self, chunk_data: Buffer, chunk_spec: ArraySpec) -> Buffer:
        encoded = self._codec.encode(chunk_data.as_array_like())
        if isinstance(encoded, np.ndarray):  # Required for checksum codecs
            return chunk_spec.prototype.buffer.from_bytes(encoded.tobytes())
        return chunk_spec.prototype.buffer.from_bytes(encoded)

    async def _decode_single(self, chunk_data: Buffer, chunk_spec: ArraySpec) -> Buffer:
        return await asyncio.to_thread(self._decode_sync, chunk_data, chunk_spec)

    async def _encode_single(self, chunk_data: Buffer, chunk_spec: ArraySpec) -> Buffer:
        return await asyncio.to_thread(self._encode_sync, chunk_data, chunk_spec)


class _NumcodecsArrayArrayCodec(_NumcodecsCodec, ArrayArrayCodec):
    # The attributes of the numcodecs codec with the data types it encodes from and decodes from
    _encode_from: ClassVar[str] = "dtype"
    _decode_from: ClassVar[str] = "astype"

    def __init__(self, **codec_config: JSON) -> None:
        super().__init__(**codec_config)

    def validate(
        self, *, shape: tuple[int, ...], dtype: ZDType[Any, Any], chunk_grid: ChunkGridMetadata
    ) -> None:
        # Build the numcodecs codec, which is otherwise done when the first chunk is encoded or
        # decoded, so that a configuration that `get_numcodec` refuses for security reasons is
        # refused when an array is created or opened. The filters in a shard are validated before
        # they are evolved, so fill in a data type that is missing from the configuration.
        spec = ArraySpec(
            shape=shape,
            dtype=dtype,
            fill_value=dtype.default_scalar(),
            config=ArrayConfig.from_dict({}),
            prototype=default_buffer_prototype(),
        )
        self.evolve_from_array_spec(spec)._codec  # noqa: B018

    def _codec_input(self, chunk_data: NDBuffer, dtype_attribute: str) -> np.ndarray[Any, Any]:
        # numcodecs codecs flatten with order="A", so an F-contiguous chunk
        # would be encoded in transposed element order (gh-3558)
        chunk_ndarray = np.ascontiguousarray(chunk_data.as_ndarray_like())
        # Most filters view the chunk as the data type in their configuration, which gives wrong
        # values if the byte order differs. The others need the native byte order.
        dtype = getattr(self._codec, dtype_attribute, np.dtype(np.int64))
        return _with_byte_order_of(chunk_ndarray, dtype)

    def _decode_sync(self, chunk_data: NDBuffer, chunk_spec: ArraySpec) -> NDBuffer:
        out = self._codec.decode(self._codec_input(chunk_data, self._decode_from))
        return chunk_spec.prototype.nd_buffer.from_ndarray_like(
            _filter_output_as_chunk(out, chunk_spec, self.codec_name)
        )

    def _encode_sync(self, chunk_data: NDBuffer, chunk_spec: ArraySpec) -> NDBuffer:
        out = self._codec.encode(self._codec_input(chunk_data, self._encode_from))
        # numcodecs filters return a flattened array; reshape it to the
        # output shape so downstream codecs receive the chunk shape that
        # resolve_metadata promised them (gh-4553)
        return chunk_spec.prototype.nd_buffer.from_ndarray_like(
            out.reshape(self.resolve_metadata(chunk_spec).shape)
        )

    async def _encode_single(self, chunk_data: NDBuffer, chunk_spec: ArraySpec) -> NDBuffer:
        return await asyncio.to_thread(self._encode_sync, chunk_data, chunk_spec)

    async def _decode_single(self, chunk_data: NDBuffer, chunk_spec: ArraySpec) -> NDBuffer:
        return await asyncio.to_thread(self._decode_sync, chunk_data, chunk_spec)


class _NumcodecsArrayBytesCodec(_NumcodecsCodec, ArrayBytesCodec):
    def __init__(self, **codec_config: JSON) -> None:
        super().__init__(**codec_config)

    def _decode_sync(self, chunk_data: Buffer, chunk_spec: ArraySpec) -> NDBuffer:
        chunk_bytes = chunk_data.to_bytes()
        out = self._codec.decode(chunk_bytes)
        return chunk_spec.prototype.nd_buffer.from_ndarray_like(
            _serializer_output_as_chunk(out, chunk_spec, self.codec_name)
        )

    def _encode_sync(self, chunk_data: NDBuffer, chunk_spec: ArraySpec) -> Buffer:
        # numcodecs codecs flatten with order="A", so an F-contiguous chunk
        # would be encoded in transposed element order (gh-3558)
        chunk_ndarray = np.ascontiguousarray(chunk_data.as_ndarray_like())
        out = self._codec.encode(chunk_ndarray)
        return chunk_spec.prototype.buffer.from_bytes(out)

    async def _encode_single(self, chunk_data: NDBuffer, chunk_spec: ArraySpec) -> Buffer:
        return await asyncio.to_thread(self._encode_sync, chunk_data, chunk_spec)

    async def _decode_single(self, chunk_data: Buffer, chunk_spec: ArraySpec) -> NDBuffer:
        return await asyncio.to_thread(self._decode_sync, chunk_data, chunk_spec)


# bytes-to-bytes codecs
class Blosc(_NumcodecsBytesBytesCodec, codec_name="blosc"):
    pass


class LZ4(_NumcodecsBytesBytesCodec, codec_name="lz4"):
    pass


class Zstd(_NumcodecsBytesBytesCodec, codec_name="zstd"):
    pass


class Zlib(_NumcodecsBytesBytesCodec, codec_name="zlib"):
    pass


class GZip(_NumcodecsBytesBytesCodec, codec_name="gzip"):
    pass


class BZ2(_NumcodecsBytesBytesCodec, codec_name="bz2"):
    pass


class LZMA(_NumcodecsBytesBytesCodec, codec_name="lzma"):
    pass


class Shuffle(_NumcodecsBytesBytesCodec, codec_name="shuffle"):
    def evolve_from_array_spec(self, array_spec: ArraySpec) -> Shuffle:
        if self.codec_config.get("elementsize") is None:
            dtype = array_spec.dtype.to_native_dtype()
            return Shuffle(**{**self.codec_config, "elementsize": dtype.itemsize})
        return self  # pragma: no cover


# array-to-array codecs ("filters")
class Delta(_NumcodecsArrayArrayCodec, codec_name="delta"):
    def resolve_metadata(self, chunk_spec: ArraySpec) -> ArraySpec:
        if astype := self.codec_config.get("astype"):
            dtype = parse_dtype(np.dtype(astype), zarr_format=3)  # type: ignore[call-overload]
            return replace(chunk_spec, dtype=dtype)
        return chunk_spec


class BitRound(_NumcodecsArrayArrayCodec, codec_name="bitround"):
    pass


class FixedScaleOffset(_NumcodecsArrayArrayCodec, codec_name="fixedscaleoffset"):
    def resolve_metadata(self, chunk_spec: ArraySpec) -> ArraySpec:
        if astype := self.codec_config.get("astype"):
            dtype = parse_dtype(np.dtype(astype), zarr_format=3)  # type: ignore[call-overload]
            return replace(chunk_spec, dtype=dtype)
        return chunk_spec

    def evolve_from_array_spec(self, array_spec: ArraySpec) -> FixedScaleOffset:
        if self.codec_config.get("dtype") is None:
            dtype = array_spec.dtype.to_native_dtype()
            return FixedScaleOffset(**{**self.codec_config, "dtype": str(dtype)})
        return self


class Quantize(_NumcodecsArrayArrayCodec, codec_name="quantize"):
    def __init__(self, **codec_config: JSON) -> None:
        super().__init__(**codec_config)

    def evolve_from_array_spec(self, array_spec: ArraySpec) -> Quantize:
        if self.codec_config.get("dtype") is None:
            dtype = array_spec.dtype.to_native_dtype()
            return Quantize(**{**self.codec_config, "dtype": str(dtype)})
        return self


class PackBits(_NumcodecsArrayArrayCodec, codec_name="packbits"):
    def resolve_metadata(self, chunk_spec: ArraySpec) -> ArraySpec:
        return replace(
            chunk_spec,
            shape=(1 + math.ceil(product(chunk_spec.shape) / 8),),
            dtype=UInt8(),
        )

    # todo: remove this type: ignore when this class can be defined w.r.t.
    # a single zarr dtype API
    def validate(self, *, dtype: ZDType[Any, Any], **_kwargs: Any) -> None:
        # this is bugged and will fail
        _dtype = dtype.to_native_dtype()
        if _dtype != np.dtype("bool"):
            raise ValueError(f"Packbits filter requires bool dtype. Got {dtype}.")


class AsType(_NumcodecsArrayArrayCodec, codec_name="astype"):
    _encode_from = "decode_dtype"
    _decode_from = "encode_dtype"

    def resolve_metadata(self, chunk_spec: ArraySpec) -> ArraySpec:
        dtype = parse_dtype(np.dtype(self.codec_config["encode_dtype"]), zarr_format=3)  # type: ignore[arg-type]
        return replace(chunk_spec, dtype=dtype)

    def evolve_from_array_spec(self, array_spec: ArraySpec) -> AsType:
        if self.codec_config.get("decode_dtype") is None:
            # TODO: remove these coverage exemptions the correct way, i.e. with tests
            dtype = array_spec.dtype.to_native_dtype()  # pragma: no cover
            return AsType(**{**self.codec_config, "decode_dtype": str(dtype)})  # pragma: no cover
        return self


# bytes-to-bytes checksum codecs
class _NumcodecsChecksumCodec(_NumcodecsBytesBytesCodec):
    is_fixed_size = True

    def compute_encoded_size(self, input_byte_length: int, chunk_spec: ArraySpec) -> int:
        return input_byte_length + 4  # pragma: no cover


class CRC32(_NumcodecsChecksumCodec, codec_name="crc32"):
    pass


class CRC32C(_NumcodecsChecksumCodec, codec_name="crc32c"):
    pass


class Adler32(_NumcodecsChecksumCodec, codec_name="adler32"):
    pass


class Fletcher32(_NumcodecsChecksumCodec, codec_name="fletcher32"):
    pass


class JenkinsLookup3(_NumcodecsChecksumCodec, codec_name="jenkins_lookup3"):
    pass


# array-to-bytes codecs
class PCodec(_NumcodecsArrayBytesCodec, codec_name="pcodec"):
    pass


class ZFPY(_NumcodecsArrayBytesCodec, codec_name="zfpy"):
    pass
