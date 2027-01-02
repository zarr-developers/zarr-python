from __future__ import annotations

import asyncio
import json
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from numcodecs.compat import (
    ensure_bytes,
    ensure_contiguous_ndarray,
    ensure_ndarray_like,
    ensure_text,
)

from zarr.abc.codec import ArrayBytesCodec
from zarr.core.config import config
from zarr.core.decode_limit import decode_with_limit, v2_codec_limits
from zarr.core.dtype.npy.structured import check_native_dtype_layout
from zarr.errors import PickleCodecDisabledError
from zarr.registry import get_ndbuffer_class

if TYPE_CHECKING:
    from zarr.abc.numcodec import Numcodec
    from zarr.core.array_spec import ArraySpec
    from zarr.core.buffer import Buffer, NDBuffer
    from zarr.core.decode_limit import DecodeLimit


# The largest chunk to encode on the event loop when there is no compressor or filter to run.
# Encoding one of these only copies it, which up to about this size is quicker than a round trip
# to a worker thread.
_INLINE_ENCODE_MAX_BYTES = 1 << 20  # 1 MiB


def _check_pickle_allowed(codecs: tuple[Numcodec | None, ...]) -> None:
    """
    Raise if any of ``codecs`` is the pickle codec and reading pickled data has not been enabled.

    Unpickling can run arbitrary code, so data from an untrusted store must not be decoded
    with the pickle codec unless the user has explicitly opted in.
    """
    if not any(getattr(codec, "codec_id", None) == "pickle" for codec in codecs):
        return
    # Compare with ``True`` rather than testing truthiness: donfig keeps an environment
    # variable it cannot parse as a Python literal (e.g. ``false``) as a non-empty string.
    if config.get("array.allow_unsafe_pickle_decode") is not True:
        raise PickleCodecDisabledError(
            "Refusing to decode data with the 'pickle' codec, because unpickling data "
            "from an untrusted source can execute arbitrary code. If you trust this data, "
            "enable the pickle codec with zarr.config.set({'array.allow_unsafe_pickle_decode': True}) "
            "or set the environment variable ZARR_ARRAY__ALLOW_UNSAFE_PICKLE_DECODE=True. numcodecs has "
            "its own opt-in, which must be enabled as well: set "
            "numcodecs.pickles.ALLOW_UNSAFE_PICKLE_DECODE = True, or set the environment "
            "variable NUMCODECS_ALLOW_UNSAFE_PICKLE_DECODE=1 before importing numcodecs."
        )


def _decode_numcodec(codec: Numcodec, data: Any, limit: DecodeLimit | None) -> Any:
    """
    Decode ``data`` with ``codec`` to at most ``limit``, after a check of the data type that
    ``data`` names.

    The ``json2`` and ``msgpack2`` codecs store a list that ends with a data type and a shape, and
    create an array from those without a check. Parse ``data`` the way the codec does, and raise a
    ``ValueError`` if the data type is too large. ``data`` that cannot be parsed raises the error
    of the parser or of NumPy, as it does in the codec.
    """
    codec_id = getattr(codec, "codec_id", None)
    if codec_id == "json2":
        codec_config = codec.get_config()
        text = ensure_text(data, codec_config["encoding"])
        items = json.JSONDecoder(strict=codec_config["strict"]).decode(text)
        check_native_dtype_layout(np.dtype(items[-2]))
    elif codec_id == "msgpack2":
        # An optional dependency of numcodecs, which is installed if this codec exists.
        import msgpack

        items = msgpack.unpackb(ensure_contiguous_ndarray(data), raw=codec.get_config()["raw"])
        check_native_dtype_layout(np.dtype(items[-2]))
    return decode_with_limit(codec, data, limit)


@dataclass(frozen=True)
class V2Codec(ArrayBytesCodec):
    filters: tuple[Numcodec, ...] | None
    compressor: Numcodec | None

    is_fixed_size = False

    def _decode_sync(
        self,
        chunk_bytes: Buffer,
        chunk_spec: ArraySpec,
    ) -> NDBuffer:
        _check_pickle_allowed((self.compressor, *(self.filters or ())))
        cdata = chunk_bytes.as_array_like()
        filters = self.filters or ()
        *filter_limits, compressor_limit = v2_codec_limits(filters, chunk_spec)
        # decompress
        if self.compressor:
            chunk = _decode_numcodec(self.compressor, cdata, compressor_limit)
        else:
            chunk = cdata

        # apply filters, which may include compressors
        for f, limit in zip(reversed(filters), reversed(filter_limits), strict=True):
            chunk = _decode_numcodec(f, chunk, limit)

        # view as numpy array with correct dtype
        chunk = ensure_ndarray_like(chunk)
        # special case object dtype, because incorrect handling can lead to
        # segfaults and other bad things happening
        if chunk_spec.dtype.dtype_cls is not np.dtypes.ObjectDType:
            try:
                chunk = chunk.view(chunk_spec.dtype.to_native_dtype())
            except TypeError:
                # this will happen if the dtype of the chunk
                # does not match the dtype of the array spec i.g. if
                # the dtype of the chunk_spec is a string dtype, but the chunk
                # is an object array. In this case, we need to convert the object
                # array to the correct dtype.

                # Never let NumPy convert a date or time to a string: NumPy < 2.4.5 writes past
                # the end of the output when it converts timedelta64 to a short string. zarr
                # cannot write such a chunk, so this is a malformed or malicious array.
                if chunk.dtype.kind in "mM":
                    raise ValueError(
                        f"The filters decoded a chunk to data type {chunk.dtype}, which does not "
                        f"match the data type {chunk_spec.dtype.to_native_dtype()} of the array."
                    ) from None
                chunk = np.array(chunk).astype(chunk_spec.dtype.to_native_dtype())

        elif chunk.dtype != object:
            # If we end up here, someone must have hacked around with the filters.
            # We cannot deal with object arrays unless there is an object
            # codec in the filter chain, i.e., a filter that converts from object
            # array to something else during encoding, and converts back to object
            # array during decoding.
            raise RuntimeError("cannot read object array without object codec")

        # ensure correct chunk shape
        chunk = chunk.reshape(-1, order="A")
        chunk = chunk.reshape(chunk_spec.shape, order=chunk_spec.order)

        return get_ndbuffer_class().from_ndarray_like(chunk)

    def _encode_sync(
        self,
        chunk_array: NDBuffer,
        chunk_spec: ArraySpec,
    ) -> Buffer | None:
        chunk = chunk_array.as_ndarray_like()

        # ensure contiguous and correct order
        chunk = chunk.astype(chunk_spec.dtype.to_native_dtype(), order=chunk_spec.order, copy=False)

        # apply filters
        if self.filters:
            for f in self.filters:
                chunk = f.encode(chunk)
        # check object encoding
        if ensure_ndarray_like(chunk).dtype == object:
            raise RuntimeError("cannot write object array without object codec")

        # compress
        if self.compressor:
            cdata = self.compressor.encode(chunk)
        else:
            cdata = chunk
        cdata = ensure_bytes(cdata)
        return chunk_spec.prototype.buffer.from_bytes(cdata)

    async def _decode_single(
        self,
        chunk_bytes: Buffer,
        chunk_spec: ArraySpec,
    ) -> NDBuffer:
        if self.compressor is None and not self.filters:
            # Nothing to run: the stored bytes are only viewed as an array.
            return self._decode_sync(chunk_bytes, chunk_spec)
        return await asyncio.to_thread(self._decode_sync, chunk_bytes, chunk_spec)

    async def _encode_single(
        self,
        chunk_array: NDBuffer,
        chunk_spec: ArraySpec,
    ) -> Buffer | None:
        nbytes = math.prod(chunk_array.shape) * chunk_array.dtype.itemsize
        if self.compressor is None and not self.filters and nbytes <= _INLINE_ENCODE_MAX_BYTES:
            return self._encode_sync(chunk_array, chunk_spec)
        return await asyncio.to_thread(self._encode_sync, chunk_array, chunk_spec)

    def compute_encoded_size(self, _input_byte_length: int, _chunk_spec: ArraySpec) -> int:
        raise NotImplementedError
