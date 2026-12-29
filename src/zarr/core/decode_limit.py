"""Limit how much memory a decompressor may use, based on the size that a chunk should have.

A few bytes can decompress to gigabytes. The metadata of an array says how large a chunk is, so
the codec pipelines work out how many bytes each bytes-to-bytes codec may return, and attach that
to the `ArraySpec` that they pass to the codec. Codecs that wrap numcodecs then decode with
`decode_with_limit`, which raises before the memory is allocated.

This is a mitigation, and does not make it safe to read untrusted data. The limit is enforced for
the `BZ2`, `Blosc`, `GZip`, `LZ4`, `LZMA`, `Zlib` and `Zstd` codecs of numcodecs, and the Zarr
codecs that wrap them. There is no limit for other codecs. By default there is also no limit where
the decoded size can't be worked out from the metadata:

- data types without a fixed item size,
- Zarr format 2 arrays with a filter whose encoded size is not known, for that filter and everything
  that is decoded before it. It is known for `Base64`, `BitRound`, `Fletcher32`, `PackBits`,
  `Shuffle` and the 32-bit checksums (`Adler32`, `CRC32`, `CRC32C`, `JenkinsLookup3`) from numcodecs,
  and for `AsType`, `Categorize`, `Delta`, `FixedScaleOffset` and `Quantize` if their data types have
  a fixed item size. It has a known bound for the compressors above. It is not known for the filters
  that encode objects (`JSON`, `MsgPack`, `Pickle`, `VLenArray`, `VLenBytes`, `VLenUTF8`), `PCodec`,
  `ZFPY` and third-party filters,
- a compressor after a codec whose encoded size has no known bound, such as one around a whole shard.
  A shard may contain any number of bytes that its index does not refer to, for example if a writer
  appends the new version of an inner chunk and leaves the old one in place.

The config key `codec_pipeline.max_decompressed_nbytes` sets a limit for these cases, and lowers the
limits from the metadata that are larger.
"""

from __future__ import annotations

import bz2
import io
import lzma
import sys
import zlib
from functools import partial
from gzip import GzipFile
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np
from numcodecs import (
    BZ2,
    LZ4,
    LZMA,
    AsType,
    Base64,
    BitRound,
    Blosc,
    Categorize,
    Delta,
    FixedScaleOffset,
    GZip,
    PackBits,
    Quantize,
    Shuffle,
    Zlib,
    Zstd,
)
from numcodecs.checksum32 import Checksum32
from numcodecs.compat import ensure_bytes, ensure_contiguous_ndarray
from numcodecs.fletcher32 import Fletcher32

from zarr.core.common import product
from zarr.core.config import BadConfigError, config
from zarr.core.dtype.common import HasItemSize

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from zarr.abc.numcodec import Numcodec
    from zarr.core.array_spec import ArraySpec

# the codecs that the limit is enforced for
_COMPRESSORS = (BZ2, Blosc, GZip, LZ4, LZMA, Zlib, Zstd)
_BLOSC_HEADER_SIZE = 16
# How much to decode at once if the limit is only an upper bound. It may be far larger than the chunk,
# so don't allocate all of it.
_STEP = 2**24
_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"


class DecodeLimit(NamedTuple):
    """The largest size in bytes that a codec may decode a chunk to."""

    nbytes: int
    # whether a valid chunk has exactly this size
    exact: bool
    # whether this is `codec_pipeline.max_decompressed_nbytes`, and not from the metadata
    configured: bool = False


def chunk_limit(chunk_spec: ArraySpec) -> DecodeLimit | None:
    """The size of a chunk in memory, or None if its data type has no fixed item size."""
    if not isinstance(chunk_spec.dtype, HasItemSize):
        return None
    return DecodeLimit(product(chunk_spec.shape) * chunk_spec.dtype.item_size, exact=True)


def bytes_codec_limits(
    array_bytes_codec: Any, bytes_bytes_codecs: Sequence[Any], chunk_spec: ArraySpec
) -> list[DecodeLimit | None]:
    """The limit on the decoded size for each of `bytes_bytes_codecs`, in the same order.

    Parameters
    ----------
    array_bytes_codec : ArrayBytesCodec
        The codec that encodes the array before `bytes_bytes_codecs`.
    bytes_bytes_codecs : Sequence[BytesBytesCodec]
        The codecs, in the order in which they encode.
    chunk_spec : ArraySpec
        The spec of the chunk that `array_bytes_codec` encodes.

    Returns
    -------
    list[DecodeLimit | None]
        None for a codec whose decoded size is not known.
    """
    # What a codec decodes to is what the codec before it encoded to.
    limits: list[DecodeLimit | None] = []
    limit = chunk_limit(chunk_spec) if bytes_bytes_codecs else None
    for codec in (array_bytes_codec, *bytes_bytes_codecs[:-1]):
        if limit is not None:
            if getattr(codec, "is_fixed_size", False):
                limit = limit._replace(nbytes=codec.compute_encoded_size(limit.nbytes, chunk_spec))
            elif getattr(codec, "_encoded_size_is_bounded", False):
                limit = _compressed_limit(limit)
            else:
                limit = None
        limits.append(limit)
    return limits[: len(bytes_bytes_codecs)]


def _compressed_limit(limit: DecodeLimit) -> DecodeLimit:
    """The limit on the size that data of at most `limit` compresses to."""
    # Compressors add at most a few percent and a header to data that they can't compress. This is
    # far more than that, so that no valid chunk is refused.
    return DecodeLimit(2 * limit.nbytes + 2**16, exact=False)


def v2_codec_limits(filters: Sequence[Numcodec], chunk_spec: ArraySpec) -> list[DecodeLimit | None]:
    """The limit on the decoded size for each of `filters`, and then for the compressor.

    The limits are exact up to the first compressor in `filters`, because a chunk that decodes to any
    other size can't be reshaped to the shape of the chunk. After a filter whose encoded size is not
    known, they are None.
    """
    limits = [chunk_limit(chunk_spec)]
    for codec in filters:
        limit = limits[-1]
        if limit is not None:
            if isinstance(codec, _COMPRESSORS):
                limit = _compressed_limit(limit)
            else:
                nbytes = _filter_encoded_size(codec, limit.nbytes)
                limit = None if nbytes is None else limit._replace(nbytes=nbytes)
        limits.append(limit)
    return limits


def _filter_encoded_size(codec: Numcodec, nbytes: int) -> int | None:
    """The size that a numcodecs filter encodes `nbytes` bytes to, or None if it is not known.

    The result never decreases if `nbytes` increases, so for an upper bound it is an upper bound.
    """
    config: Any = codec
    # Subclasses count too: this reads only the configuration, which a subclass that adds checks
    # (as an application that replaces the registered class may) still has.
    if isinstance(codec, (BitRound, Shuffle)):
        return nbytes
    if isinstance(codec, (Checksum32, Fletcher32)):
        return nbytes + 4
    if isinstance(codec, PackBits):
        # one bit for each byte, after a byte with the number of bits that are not used
        return 1 + _ceil_div(nbytes, 8)
    if isinstance(codec, Base64):
        return 4 * _ceil_div(nbytes, 3)
    if isinstance(codec, (Categorize, Delta, FixedScaleOffset, Quantize)):
        decoded, encoded = config.dtype, config.astype
    elif isinstance(codec, AsType):
        decoded, encoded = config.decode_dtype, config.encode_dtype
    else:
        return None
    # These filters convert each item from one data type to another. That says nothing about the size
    # for objects, for a string type without a length, or if one item becomes several (subarrays).
    if any(d.hasobject or d.itemsize == 0 or d.subdtype is not None for d in (decoded, encoded)):
        return None
    # If `nbytes` is the exact size and not a whole number of items, there are no valid chunks: the
    # filter can't encode such data, and never decodes to that size. If it is an upper bound,
    # rounding up keeps it one.
    return _ceil_div(nbytes, decoded.itemsize) * int(encoded.itemsize)


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def with_decode_limit(chunk_spec: ArraySpec, limit: DecodeLimit | None) -> ArraySpec:
    """A copy of `chunk_spec` that tells a codec to decode to at most `limit`."""
    if limit is None:
        return chunk_spec
    # this runs for every chunk, and copy.copy is several times slower
    new = object.__new__(type(chunk_spec))
    new.__dict__.update(chunk_spec.__dict__, _decode_limit=limit)
    return new


def _apply_configured_limit(limit: DecodeLimit | None) -> DecodeLimit | None:
    """`limit`, or `codec_pipeline.max_decompressed_nbytes` if that is set and smaller."""
    # This runs for every chunk, and config.get is several times slower than a lookup. It is
    # only needed for a key that is spelled with hyphens.
    try:
        nbytes = config.config["codec_pipeline"]["max_decompressed_nbytes"]
    except KeyError:
        nbytes = config.get("codec_pipeline.max_decompressed_nbytes", None)
    if nbytes is None:
        return limit
    if not isinstance(nbytes, int) or isinstance(nbytes, bool) or nbytes <= 0:
        # don't ignore this, as it would leave out a limit that the user asked for
        raise BadConfigError(
            "The config value `codec_pipeline.max_decompressed_nbytes` must be a positive integer "
            f"or None, got {nbytes!r}."
        )
    if limit is not None and limit.nbytes <= nbytes:
        return limit
    # one more than the limit must still be a valid size
    return DecodeLimit(min(nbytes, sys.maxsize - 1), exact=False, configured=True)


def decode_with_limit(codec: Numcodec, data: Any, limit: DecodeLimit | None) -> Any:
    """Decode `data`, or raise ValueError if the result is larger than `limit`.

    If `codec_pipeline.max_decompressed_nbytes` is set and smaller, or `limit` is None, that is the
    limit.

    The limit applies to `BZ2`, `Blosc`, `GZip`, `LZ4`, `LZMA`, `Zlib` and `Zstd` from numcodecs,
    and to subclasses of `Blosc` and `LZ4`. Those two are checked against the size in their header
    and then decoded by the codec itself, so a subclass keeps its own `decode`. The others are
    decoded here instead of by the codec, so a subclass of them, and any other codec, decodes
    without a limit.
    """
    limit = _apply_configured_limit(limit)
    if limit is None:
        return codec.decode(data)
    if isinstance(codec, (Blosc, LZ4)):
        header = ensure_contiguous_ndarray(data).view("u1")[:_BLOSC_HEADER_SIZE].tobytes()
        if isinstance(codec, Blosc) and len(header) < _BLOSC_HEADER_SIZE:
            # numcodecs < 0.18 reads the header past the end of the data, and allocates whatever
            # size it finds there
            raise ValueError(
                f"Not valid Blosc data: {len(header)} bytes are too short for a header"
            )
        # they allocate the size that the header declares, and never write more than that
        declared = header[4:8] if isinstance(codec, Blosc) else header[:4]
        if int.from_bytes(declared, "little", signed=isinstance(codec, LZ4)) > limit.nbytes:
            raise _too_large(codec, limit)
        return codec.decode(data)
    if type(codec) not in (BZ2, GZip, LZMA, Zlib, Zstd):
        return codec.decode(data)
    if type(codec) is GZip:
        # reading one more byte than expected also makes gzip verify the checksum
        remaining = limit.nbytes + 1
        # `read` allocates all that it may return
        step = remaining if limit.exact else _STEP
        parts: list[bytes] = []
        with GzipFile(fileobj=io.BytesIO(ensure_bytes(data)), mode="rb") as f:
            while part := f.read(min(step, remaining)):
                parts.append(part)
                remaining -= len(part)
                if remaining == 0:
                    raise _too_large(codec, limit)
        return b"".join(parts)
    if type(codec) is Zlib:
        return _decode_streams(codec, data, limit, zlib.decompressobj)
    if type(codec) is BZ2:
        return _decode_streams(codec, data, limit, bz2.BZ2Decompressor, OSError)
    if type(codec) is LZMA:
        config: Any = codec
        new = partial(lzma.LZMADecompressor, format=config.format, filters=config.filters)
        return _decode_streams(codec, data, limit, new, lzma.LZMAError)

    header = ensure_contiguous_ndarray(data).view("u1")[:18].tobytes()
    return _decode_zstd(codec, data, header, limit)


def _decode_streams(
    codec: Numcodec,
    data: Any,
    limit: DecodeLimit,
    new_decompressor: Callable[[], Any],
    trailing_error: type[Exception] | None = None,
) -> bytes:
    """Decode like `zlib.decompress`, `bz2.decompress` or `lzma.decompress`, but with a limit.

    `bz2` and `lzma` decode all the streams in the data, up to one that raises `trailing_error`.
    `zlib` decodes the first stream only, for which `trailing_error` is None.
    """
    remaining: Any = memoryview(ensure_contiguous_ndarray(data))
    streams: list[bytes] = []
    # One more byte than expected shows that the result is too large. If it is not, it also makes
    # the decompressor read up to the end of the stream and verify the checksum.
    max_length = limit.nbytes + 1
    while True:
        decompressor = new_decompressor()
        try:
            decoded = decompressor.decompress(remaining, max_length)
        except Exception as e:
            if streams and trailing_error is not None and isinstance(e, trailing_error):
                break  # what follows the last stream is not a stream, and is ignored
            raise
        max_length -= len(decoded)
        if max_length == 0:
            raise _too_large(codec, limit)
        if not decompressor.eof:
            # The data is truncated. All of it was decoded without reaching the limit, so it is
            # safe to let the codec raise its own error.
            return cast("bytes", codec.decode(data))
        streams.append(decoded)
        remaining = decompressor.unused_data
        if trailing_error is None or not remaining:
            break
    return b"".join(streams)


def _decode_zstd(codec: Numcodec, data: Any, header: bytes, limit: DecodeLimit) -> Any:
    size = _zstd_frame_content_size(header)
    if size is not None and size > limit.nbytes:
        raise _too_large(codec, limit)
    out: Any
    if size:
        out = np.empty(size, dtype="u1")
        try:
            return codec.decode(data, out=out)
        except (RuntimeError, ValueError):
            # Either the data is invalid, which raises again below, or `out` is too small because
            # there are more frames after the first one.
            pass

    # There are several frames, or a frame that does not declare its size. Decode to a buffer of at
    # most the size that is allowed, as numcodecs never writes past the end of it.
    #
    # numcodecs has no error types for the different ways in which this fails, only messages. They
    # are the same in numcodecs 0.16.6 and 0.17.1. An error with any other message is raised as it
    # is, so if the messages change, valid data may be refused but the limit still holds.
    nbytes = limit.nbytes if limit.exact else min(limit.nbytes, _STEP)
    while True:
        out = None  # free the previous buffer first
        out = np.empty(nbytes, dtype="u1")
        try:
            codec.decode(data, out=out)
        except (RuntimeError, ValueError) as e:
            message = str(e)
            # The first is for frames that all declare their size, where the sum is larger than
            # `out`. The second is for a frame that does not declare its size.
            if (
                "destination buffer too small" in message
                or "Destination buffer is too small" in message
            ):
                if nbytes == limit.nbytes:
                    raise _too_large(codec, limit) from e
                nbytes = min(4 * nbytes, limit.nbytes)
                continue
            # If a frame does not declare its size, numcodecs also raises if the result is smaller
            # than `out`, which is valid if the limit is not exact.
            if limit.exact or "expected to decompress" not in message:
                raise
        else:
            if size is None and limit.exact and header.startswith(_ZSTD_MAGIC):
                return out
        break
    out = None
    # The result fits in `out`, but may fill only a part of it, and numcodecs does not say how much.
    # So decode again without `out`, which now can't allocate more than the limit.
    return codec.decode(data)


def _zstd_frame_content_size(header: bytes) -> int | None:
    """The decompressed size that the first Zstandard frame declares, see RFC 8878, 3.1.1.1."""
    if len(header) < 6 or not header.startswith(_ZSTD_MAGIC):
        return None
    descriptor = header[4]
    single_segment = bool(descriptor & 0x20)
    start = 5 + (not single_segment) + (0, 1, 2, 4)[descriptor & 0x03]
    length = (int(single_segment), 2, 4, 8)[descriptor >> 6]
    field = header[start : start + length]
    if length == 0 or len(field) < length:
        return None
    return int.from_bytes(field, "little") + (256 if length == 2 else 0)


def _too_large(codec: Numcodec, limit: DecodeLimit) -> ValueError:
    source = (
        "`codec_pipeline.max_decompressed_nbytes` setting"
        if limit.configured
        else "metadata of the array"
    )
    return ValueError(
        f"Refusing to decode a chunk with the {type(codec).__name__} codec, because the result "
        f"is larger than the {limit.nbytes} bytes that the {source} allows."
    )
