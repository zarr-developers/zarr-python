"""Tests that a chunk can't decompress to more than its metadata allows, see GHSA-879f."""

from __future__ import annotations

import functools
import itertools
import lzma
import tracemalloc
import warnings
import zlib
from typing import TYPE_CHECKING, Any

import numcodecs
import numpy as np
import pytest

import zarr
from zarr.codecs import (
    BloscCodec,
    BytesCodec,
    Crc32cCodec,
    GzipCodec,
    ShardingCodec,
    VLenUTF8Codec,
    ZstdCodec,
)
from zarr.codecs import numcodecs as znumcodecs
from zarr.core.array_spec import ArrayConfig, ArraySpec
from zarr.core.buffer import default_buffer_prototype
from zarr.core.config import BadConfigError
from zarr.core.decode_limit import (
    DecodeLimit,
    _filter_encoded_size,
    _zstd_frame_content_size,
    bytes_codec_limits,
    decode_with_limit,
    v2_codec_limits,
)
from zarr.core.dtype import Int32, VariableLengthUTF8, ZDType

if TYPE_CHECKING:
    from collections.abc import Iterator

    from zarr.abc.codec import BytesBytesCodec
    from zarr.core.common import ZarrFormat

pytestmark = [
    pytest.mark.filterwarnings("ignore::zarr.errors.ZarrUserWarning"),
    pytest.mark.filterwarnings("ignore::zarr.errors.UnstableSpecificationWarning"),
]

BOMB_SIZE = 64 * 2**20
CODECS: dict[str, Any] = {
    "blosc": numcodecs.Blosc(),
    "bz2": numcodecs.BZ2(1),
    "gzip": numcodecs.GZip(1),
    "lz4": numcodecs.LZ4(),
    "lzma": numcodecs.LZMA(preset=0),
    "zlib": numcodecs.Zlib(1),
    "zstd": numcodecs.Zstd(),
}
V3_CODECS: dict[str, BytesBytesCodec] = {
    "blosc": BloscCodec(),
    "gzip": GzipCodec(level=1),
    "zstd": ZstdCodec(),
    "numcodecs.blosc": znumcodecs.Blosc(),
    "numcodecs.bz2": znumcodecs.BZ2(level=1),
    "numcodecs.gzip": znumcodecs.GZip(level=1),
    "numcodecs.lz4": znumcodecs.LZ4(),
    "numcodecs.lzma": znumcodecs.LZMA(preset=0),
    "numcodecs.zlib": znumcodecs.Zlib(level=1),
    "numcodecs.zstd": znumcodecs.Zstd(),
}
LZMA_FILTERS = [{"id": lzma.FILTER_DELTA, "dist": 4}, {"id": lzma.FILTER_LZMA2, "preset": 1}]
# codecs whose data may consist of several streams, one after the other
STREAM_CODECS: dict[str, Any] = {
    "bz2": CODECS["bz2"],
    "lzma": CODECS["lzma"],
    "lzma-alone": numcodecs.LZMA(format=lzma.FORMAT_ALONE, preset=0),
    "lzma-raw": numcodecs.LZMA(format=lzma.FORMAT_RAW, filters=LZMA_FILTERS),
    "zlib": CODECS["zlib"],
}


@pytest.fixture(
    params=[
        "zarr.core.codec_pipeline.BatchedCodecPipeline",
        "zarr.core.codec_pipeline.FusedCodecPipeline",
    ]
)
def pipeline(request: pytest.FixtureRequest) -> Iterator[None]:
    with zarr.config.set({"codec_pipeline.path": request.param}):
        yield


@functools.cache
def _bomb(name: str) -> bytes:
    return bytes(CODECS[name.removeprefix("numcodecs.")].encode(np.zeros(BOMB_SIZE, dtype="u1")))


def _zstd_frame(*blocks: tuple[int, int, bytes]) -> bytes:
    """A Zstandard frame that does not declare its size. A block is (type, size, content), where
    type 0 stores its content and type 1 repeats one byte."""
    frame = b"\x28\xb5\x2f\xfd" + bytes([0x00, 0x58])
    for i, (kind, size, content) in enumerate(blocks):
        last = i == len(blocks) - 1
        frame += (last | kind << 1 | size << 3).to_bytes(3, "little") + content
    return frame


def _undeclared_bomb() -> bytes:
    return _zstd_frame(*[(1, 2**17, b"\0")] * (BOMB_SIZE // 2**17))


def _outcome(codec: Any, chunk: Any, limit: DecodeLimit | None) -> object:
    """The decoded chunk, or the type of the error."""
    try:
        return bytes(decode_with_limit(codec, chunk, limit))
    except (RuntimeError, ValueError, EOFError, OSError, lzma.LZMAError, zlib.error) as e:
        return type(e)


def _read_replaced(
    array: zarr.Array[Any], key: str, chunk: bytes, match: str = "Refusing to decode a chunk"
) -> int:
    """Read `array` after replacing the chunk at `key`, and return the peak memory use."""
    store: Any = array.store
    assert key in store._store_dict
    store._store_dict[key] = default_buffer_prototype().buffer.from_bytes(chunk)
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match=match):
            array[:]
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.usefixtures("pipeline")
@pytest.mark.parametrize("name", list(V3_CODECS))
@pytest.mark.parametrize("checksum", [False, True])
def test_v3_bomb(name: str, checksum: bool) -> None:
    compressors = (Crc32cCodec(), V3_CODECS[name]) if checksum else (V3_CODECS[name],)
    array = zarr.create_array(
        {}, shape=(256,), chunks=(256,), dtype="i4", compressors=compressors, fill_value=1
    )
    array[:] = np.arange(256)
    np.testing.assert_array_equal(array[:], np.arange(256))
    assert _read_replaced(array, "c/0", _bomb(name)) < BOMB_SIZE / 8


@pytest.mark.usefixtures("pipeline")
@pytest.mark.parametrize("name", list(CODECS))
def test_v2_bomb(name: str) -> None:
    array = zarr.create_array(
        {}, shape=(256,), chunks=(256,), dtype="i4", compressors=CODECS[name], zarr_format=2
    )
    array[:] = np.arange(256)
    np.testing.assert_array_equal(array[:], np.arange(256))
    assert _read_replaced(array, "0", _bomb(name)) < BOMB_SIZE / 8


@pytest.mark.usefixtures("pipeline")
@pytest.mark.parametrize("name", list(V3_CODECS))
def test_stacked_bomb(name: str) -> None:
    """Test that a second compressor does not avoid the limit."""
    array = zarr.create_array(
        {}, shape=(256,), chunks=(256,), dtype="i4", compressors=(ZstdCodec(), V3_CODECS[name])
    )
    array[:] = np.arange(256)
    assert _read_replaced(array, "c/0", _bomb(name)) < BOMB_SIZE / 8


@pytest.mark.usefixtures("pipeline")
def test_inner_chunk_bomb() -> None:
    """Test that the limit applies to the chunks in a shard."""
    codec = ShardingCodec(chunk_shape=(256,), codecs=[BytesCodec(), ZstdCodec()])
    array = zarr.create_array(
        {}, shape=(256,), chunks=(256,), dtype="i4", serializer=codec, compressors=None
    )
    array[:] = np.arange(256)
    bomb = _bomb("zstd")
    index = np.array([0, len(bomb)], dtype="<u8").tobytes()
    shard = bomb + bytes(numcodecs.CRC32C(location="end").encode(np.frombuffer(index, "u1")))
    assert _read_replaced(array, "c/0", shard) < BOMB_SIZE / 8


@pytest.mark.usefixtures("pipeline")
def test_compressed_shard_has_no_limit() -> None:
    """Test that a compressed shard is read if it contains many bytes that are not used, which the
    specification of the sharding codec allows."""
    codec = ShardingCodec(chunk_shape=(256,), codecs=[BytesCodec()])
    array = zarr.create_array(
        {}, shape=(256,), chunks=(256,), dtype="u1", serializer=codec, compressors=GzipCodec()
    )
    data = np.arange(256, dtype="u1")
    array[:] = data
    unused = bytes(2**20)
    index = np.array([len(unused), 256], dtype="<u8").view("u1")
    shard = unused + data.tobytes() + bytes(numcodecs.CRC32C(location="end").encode(index))
    store: Any = array.store
    store._store_dict["c/0"] = default_buffer_prototype().buffer.from_bytes(
        bytes(CODECS["gzip"].encode(shard))
    )
    np.testing.assert_array_equal(array[:], data)


@pytest.mark.usefixtures("pipeline")
@pytest.mark.parametrize("n", [1, 7, 5000])
@pytest.mark.parametrize("first", list(V3_CODECS))
@pytest.mark.parametrize("second", list(V3_CODECS))
def test_incompressible_data(first: str, second: str, n: int) -> None:
    """Test that valid chunks are read if compression makes them larger."""
    data = np.random.default_rng(0).integers(0, 256, n, dtype="u1")
    compressors = (Crc32cCodec(), V3_CODECS[first], V3_CODECS[second], Crc32cCodec())
    array = zarr.create_array({}, shape=(n,), chunks=(n,), dtype="u1", compressors=compressors)
    array[:] = data
    np.testing.assert_array_equal(array[:], data)


@pytest.mark.usefixtures("pipeline")
@pytest.mark.parametrize("zarr_format", [2, 3])
def test_variable_length_has_no_limit(zarr_format: ZarrFormat) -> None:
    data = np.array(["a" * 10_000, "b"], dtype=object)
    array = zarr.create_array({}, shape=(2,), chunks=(2,), dtype=str, zarr_format=zarr_format)
    array[:] = data
    np.testing.assert_array_equal(np.asarray(array[:], dtype=object), data)


NUMBER_DTYPES = ("|b1", "|u1", ">i2", "<i8", ">f4", "<c16")
FLOAT_DTYPES = ("<f2", ">f4", "<f8")
# the data type of the data, and a filter to encode it with
SIZED_FILTERS: list[tuple[str, Any]] = [
    *((d, numcodecs.Delta(d, e)) for d, e in itertools.product(NUMBER_DTYPES, repeat=2)),
    *((d, numcodecs.AsType(e, d)) for d, e in itertools.product(NUMBER_DTYPES, repeat=2)),
    *(
        (d, numcodecs.FixedScaleOffset(0, 2, d, e))
        for d, e in itertools.product(NUMBER_DTYPES, repeat=2)
    ),
    *((d, numcodecs.Quantize(1, d, e)) for d, e in itertools.product(FLOAT_DTYPES, repeat=2)),
    *((d, numcodecs.BitRound(3)) for d in ("<f2", "<f4", "<f8")),
    *((d, numcodecs.Shuffle(n)) for d in (*NUMBER_DTYPES, "<U3", "<M8[s]") for n in (0, 1, 2, 4)),
    # the filter views the data as another data type than it has
    ("<i4", numcodecs.Delta("<i2", "<i8")),
    ("<i2", numcodecs.AsType("|i1", "<i4")),
    # strings and dates
    ("<i2", numcodecs.AsType("<U100", "<i2")),
    ("<U3", numcodecs.AsType("|S7", "<U3")),
    ("<M8[s]", numcodecs.AsType("<i4", "<M8[s]")),
    ("<U3", numcodecs.Categorize(["1", "2"], "<U3")),
    (">U3", numcodecs.Categorize(["1", "2"], ">U3", "<i4")),
    # filters that see only bytes
    *(
        (d, codec)
        for d in (*NUMBER_DTYPES, "<U3", "|S5")
        for codec in (
            numcodecs.Adler32(),
            numcodecs.Adler32(location="end"),
            numcodecs.Base64(),
            numcodecs.CRC32(),
            numcodecs.CRC32C(),
            numcodecs.Fletcher32(),
            numcodecs.JenkinsLookup3(),
            numcodecs.JenkinsLookup3(initval=1, prefix=b"abc"),
            numcodecs.PackBits(),
        )
    ),
]


# some of these conversions lose data, which does not matter for the size
@pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::numpy.exceptions.ComplexWarning")
@pytest.mark.parametrize(("dtype", "codec"), SIZED_FILTERS, ids=str)
def test_filter_encoded_size(dtype: str, codec: Any) -> None:
    """Test the size that a filter should encode to against what it does encode to."""
    data = (np.arange(24) % 7).reshape(4, 6).astype(dtype)
    if isinstance(codec, numcodecs.Shuffle) and data.nbytes % max(codec.elementsize, 1):
        pytest.skip("Shuffle can't encode this")
    assert _filter_encoded_size(codec, data.nbytes) == np.asarray(codec.encode(data)).nbytes


@pytest.mark.parametrize(
    "codec",
    [
        numcodecs.Adler32(),
        numcodecs.Base64(),
        numcodecs.CRC32(),
        numcodecs.CRC32C(),
        numcodecs.Fletcher32(),
        numcodecs.JenkinsLookup3(),
        numcodecs.PackBits(),
    ],
    ids=str,
)
def test_filter_encoded_size_of_any_length(codec: Any) -> None:
    """Test the filters whose encoded size is not proportional to the size of the data."""
    for n in (*range(1, 70), 1000, 65_537):
        data = np.arange(n, dtype="u1")
        if isinstance(codec, numcodecs.PackBits):
            data = data % 2
        encoded = np.asarray(memoryview(codec.encode(data)))
        assert _filter_encoded_size(codec, n) == encoded.nbytes
        assert np.asarray(codec.decode(encoded)).tobytes() == data.tobytes()


def _pickle_codec() -> Any:
    """A Pickle codec, which numcodecs >= 0.18 warns about when it is created."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return numcodecs.Pickle()


def _astype_subarray() -> Any:
    """An AsType codec that encodes to a subarray data type, which numcodecs >= 0.18 refuses."""
    codec = numcodecs.AsType("<i4", "<i2")
    codec.encode_dtype = np.dtype("(2,)i4")
    return codec


@pytest.mark.parametrize(
    "codec",
    [
        numcodecs.JSON(),
        # MsgPack needs the optional msgpack package
        *([numcodecs.MsgPack()] if hasattr(numcodecs, "MsgPack") else []),
        _pickle_codec(),
        numcodecs.VLenArray("<i4"),
        numcodecs.VLenBytes(),
        numcodecs.VLenUTF8(),
        numcodecs.Categorize(["a"], object),
        numcodecs.Categorize(["a"], "<U"),
        # a string without a length encodes to as many bytes as the data needs
        numcodecs.AsType("<U", "<i2"),
        numcodecs.AsType("<i2", "|S"),
        numcodecs.AsType("O", "<i2"),
        _astype_subarray(),
    ],
    ids=str,
)
def test_filter_encoded_size_unknown(codec: Any) -> None:
    assert _filter_encoded_size(codec, 1000) is None


def test_filter_encoded_size_partial_item() -> None:
    """Test that the size is rounded up if the data is not a whole number of items, and that numcodecs
    can neither encode such data nor decode to it."""
    codec = numcodecs.Delta("<i4", "<i8")
    assert [_filter_encoded_size(codec, n) for n in (1000, 1001, 1004)] == [2000, 2008, 2008]
    with pytest.raises(ValueError, match="must be a divisor"):
        codec.encode(np.zeros(1001, dtype="u1"))
    assert np.asarray(codec.decode(np.zeros(2008, dtype="u1"))).nbytes == 1004


# For each chain, the data type of the array, the filters, and the size that they encode 256 items to
FILTER_CHAINS: dict[str, tuple[str, list[Any], int]] = {
    "delta": ("<i4", [numcodecs.Delta("<i4")], 1024),
    "delta-larger": ("<i2", [numcodecs.Delta("<i2", "<i8")], 2048),
    "astype-string": ("<i2", [numcodecs.AsType("<U5", "<i2")], 5120),
    "scale-shuffle": (
        "<f8",
        [numcodecs.FixedScaleOffset(0, 1, "<f8", "<i2"), numcodecs.Shuffle(2)],
        512,
    ),
    "quantize-bitround": (
        "<f8",
        [numcodecs.Quantize(5, "<f8", "<f4"), numcodecs.BitRound(20)],
        1024,
    ),
    "adler32": ("<i2", [numcodecs.Adler32()], 516),
    "base64": ("<i2", [numcodecs.Base64()], 684),
    "categorize": (
        "<U3",
        [numcodecs.Categorize([str(i) for i in range(256)], "<U3", "<i2")],
        512,
    ),
    "crc32": ("<i2", [numcodecs.CRC32()], 516),
    "crc32c": ("<i2", [numcodecs.CRC32C()], 516),
    "delta-fletcher32": ("<i2", [numcodecs.Delta("<i2", "<i4"), numcodecs.Fletcher32()], 1028),
    "jenkins": ("<i2", [numcodecs.JenkinsLookup3()], 516),
    "packbits": ("|b1", [numcodecs.PackBits()], 33),
}


@pytest.mark.usefixtures("pipeline")
@pytest.mark.parametrize("name", list(CODECS))
@pytest.mark.parametrize("chain", list(FILTER_CHAINS))
def test_v2_filters_bomb(chain: str, name: str) -> None:
    """Test that valid chunks are read, and that the limit is the size that the filters encode to."""
    dtype, filters, nbytes = FILTER_CHAINS[chain]
    codec = CODECS[name]
    array = zarr.create_array(
        {}, shape=256, chunks=256, dtype=dtype, filters=filters, compressors=codec, zarr_format=2
    )
    data = np.arange(256).astype(dtype)
    array[:] = data
    np.testing.assert_array_equal(array[:], data)
    store: Any = array.store
    assert len(codec.decode(store._store_dict["0"].to_bytes())) == nbytes
    assert _read_replaced(array, "0", _bomb(name)) < BOMB_SIZE / 8
    _read_replaced(array, "0", bytes(codec.encode(np.zeros(nbytes + 1, dtype="u1"))))


@pytest.mark.usefixtures("pipeline")
@pytest.mark.parametrize("name", list(CODECS))
def test_v2_compressor_as_filter_bomb(name: str) -> None:
    """Test that a compressor is limited if it is used as a filter."""
    filters = [numcodecs.Delta("<i2", "<i4"), CODECS[name]]
    array = zarr.create_array(
        {}, shape=256, chunks=256, dtype="<i2", filters=filters, compressors=None, zarr_format=2
    )
    array[:] = np.arange(256)
    np.testing.assert_array_equal(array[:], np.arange(256))
    assert _read_replaced(array, "0", _bomb(name)) < BOMB_SIZE / 8


@pytest.mark.usefixtures("pipeline")
@pytest.mark.parametrize("name", list(CODECS))
@pytest.mark.parametrize("filter_name", list(CODECS))
def test_v2_compressor_after_compressor_bomb(filter_name: str, name: str) -> None:
    """Test that a compressor in the filters does not avoid the limit for what is decoded first."""
    # the size after Shuffle is only known not to be larger than a bound
    filters = [numcodecs.Delta("<i2"), CODECS[filter_name], numcodecs.Shuffle(1)]
    array = zarr.create_array(
        {},
        shape=256,
        chunks=256,
        dtype="<i2",
        filters=filters,
        compressors=CODECS[name],
        zarr_format=2,
    )
    array[:] = np.arange(256)
    np.testing.assert_array_equal(array[:], np.arange(256))
    assert _read_replaced(array, "0", _bomb(name)) < BOMB_SIZE / 8


@pytest.mark.usefixtures("pipeline")
@pytest.mark.parametrize("n", [1, 7, 5000])
@pytest.mark.parametrize("name", list(CODECS))
def test_v2_incompressible_data(name: str, n: int) -> None:
    """Test that valid chunks are read if a compressor in the filters makes them larger."""
    data = np.random.default_rng(0).integers(0, 256, n, dtype="u1")
    # Delta sees an upper bound here that is not a whole number of items
    filters = [
        numcodecs.Fletcher32(),
        CODECS[name],
        numcodecs.Base64(),
        numcodecs.CRC32(),
        CODECS[name],
        numcodecs.Delta("|u1", "<i2"),
    ]
    for compressor in CODECS.values():
        array = zarr.create_array(
            {},
            shape=n,
            chunks=n,
            dtype="u1",
            filters=filters,
            compressors=compressor,
            zarr_format=2,
        )
        array[:] = data
        np.testing.assert_array_equal(array[:], data)


class _Repeat(numcodecs.abc.Codec):  # type: ignore[misc]
    """A filter that zarr does not know."""

    codec_id = "test_repeat"

    def encode(self, buf: Any) -> bytes:
        return bytes(np.repeat(np.asarray(buf).view("u1"), 100))

    def decode(self, buf: Any, out: Any = None) -> Any:
        return np.frombuffer(buf, "u1")[::100].copy()


@pytest.fixture
def repeat_filter() -> Iterator[_Repeat]:
    numcodecs.register_codec(_Repeat)
    yield _Repeat()
    del numcodecs.registry.codec_registry["test_repeat"]


@pytest.mark.usefixtures("pipeline")
def test_v2_unknown_filter_has_no_limit(repeat_filter: _Repeat) -> None:
    """Test that chunks are read if the size that the filters encode to is not known."""
    array = zarr.create_array(
        {}, shape=1000, chunks=1000, dtype="<i2", filters=[repeat_filter], zarr_format=2
    )
    array[:] = np.arange(1000)
    np.testing.assert_array_equal(array[:], np.arange(1000))


def test_zstd_several_frames() -> None:
    codec = CODECS["zstd"]
    data = bytes(range(200))
    frames = bytes(codec.encode(data[:50])) + bytes(codec.encode(data[50:]))
    for limit in (DecodeLimit(200, True), DecodeLimit(200, False), DecodeLimit(1000, False)):
        assert bytes(decode_with_limit(codec, frames, limit)) == data
    # a small first frame does not hide a large second one
    with pytest.raises(ValueError, match="Refusing to decode"):
        decode_with_limit(codec, bytes(codec.encode(b"a")) + _bomb("zstd"), DecodeLimit(200, True))


def test_zstd_undeclared_size() -> None:
    codec = CODECS["zstd"]
    frame = _zstd_frame((0, 5, b"hello"), (1, 3, b"!"))
    assert bytes(codec.decode(frame)) == b"hello!!!"
    for limit in (DecodeLimit(8, True), DecodeLimit(8, False), DecodeLimit(1000, False)):
        assert bytes(decode_with_limit(codec, frame, limit)) == b"hello!!!"
    for exact in (True, False):
        with pytest.raises(ValueError, match="Refusing to decode") as exc_info:
            decode_with_limit(codec, frame, DecodeLimit(7, exact))
        assert isinstance(exc_info.value.__cause__, RuntimeError)
    # the frame is smaller than the chunk, or is not complete
    for data, nbytes in ((frame, 9), (frame[:-1], 8)):
        with pytest.raises(RuntimeError, match="Zstd decompression error"):
            decode_with_limit(codec, data, DecodeLimit(nbytes, True))
    bomb = _undeclared_bomb()
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="Refusing to decode"):
            decode_with_limit(codec, bomb, DecodeLimit(1024, True))
        assert tracemalloc.get_traced_memory()[1] < BOMB_SIZE / 8
    finally:
        tracemalloc.stop()


@pytest.mark.usefixtures("pipeline")
@pytest.mark.parametrize("n", [100, 200_000])
def test_stacked_zstd_undeclared_size(n: int) -> None:
    """Test a frame that does not declare its size, where the limit is not exact."""
    data = np.random.default_rng(0).integers(0, 256, n, dtype="u1")
    array = zarr.create_array(
        {}, shape=(n,), chunks=(n,), dtype="u1", compressors=(GzipCodec(level=1), ZstdCodec())
    )
    array[:] = data
    gzipped = bytes(CODECS["gzip"].encode(data))
    parts = [gzipped[i : i + 2**17] for i in range(0, len(gzipped), 2**17)]
    frame = _zstd_frame(*[(0, len(part), part) for part in parts])
    store: Any = array.store
    store._store_dict["c/0"] = default_buffer_prototype().buffer.from_bytes(frame)
    np.testing.assert_array_equal(array[:], data)
    assert _read_replaced(array, "c/0", _undeclared_bomb()) < BOMB_SIZE / 8


def test_zstd_undeclared_size_after_declared() -> None:
    """Test that a frame that declares its size may come before one that does not."""
    codec = CODECS["zstd"]
    frames = bytes(codec.encode(b"abc")) + _zstd_frame((0, 5, b"hello"))
    for limit in (DecodeLimit(8, True), DecodeLimit(8, False), DecodeLimit(1000, False)):
        assert bytes(decode_with_limit(codec, frames, limit)) == b"abchello"
    for exact in (True, False):
        with pytest.raises(ValueError, match="Refusing to decode"):
            decode_with_limit(codec, frames, DecodeLimit(7, exact))


@pytest.mark.parametrize("exact", [True, False])
@pytest.mark.parametrize("error", [ValueError("other"), RuntimeError("other")])
def test_zstd_unknown_error(monkeypatch: pytest.MonkeyPatch, error: Exception, exact: bool) -> None:
    """Test that an unknown error is raised as it is, and does not lead to decoding unlimited."""

    class FakeZstd:
        def decode(self, data: Any, out: Any = None) -> Any:
            assert out is not None, "decoded without a limit"
            raise error

    monkeypatch.setattr("zarr.core.decode_limit.Zstd", FakeZstd)
    for data in (bytes(CODECS["zstd"].encode(b"abc")), _zstd_frame((0, 3, b"abc"))):
        with pytest.raises(type(error), match="^other$"):
            decode_with_limit(FakeZstd(), data, DecodeLimit(10, exact))  # type: ignore[arg-type]


@pytest.mark.parametrize("name", list(STREAM_CODECS))
@pytest.mark.parametrize("exact", [True, False])
def test_several_streams(name: str, exact: bool) -> None:
    """Test that the result is the same as without a limit, for several streams and for data after
    the last stream."""
    codec = STREAM_CODECS[name]
    a, b = np.arange(1000, dtype="<i4").tobytes(), b"b" * 500
    first, second = bytes(codec.encode(a)), bytes(codec.encode(b))
    # zlib ignores everything after the first stream
    both = a if name == "zlib" else a + b
    assert bytes(codec.decode(first + second)) == both
    for chunk, expected in (
        (first, a),
        (first + second, both),
        (first + b"\xff not a stream", a),
        (first + second + b"\xff not a stream", both),
    ):
        assert _outcome(codec, chunk, None) == expected
        for nbytes in (len(expected), len(expected) + 1, 2 * len(expected)):
            assert _outcome(codec, chunk, DecodeLimit(nbytes, exact)) == expected
        with pytest.raises(ValueError, match="Refusing to decode"):
            decode_with_limit(codec, chunk, DecodeLimit(len(expected) - 1, exact))
    if name != "zlib":
        # a small first stream does not hide a large second one
        chunk = second + bytes(codec.encode(np.zeros(BOMB_SIZE, dtype="u1")))
        tracemalloc.start()
        try:
            with pytest.raises(ValueError, match="Refusing to decode"):
                decode_with_limit(codec, chunk, DecodeLimit(1000, exact))
            assert tracemalloc.get_traced_memory()[1] < BOMB_SIZE / 8
        finally:
            tracemalloc.stop()


@pytest.mark.parametrize("name", list(STREAM_CODECS))
def test_damaged_streams(name: str) -> None:
    """Test that data that is truncated or fails its checksum gives the same result or type of
    error as without a limit."""
    codec = STREAM_CODECS[name]
    stream = bytes(codec.encode(np.arange(1000, dtype="<i4")))
    chunks = [stream[:n] for n in (0, 1, 3, 12, len(stream) // 2, len(stream) - 1)]
    chunks += [stream + chunk for chunk in chunks]
    chunks += [stream[:-1] + bytes([stream[-1] ^ 1])]
    for chunk in chunks:
        assert _outcome(codec, chunk, DecodeLimit(8000, exact=True)) == _outcome(codec, chunk, None)


@pytest.mark.parametrize("name", list(CODECS))
@pytest.mark.parametrize("exact", [True, False])
def test_decode_with_limit(name: str, exact: bool) -> None:
    """Test the sizes around the limit, and that short output is not padded."""
    codec = CODECS[name]
    for n in (1, 255, 256, 257, 65_791, 65_792, 70_000):
        data = np.random.default_rng(n).integers(0, 4, n, dtype="u1").tobytes()
        encoded = codec.encode(data)
        for nbytes in (n, n + 1, 2 * n + 9):
            assert bytes(decode_with_limit(codec, encoded, DecodeLimit(nbytes, exact))) == data
        with pytest.raises(ValueError, match="Refusing to decode"):
            decode_with_limit(codec, encoded, DecodeLimit(n - 1, exact))


# not Blosc, as numcodecs < 0.18 reads past the end of truncated Blosc data
@pytest.mark.parametrize("name", ["bz2", "gzip", "lz4", "lzma", "zlib", "zstd"])
@pytest.mark.parametrize("kept", [0, 3, 12, -1])
def test_truncated_data(name: str, kept: int) -> None:
    """Test that truncated data gives the same result or type of error as without a limit."""
    codec = CODECS[name]
    chunk = bytes(codec.encode(np.arange(1000, dtype="<i4")))[:kept]
    assert _outcome(codec, chunk, DecodeLimit(4000, exact=True)) == _outcome(codec, chunk, None)


def test_zstd_frame_content_size() -> None:
    for n in (1, 255, 256, 65_791, 65_792, 2**20):
        assert _zstd_frame_content_size(bytes(CODECS["zstd"].encode(bytes(n)))[:18]) == n
    for header in (b"", b"\x28\xb5\x2f\xfd", b"not zstandard data", _zstd_frame((0, 1, b"a"))):
        assert _zstd_frame_content_size(header) is None


def _spec(dtype: ZDType[Any, Any]) -> ArraySpec:
    """The spec of a chunk with 10 items."""
    return ArraySpec(
        shape=(10,),
        dtype=dtype,
        fill_value=0,
        config=ArrayConfig(order="C", write_empty_chunks=True),
        prototype=default_buffer_prototype(),
    )


def test_v2_codec_limits() -> None:
    delta, zlib_, json = numcodecs.Delta("<i4", "<i8"), numcodecs.Zlib(), numcodecs.JSON()
    exact = [DecodeLimit(40, True), DecodeLimit(80, True)]
    assert v2_codec_limits([], _spec(Int32())) == exact[:1]
    assert v2_codec_limits([delta], _spec(Int32())) == exact
    assert v2_codec_limits([delta, numcodecs.CRC32()], _spec(Int32())) == [
        *exact,
        DecodeLimit(84, True),
    ]
    # there is only an upper bound after a compressor
    assert v2_codec_limits([delta, zlib_, numcodecs.Base64(), delta], _spec(Int32())) == [
        *exact,
        DecodeLimit(65_696, False),
        DecodeLimit(87_596, False),
        DecodeLimit(2 * 87_596, False),
    ]
    # nothing is known after a filter that is not known
    assert v2_codec_limits([delta, json, delta, zlib_], _spec(Int32())) == [*exact, *[None] * 3]
    assert v2_codec_limits([delta], _spec(VariableLengthUTF8())) == [None, None]


def test_bytes_codec_limits() -> None:
    def limits(ab: Any, bb: Any, dtype: Any = None) -> list[DecodeLimit | None]:
        return bytes_codec_limits(ab, bb, _spec(dtype or Int32()))

    zstd = ZstdCodec()
    assert limits(BytesCodec(), []) == []
    assert limits(BytesCodec(), [Crc32cCodec(), zstd, zstd]) == [
        DecodeLimit(40, True),
        DecodeLimit(44, True),
        DecodeLimit(2 * 44 + 2**16, False),
    ]
    assert limits(VLenUTF8Codec(), [zstd], VariableLengthUTF8()) == [None]
    # a shard has no fixed size
    assert limits(ShardingCodec(chunk_shape=(5,), codecs=[BytesCodec()]), [zstd]) == [None]


class _CheckedBlosc(numcodecs.Blosc):  # type: ignore[misc]
    """A subclass that adds a check, as an application that replaces the registered class may."""

    codec_id = "blosc"
    decoded = 0

    def decode(self, buf: Any, out: Any = None) -> Any:
        type(self).decoded += 1
        return super().decode(buf, out)


class _CheckedLZ4(numcodecs.LZ4):  # type: ignore[misc]
    codec_id = "lz4"


class _CheckedGZip(numcodecs.GZip):  # type: ignore[misc]
    codec_id = "gzip"


class _CheckedDelta(numcodecs.Delta):  # type: ignore[misc]
    codec_id = "delta"


@pytest.mark.parametrize(("name", "codec"), [("blosc", _CheckedBlosc()), ("lz4", _CheckedLZ4())])
def test_subclass_bomb(name: str, codec: Any) -> None:
    """Blosc and LZ4 are checked against their header, then decoded by the subclass itself."""
    assert _outcome(codec, _bomb(name), DecodeLimit(1024, exact=True)) is ValueError
    data = np.arange(256, dtype="u1").tobytes()
    assert _outcome(codec, codec.encode(data), DecodeLimit(256, exact=True)) == data


@pytest.mark.parametrize("name", ["blosc", "lz4"])
@pytest.mark.parametrize("exact", [True, False])
def test_crafted_header(name: str, exact: bool) -> None:
    """Test that data that is too short for a header, or declares a negative size, is refused."""
    codec, limit = CODECS[name], DecodeLimit(1024, exact)
    chunk = bytes(codec.encode(np.arange(256, dtype="u1")))
    header_size = 16 if name == "blosc" else 4
    for n in range(header_size):
        # what follows the data in memory looks like the rest of a header
        data = np.frombuffer(chunk[:n] + b"\xff\xff\xff\x7f" * 8, dtype="u1")[:n]
        with pytest.raises(ValueError, match="Not valid Blosc data|bad input data"):
            decode_with_limit(codec, data, limit)
    start = header_size - 12 if name == "blosc" else 0
    for size in (-1, -(2**31), 2**31 - 1):
        crafted = chunk[:start] + size.to_bytes(4, "little", signed=True) + chunk[start + 4 :]
        with pytest.raises(
            (ValueError, RuntimeError), match="Refusing to decode|invalid input data"
        ):
            decode_with_limit(codec, crafted, limit)


@pytest.mark.parametrize("name", list(CODECS))
def test_array_input(name: str) -> None:
    """Test that the limit sees the same bytes as the codec if the input is an array, as it is after
    another filter."""
    codec = CODECS[name]
    data = np.arange(253, dtype="u1").tobytes()
    chunk = bytes(codec.encode(data))
    chunk = chunk + bytes(-len(chunk) % 4) if name != "blosc" else chunk
    big = bytes(codec.encode(bytes(4096)))
    big = big + bytes(-len(big) % 4)
    for good, bad in (
        (np.frombuffer(chunk, "u1"), np.frombuffer(big, "u1")),
        (np.frombuffer(chunk, "u1").reshape(1, -1, order="F"), np.frombuffer(big, "<i4")),
        (memoryview(chunk), np.frombuffer(big, "<i4").reshape(-1, 1)),
    ):
        expected = _outcome(codec, good, None)
        assert _outcome(codec, good, DecodeLimit(253, exact=False)) == expected
        with pytest.raises(ValueError, match="Refusing to decode"):
            decode_with_limit(codec, bad, DecodeLimit(253, exact=False))
    # GZip copies data that is not contiguous, and the other codecs refuse it
    strided = np.repeat(np.frombuffer(chunk, "u1"), 2)[::2]
    result = _outcome(codec, strided, None)
    assert result == (data if name == "gzip" else ValueError)
    assert _outcome(codec, strided, DecodeLimit(253, exact=True)) == result


def test_subclass_decodes_itself() -> None:
    codec = _CheckedBlosc()
    before = _CheckedBlosc.decoded
    decode_with_limit(codec, codec.encode(bytes(256)), DecodeLimit(256, exact=True))
    assert _CheckedBlosc.decoded == before + 1


def test_stream_codec_subclass_has_no_limit() -> None:
    """zarr decodes GZip itself, which would skip the decode of a subclass, so it has no limit."""
    codec = _CheckedGZip(1)
    assert _outcome(codec, _bomb("gzip"), DecodeLimit(1024, exact=True)) == bytes(BOMB_SIZE)


def test_filter_subclass_encoded_size() -> None:
    assert _filter_encoded_size(_CheckedDelta("<i2", "<i8"), 1000) == 4000


MAX_KEY = "codec_pipeline.max_decompressed_nbytes"
MAX_MESSAGE = f"bytes that the `{MAX_KEY}` setting allows"
UNLIMITED = ["v3-vlen-utf8", "v3-vlen-bytes", "v3-shard", "v2-vlen-utf8", "v2-unknown-filter"]


def _unlimited_array(kind: str, name: str) -> tuple[zarr.Array[Any], str, Any]:
    """An array for which the metadata gives no limit, the key of its chunk, and its data."""
    if kind.startswith("v3"):
        kwargs: dict[str, Any] = {"compressors": V3_CODECS[name], "zarr_format": 3}
    else:
        kwargs = {"compressors": CODECS[name], "zarr_format": 2}
    data: Any = np.arange(256, dtype="<i4")
    if kind == "v3-shard":
        kwargs["serializer"] = ShardingCodec(chunk_shape=(64,), codecs=[BytesCodec()])
    elif kind == "v2-unknown-filter":
        kwargs["filters"] = [_Repeat()]
    elif kind == "v3-vlen-bytes":
        data = np.array([b"abc"] * 256, dtype=object)
        kwargs["dtype"] = "variable_length_bytes"
    else:
        data = np.array(["abc"] * 256, dtype=object)
        kwargs["dtype"] = str
    kwargs.setdefault("dtype", "<i4")
    array = zarr.create_array({}, shape=256, chunks=256, **kwargs)
    array[:] = data
    return array, "0" if kind.startswith("v2") else "c/0", data


@pytest.mark.usefixtures("pipeline", "repeat_filter")
@pytest.mark.parametrize("name", list(CODECS))
@pytest.mark.parametrize("kind", UNLIMITED)
def test_configured_limit_bomb(kind: str, name: str) -> None:
    """Test that the setting limits what the metadata does not."""
    name = f"numcodecs.{name}" if kind.startswith("v3") else name
    array, key, data = _unlimited_array(kind, name)
    limit = 2**20
    with zarr.config.set({MAX_KEY: limit}):
        np.testing.assert_array_equal(np.asarray(array[:], dtype=data.dtype), data)
        peak = _read_replaced(array, key, _bomb(name), f"larger than the {limit} {MAX_MESSAGE}")
    assert peak < BOMB_SIZE / 8


@pytest.mark.parametrize("name", list(CODECS))
def test_configured_limit_is_read_when_decoding(name: str) -> None:
    """Test that the setting has an effect only inside the context manager."""
    codec, chunk = CODECS[name], CODECS[name].encode(bytes(1000))
    known = DecodeLimit(1000, exact=True)
    for limit in (None, known):
        assert _outcome(codec, chunk, limit) == bytes(1000)
        with zarr.config.set({MAX_KEY: 999}):
            with pytest.raises(ValueError, match=f"larger than the 999 {MAX_MESSAGE}"):
                decode_with_limit(codec, chunk, limit)
        for nbytes in (1000, 1001, 2**62, 2**70, None):
            with zarr.config.set({MAX_KEY: nbytes}):
                assert _outcome(codec, chunk, limit) == bytes(1000)
        assert _outcome(codec, chunk, limit) == bytes(1000)
    # the smaller limit is the one in the message
    with zarr.config.set({MAX_KEY: 1000}):
        with pytest.raises(ValueError, match="999 bytes that the metadata of the array allows"):
            decode_with_limit(codec, chunk, DecodeLimit(999, exact=True))


@pytest.mark.usefixtures("pipeline")
@pytest.mark.parametrize("zarr_format", [2, 3])
def test_configured_limit_below_chunk_size(zarr_format: ZarrFormat) -> None:
    """Test that the setting also refuses valid chunks that are larger, and says why."""
    array = zarr.create_array({}, shape=1000, chunks=1000, dtype="u1", zarr_format=zarr_format)
    array[:] = np.arange(1000) % 7
    with zarr.config.set({MAX_KEY: 999}):
        with pytest.raises(ValueError, match=f"larger than the 999 {MAX_MESSAGE}"):
            array[:]
    np.testing.assert_array_equal(array[:], np.arange(1000) % 7)


@pytest.mark.usefixtures("pipeline")
@pytest.mark.parametrize("value", [0, -1, True, False, 1.5, "64MiB", "100", [1]])
def test_configured_limit_invalid(value: object) -> None:
    """Test that an invalid setting is not ignored, as that would leave out the limit."""
    array = zarr.create_array({}, shape=10, chunks=10, dtype="u1")
    array[:] = 1
    with zarr.config.set({MAX_KEY: value}):
        with pytest.raises(BadConfigError, match=f"`{MAX_KEY}` must be a positive integer or None"):
            array[:]


@pytest.mark.parametrize(
    "setting",
    [
        {"codec_pipeline": {"max_decompressed_nbytes": 10}},
        {"codec_pipeline": {"max-decompressed-nbytes": 10}},
        {"codec-pipeline.max-decompressed-nbytes": 10},
    ],
    ids=str,
)
def test_configured_limit_spelling(setting: dict[str, Any]) -> None:
    """Test the ways to spell the key that `zarr.config.get` finds."""
    with zarr.config.set(setting):
        with pytest.raises(ValueError, match=MAX_MESSAGE):
            decode_with_limit(CODECS["zstd"], CODECS["zstd"].encode(bytes(11)), None)
    # other settings may be replaced together with this one
    with zarr.config.set({"codec_pipeline": {"batch_size": 1}}):
        assert decode_with_limit(CODECS["zstd"], CODECS["zstd"].encode(bytes(11)), None)


@pytest.mark.parametrize("nbytes", [2**24 - 1, 2**24, 2**24 + 1, 2**26 + 5])
@pytest.mark.parametrize("name", ["gzip", "zstd"])
def test_configured_limit_steps(name: str, nbytes: int) -> None:
    """Test chunks around the size of the steps in which gzip and Zstandard are decoded."""
    codec = CODECS[name]
    data = (np.arange(nbytes) % 251).astype("u1").tobytes()
    if name == "gzip":
        chunk = bytes(codec.encode(data))
    else:
        parts = [data[i : i + 2**17] for i in range(0, nbytes, 2**17)]
        chunk = _zstd_frame(*[(0, len(part), part) for part in parts])
    for limit in (nbytes, nbytes + 1, 2**40):
        with zarr.config.set({MAX_KEY: limit}):
            assert bytes(decode_with_limit(codec, chunk, None)) == data
    with zarr.config.set({MAX_KEY: nbytes - 1}):
        with pytest.raises(ValueError, match=MAX_MESSAGE):
            decode_with_limit(codec, chunk, None)


def test_configured_limit_other_codecs() -> None:
    """Test that the setting has no effect on codecs that the limit is not enforced for."""
    data = np.zeros(1000, dtype="u1")
    with zarr.config.set({MAX_KEY: 10}):
        for codec in (numcodecs.Shuffle(1), numcodecs.PackBits(), _CheckedGZip(1)):
            assert len(decode_with_limit(codec, codec.encode(data), None)) == 1000
