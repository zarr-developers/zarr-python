from __future__ import annotations

import contextlib
import json
import pickle
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from numcodecs import AsType, GZip
from numcodecs.compat import ensure_contiguous_ndarray

from zarr import config, create_array, open_array
from zarr.abc.numcodec import _is_numcodec, _is_numcodec_cls
from zarr.codecs import numcodecs as _numcodecs
from zarr.codecs.transpose import TransposeCodec
from zarr.core.array_spec import ArrayConfig, ArraySpec
from zarr.core.buffer import default_buffer_prototype
from zarr.core.dtype import get_data_type_from_native_dtype
from zarr.errors import UnknownCodecError
from zarr.registry import get_codec_class, get_numcodec

if TYPE_CHECKING:
    from collections.abc import Iterator


@contextlib.contextmanager
def codec_conf() -> Iterator[Any]:
    base_conf = config.get("codecs")
    new_conf = {
        "numcodecs.bz2": "zarr.codecs.numcodecs.BZ2",
        "numcodecs.crc32": "zarr.codecs.numcodecs.CRC32",
        "numcodecs.crc32c": "zarr.codecs.numcodecs.CRC32C",
        "numcodecs.lz4": "zarr.codecs.numcodecs.LZ4",
        "numcodecs.lzma": "zarr.codecs.numcodecs.LZMA",
        "numcodecs.zfpy": "zarr.codecs.numcodecs.ZFPY",
        "numcodecs.adler32": "zarr.codecs.numcodecs.Adler32",
        "numcodecs.astype": "zarr.codecs.numcodecs.AsType",
        "numcodecs.bitround": "zarr.codecs.numcodecs.BitRound",
        "numcodecs.blosc": "zarr.codecs.numcodecs.Blosc",
        "numcodecs.delta": "zarr.codecs.numcodecs.Delta",
        "numcodecs.fixedscaleoffset": "zarr.codecs.numcodecs.FixedScaleOffset",
        "numcodecs.fletcher32": "zarr.codecs.numcodecs.Fletcher32",
        "numcodecs.gzip": "zarr.codecs.numcodecs.GZip",
        "numcodecs.jenkinslookup3": "zarr.codecs.numcodecs.JenkinsLookup3",
        "numcodecs.pcodec": "zarr.codecs.numcodecs.PCodec",
        "numcodecs.packbits": "zarr.codecs.numcodecs.PackBits",
        "numcodecs.shuffle": "zarr.codecs.numcodecs.Shuffle",
        "numcodecs.quantize": "zarr.codecs.numcodecs.Quantize",
        "numcodecs.zlib": "zarr.codecs.numcodecs.Zlib",
        "numcodecs.zstd": "zarr.codecs.numcodecs.Zstd",
    }

    yield config.set({"codecs": new_conf | base_conf})


if TYPE_CHECKING:
    from zarr.core.common import JSON, ZarrFormat


def test_get_numcodec() -> None:
    assert get_numcodec({"id": "gzip", "level": 2}) == GZip(level=2)  # type: ignore[typeddict-unknown-key]


def test_is_numcodec() -> None:
    """
    Test the _is_numcodec function
    """
    assert _is_numcodec(GZip())


def test_is_numcodec_cls() -> None:
    """
    Test the _is_numcodec_cls function
    """
    assert _is_numcodec_cls(GZip)


ALL_CODECS = tuple(
    filter(
        lambda v: issubclass(v, _numcodecs._NumcodecsCodec) and hasattr(v, "codec_name"),
        tuple(getattr(_numcodecs, cls_name) for cls_name in _numcodecs.__all__),
    )
)


@pytest.mark.parametrize("codec_cls", ALL_CODECS)
def test_get_codec_class(codec_cls: type[_numcodecs._NumcodecsCodec]) -> None:
    assert get_codec_class(codec_cls.codec_name) == codec_cls  # type: ignore[comparison-overlap,misc]


@pytest.mark.parametrize("codec_class", ALL_CODECS)
def test_docstring(codec_class: type[_numcodecs._NumcodecsCodec]) -> None:
    """
    Test that the docstring for the zarr.numcodecs codecs references the wrapped numcodecs class.
    """
    assert "See [numcodecs." in codec_class.__doc__  # type: ignore[operator]


@pytest.mark.parametrize(
    "codec_class",
    [
        _numcodecs.Blosc,
        _numcodecs.LZ4,
        _numcodecs.Zstd,
        _numcodecs.Zlib,
        _numcodecs.GZip,
        _numcodecs.BZ2,
        _numcodecs.LZMA,
        _numcodecs.Shuffle,
    ],
)
def test_generic_compressor(codec_class: type[_numcodecs._NumcodecsBytesBytesCodec]) -> None:
    data = np.arange(0, 256, dtype="uint16").reshape((16, 16))

    a = create_array(
        {},
        shape=data.shape,
        chunks=(16, 16),
        dtype=data.dtype,
        fill_value=0,
        compressors=[codec_class()],
    )

    a[:, :] = data.copy()
    np.testing.assert_array_equal(data, a[:, :])


@pytest.mark.parametrize(
    ("codec_class", "codec_config"),
    [
        (_numcodecs.Delta, {"dtype": "float32"}),
        (_numcodecs.FixedScaleOffset, {"offset": 0, "scale": 25.5}),
        (_numcodecs.FixedScaleOffset, {"offset": 0, "scale": 51, "astype": "uint16"}),
        (_numcodecs.AsType, {"encode_dtype": "float32", "decode_dtype": "float32"}),
    ],
    ids=[
        "delta",
        "fixedscaleoffset",
        "fixedscaleoffset2",
        "astype",
    ],
)
@pytest.mark.parametrize("transpose", [False, True])
def test_generic_filter(
    codec_class: type[_numcodecs._NumcodecsArrayArrayCodec],
    codec_config: dict[str, JSON],
    transpose: bool,
) -> None:
    data = np.linspace(0, 10, 256, dtype="float32").reshape((16, 16))

    a = create_array(
        {},
        shape=data.shape,
        chunks=(16, 16),
        dtype=data.dtype,
        fill_value=0,
        filters=[
            codec_class(**codec_config),
            *([TransposeCodec(order=(1, 0))] if transpose else []),
        ],
    )

    a[:, :] = data.copy()
    with codec_conf():
        b = open_array(a.store, mode="r")
    np.testing.assert_array_equal(data, b[:, :])


@pytest.mark.parametrize(
    ("codec_class", "codec_config", "dtype"),
    [
        (_numcodecs.Delta, {"dtype": "int64"}, "int64"),
        (_numcodecs.FixedScaleOffset, {"offset": 0, "scale": 1}, "int64"),
        (_numcodecs.PackBits, {}, "bool"),
    ],
    ids=["delta", "fixedscaleoffset", "packbits"],
)
def test_generic_filter_f_contiguous(
    codec_class: type[_numcodecs._NumcodecsArrayArrayCodec],
    codec_config: dict[str, JSON],
    dtype: str,
) -> None:
    # gh-3558: F-contiguous chunks were handed to numcodecs filters as is, and
    # numcodecs flattens in memory order, so the elements came back transposed
    if dtype == "bool":
        data = np.asfortranarray(np.tril(np.ones((16, 16), dtype=bool)))
    else:
        data = np.asfortranarray(np.arange(256, dtype=dtype).reshape(16, 16))

    a = create_array(
        {},
        shape=data.shape,
        chunks=(16, 16),
        dtype=data.dtype,
        fill_value=0,
        filters=[codec_class(**codec_config)],
    )

    a[:, :] = data
    np.testing.assert_array_equal(data, a[:, :])


def test_generic_filter_flattened_output_reshaped() -> None:
    # gh-4553: numcodecs filters return a flattened array; `_encode_sync` must
    # reshape it back to the chunk shape, so downstream codecs receive chunks
    # with the shape the pipeline promised them
    data = np.arange(256, dtype="int64").reshape(16, 16)

    a = create_array(
        {},
        shape=data.shape,
        chunks=(16, 16),
        dtype=data.dtype,
        fill_value=0,
        filters=[_numcodecs.Delta(dtype="int64"), TransposeCodec(order=(1, 0))],
    )

    a[:, :] = data
    with codec_conf():
        b = open_array(a.store, mode="r")
    np.testing.assert_array_equal(data, b[:, :])


@pytest.mark.parametrize(
    ("codec", "dtype", "shape"),
    [
        (_numcodecs.Delta(dtype="int64"), "int64", (4, 6)),
        (_numcodecs.FixedScaleOffset(offset=0, scale=1), "int64", (4, 6)),
        (_numcodecs.Quantize(digits=3), "float32", (4, 6)),
        (_numcodecs.BitRound(keepbits=10), "float32", (4, 6)),
        (_numcodecs.AsType(encode_dtype="float32", decode_dtype="float64"), "float64", (4, 6)),
        (_numcodecs.PackBits(), "bool", (16, 16)),
        # the packed length (1 + ceil(2 / 8) == 2) equals the chunk size
        (_numcodecs.PackBits(), "bool", (1, 2)),
    ],
    ids=["delta", "fixedscaleoffset", "quantize", "bitround", "astype", "packbits", "packbits-2"],
)
def test_generic_filter_encoded_shape(
    codec: _numcodecs._NumcodecsArrayArrayCodec, dtype: str, shape: tuple[int, ...]
) -> None:
    # gh-4553: the next codec receives the chunk shape that resolve_metadata declares
    zdtype = get_data_type_from_native_dtype(np.dtype(dtype))
    spec = ArraySpec(
        shape=shape,
        dtype=zdtype,
        fill_value=zdtype.cast_scalar(0),
        config=ArrayConfig(order="C", write_empty_chunks=True),
        prototype=default_buffer_prototype(),
    )
    codec = codec.evolve_from_array_spec(spec)
    chunk = default_buffer_prototype().nd_buffer.from_ndarray_like(np.ones(shape, dtype=dtype))

    encoded = codec._encode_sync(chunk, spec)

    assert encoded.shape == codec.resolve_metadata(spec).shape


def test_generic_filter_bitround() -> None:
    data = np.linspace(0, 1, 256, dtype="float32").reshape((16, 16))

    a = create_array(
        {},
        shape=data.shape,
        chunks=(16, 16),
        dtype=data.dtype,
        fill_value=0,
        filters=[_numcodecs.BitRound(keepbits=3)],
    )

    a[:, :] = data.copy()
    b = open_array(a.store, mode="r")
    assert np.allclose(data, b[:, :], atol=0.1)


def test_generic_filter_quantize() -> None:
    data = np.linspace(0, 10, 256, dtype="float32").reshape((16, 16))

    a = create_array(
        {},
        shape=data.shape,
        chunks=(16, 16),
        dtype=data.dtype,
        fill_value=0,
        filters=[_numcodecs.Quantize(digits=3)],
    )

    a[:, :] = data.copy()
    b = open_array(a.store, mode="r")
    assert np.allclose(data, b[:, :], atol=0.001)


def test_generic_filter_packbits() -> None:
    data = np.zeros((16, 16), dtype="bool")
    data[0:4, :] = True

    a = create_array(
        {},
        shape=data.shape,
        chunks=(16, 16),
        dtype=data.dtype,
        fill_value=0,
        filters=[_numcodecs.PackBits()],
    )

    a[:, :] = data.copy()
    b = open_array(a.store, mode="r")
    np.testing.assert_array_equal(data, b[:, :])

    with pytest.raises(ValueError, match=".*requires bool dtype.*"):
        create_array(
            {},
            shape=data.shape,
            chunks=(16, 16),
            dtype="uint32",
            fill_value=0,
            filters=[_numcodecs.PackBits()],
        )


@pytest.mark.parametrize(
    "codec_class",
    [
        _numcodecs.CRC32,
        _numcodecs.CRC32C,
        _numcodecs.Adler32,
        _numcodecs.Fletcher32,
        _numcodecs.JenkinsLookup3,
    ],
)
def test_generic_checksum(codec_class: type[_numcodecs._NumcodecsBytesBytesCodec]) -> None:
    # Check if the codec is available in numcodecs
    try:
        codec_class()._codec  # noqa: B018
    except UnknownCodecError as e:  # pragma: no cover
        pytest.skip(f"{codec_class.codec_name} is not available in numcodecs: {e}")  # type: ignore[misc]

    data = np.linspace(0, 10, 256, dtype="float32").reshape((16, 16))

    a = create_array(
        {},
        shape=data.shape,
        chunks=(16, 16),
        dtype=data.dtype,
        fill_value=0,
        compressors=[codec_class()],
    )

    a[:, :] = data.copy()
    with codec_conf():
        b = open_array(a.store, mode="r")
    np.testing.assert_array_equal(data, b[:, :])


@pytest.mark.parametrize("codec_class", [_numcodecs.PCodec, _numcodecs.ZFPY])
def test_generic_bytes_codec(codec_class: type[_numcodecs._NumcodecsArrayBytesCodec]) -> None:
    try:
        codec_class()._codec  # noqa: B018
    except (UnknownCodecError, ImportError) as e:  # pragma: no cover
        pytest.xfail(f"{codec_class.codec_name} is not available: {e}")  # type: ignore[misc]

    data = np.arange(0, 256, dtype="float32").reshape((16, 16))

    a = create_array(
        {},
        shape=data.shape,
        chunks=(16, 16),
        dtype=data.dtype,
        fill_value=0,
        serializer=codec_class(),
    )

    a[:, :] = data.copy()
    np.testing.assert_array_equal(data, a[:, :])


def test_delta_astype() -> None:
    data = np.linspace(0, 10, 256, dtype="i8").reshape((16, 16))

    a = create_array(
        {},
        shape=data.shape,
        chunks=(16, 16),
        dtype=data.dtype,
        fill_value=0,
        filters=[
            _numcodecs.Delta(dtype="i8", astype="i2"),
        ],
    )

    a[:, :] = data.copy()
    with codec_conf():
        b = open_array(a.store, mode="r")
    np.testing.assert_array_equal(data, b[:, :])


def test_repr() -> None:
    codec = _numcodecs.LZ4(level=5)
    assert repr(codec) == "LZ4(codec_name='numcodecs.lz4', codec_config={'level': 5})"


def test_to_dict() -> None:
    codec = _numcodecs.LZ4(level=5)
    assert codec.to_dict() == {"name": "numcodecs.lz4", "configuration": {"level": 5}}


@pytest.mark.parametrize(
    "codec_cls",
    [
        _numcodecs.Blosc,
        _numcodecs.LZ4,
        _numcodecs.Zstd,
        _numcodecs.Zlib,
        _numcodecs.GZip,
        _numcodecs.BZ2,
        _numcodecs.LZMA,
        _numcodecs.Shuffle,
        _numcodecs.BitRound,
        _numcodecs.Delta,
        _numcodecs.FixedScaleOffset,
        _numcodecs.Quantize,
        _numcodecs.PackBits,
        _numcodecs.AsType,
        _numcodecs.CRC32,
        _numcodecs.CRC32C,
        _numcodecs.Adler32,
        _numcodecs.Fletcher32,
        _numcodecs.JenkinsLookup3,
        _numcodecs.PCodec,
        _numcodecs.ZFPY,
    ],
)
def test_codecs_pickleable(codec_cls: type[_numcodecs._NumcodecsCodec]) -> None:
    # Check if the codec is available in numcodecs
    try:
        codec = codec_cls()
    except UnknownCodecError as e:  # pragma: no cover
        pytest.skip(f"{codec_cls.codec_name} is not available in numcodecs: {e}")  # type: ignore[misc]

    expected = codec

    p = pickle.dumps(codec)
    actual = pickle.loads(p)
    assert actual == expected


# NumPy < 2.6 gives this data type an item size of 8 bytes, and a field with a negative offset.
# numcodecs >= 0.18 refuses any structured data type before Zarr checks its size
_REFUSED = "must take at most|structured and subarray data types are not supported"

_WRAPPED_DTYPE = "S2147483647,S2147483647,S10"


@pytest.mark.parametrize(
    "codec_config",
    [
        {"id": "astype", "encode_dtype": "<i8", "decode_dtype": _WRAPPED_DTYPE},
        {"id": "astype", "encode_dtype": _WRAPPED_DTYPE, "decode_dtype": "<i8"},
        {"id": "delta", "dtype": _WRAPPED_DTYPE},
        {"id": "delta", "dtype": "<i8", "astype": _WRAPPED_DTYPE},
        {"id": "fixedscaleoffset", "offset": 0, "scale": 1, "dtype": _WRAPPED_DTYPE},
        {
            "id": "fixedscaleoffset",
            "offset": 0,
            "scale": 1,
            "dtype": "<f8",
            "astype": _WRAPPED_DTYPE,
        },
        {"id": "categorize", "labels": ["a"], "dtype": "<U1", "astype": _WRAPPED_DTYPE},
        {"id": "vlen-array", "dtype": _WRAPPED_DTYPE},
    ],
    ids=lambda config: "-".join(
        [config["id"], *(k for k, v in config.items() if v == _WRAPPED_DTYPE)]
    ),
)
def test_get_numcodec_dtype_too_large(codec_config: dict[str, Any]) -> None:
    """Test that a codec configuration that names a data type that is too large is refused."""
    with pytest.raises(ValueError, match=_REFUSED):
        get_numcodec(codec_config)  # type: ignore[arg-type]


@pytest.mark.parametrize("key", ["dtype", "astype"])
def test_quantize_dtype_too_large(key: str) -> None:
    """Test that numcodecs itself refuses any structured data type for the quantize codec."""
    config = {"id": "quantize", "digits": 1, "dtype": "<f8", key: _WRAPPED_DTYPE}
    with pytest.raises(ValueError, match=f"floating point|{_REFUSED}"):
        get_numcodec(config)  # type: ignore[arg-type]


@pytest.mark.filterwarnings("ignore::zarr.errors.ZarrUserWarning")
@pytest.mark.parametrize("zarr_format", [2, 3])
def test_read_codec_dtype_too_large(zarr_format: ZarrFormat) -> None:
    """
    Test that an array with a codec that names a data type that is too large cannot be read. For
    Zarr format 2 opening the array raises the error, and for Zarr format 3 reading a chunk does.
    """
    filters: list[Any]
    if zarr_format == 2:
        filters = [AsType(encode_dtype="<i8", decode_dtype="<i4")]
    else:
        filters = [_numcodecs.AsType(encode_dtype="<i8", decode_dtype="<i4")]
    store: dict[str, Any] = {}
    array = create_array(
        store, shape=(1,), dtype="<i4", filters=filters, compressors=None, zarr_format=zarr_format
    )
    array[:] = 1
    key = ".zarray" if zarr_format == 2 else "zarr.json"
    metadata = json.loads(store[key].to_bytes())
    if zarr_format == 2:
        metadata["filters"][0]["decode_dtype"] = _WRAPPED_DTYPE
    else:
        metadata["codecs"][0]["configuration"]["decode_dtype"] = _WRAPPED_DTYPE
    store[key] = default_buffer_prototype().buffer.from_bytes(json.dumps(metadata).encode())
    with pytest.raises(ValueError, match=_REFUSED):
        open_array(store, mode="r")[:]


def _spec(dtype: str) -> ArraySpec:
    """A chunk of 4 elements."""
    zdtype = get_data_type_from_native_dtype(np.dtype(dtype))
    return ArraySpec(
        shape=(4,),
        dtype=zdtype,
        fill_value=zdtype.default_scalar(),
        config=ArrayConfig(order="C", write_empty_chunks=True),
        prototype=default_buffer_prototype(),
    )


@pytest.mark.filterwarnings("ignore::zarr.errors.ZarrUserWarning")
@pytest.mark.filterwarnings("ignore::zarr.errors.UnstableSpecificationWarning")
@pytest.mark.parametrize("dtype", ["S1", "<U1", "<i4", "<f8"])
def test_filter_decoded_dtype_mismatch(dtype: str) -> None:
    """
    Test that a chunk is refused if a filter decodes it to a data type of another size than the
    data type of the array. NumPy < 2.4.5 writes out of bounds when it converts timedelta64 to a
    one-character string.
    """
    decode_dtype = "<m8[ns]" if np.dtype(dtype).itemsize != 8 else "<i4"
    codec = _numcodecs.AsType(encode_dtype=decode_dtype, decode_dtype=decode_dtype)
    encoded = default_buffer_prototype().nd_buffer.from_ndarray_like(
        np.full(4, 1234567, dtype=decode_dtype)
    )
    with pytest.raises(ValueError, match="'numcodecs.astype' codec decoded a chunk to data type"):
        codec._decode_sync(encoded, _spec(dtype))


@pytest.mark.parametrize(
    ("dtype", "codec_dtype"),
    [("<i8", "<f8"), ("<f4", "<i4"), ("<M8[s]", "<i8"), ("<i4", "<i4")],
)
def test_filter_same_size_round_trip(dtype: str, codec_dtype: str) -> None:
    """
    Test that a filter configured with another data type of the same size returns the values that
    were written. The encoder views the chunk as the data type of the filter.
    """
    codec = _numcodecs.AsType(encode_dtype=codec_dtype, decode_dtype=codec_dtype)
    data = np.array([1, 2, 300, 70000], dtype=dtype)
    spec = _spec(dtype)
    encoded = codec._encode_sync(spec.prototype.nd_buffer.from_ndarray_like(data), spec)
    decoded = codec._decode_sync(encoded, spec).as_numpy_array()
    np.testing.assert_array_equal(decoded, data)


@pytest.mark.parametrize("byte_order", ["<", ">"])
def test_filter_byte_order(byte_order: str) -> None:
    """Test that values are kept if the filter names another byte order than the array has."""
    codec = _numcodecs.AsType(encode_dtype="<i2", decode_dtype=f"{byte_order}i4")
    encoded = default_buffer_prototype().nd_buffer.from_ndarray_like(np.arange(4, dtype="<i2"))
    decoded = codec._decode_sync(encoded, _spec("<i4")).as_numpy_array()
    np.testing.assert_array_equal(decoded, np.arange(4))


def test_filter_decodes_to_references() -> None:
    """Test that objects are never viewed as numbers, which would expose memory addresses."""
    codec = _numcodecs.AsType(encode_dtype="<i8", decode_dtype="|O")
    encoded = default_buffer_prototype().nd_buffer.from_ndarray_like(np.arange(4))
    with pytest.raises(ValueError, match="'numcodecs.astype' codec decoded a chunk to data type"):
        codec._decode_sync(encoded, _spec("<i8"))


class _StubSerializer:
    """
    Stands in for the numcodecs codec behind PCodec or ZFPY, which need optional packages.

    Like those, it normalizes its input with `ensure_contiguous_ndarray` and decodes to a data
    type that does not depend on the array.
    """

    codec_id = "stub"

    def __init__(self, decoded_dtype: str) -> None:
        self.decoded_dtype = np.dtype(decoded_dtype)

    def encode(self, buf: Any) -> bytes:
        encoded: bytes = ensure_contiguous_ndarray(buf).tobytes()
        return encoded

    def decode(self, buf: Any, out: Any = None) -> np.ndarray[Any, Any]:
        if self.decoded_dtype.hasobject:
            return np.frombuffer(buf, dtype="<i8").astype(self.decoded_dtype)
        return np.frombuffer(buf, dtype=self.decoded_dtype)


def _stub_serializer(decoded_dtype: str) -> _numcodecs.PCodec:
    """A PCodec whose cached numcodecs codec is a stub, so that pcodec is never imported."""
    codec = _numcodecs.PCodec()
    vars(codec)["_codec"] = _StubSerializer(decoded_dtype)
    return codec


@pytest.mark.filterwarnings("ignore::zarr.errors.UnstableSpecificationWarning")
@pytest.mark.parametrize(
    ("dtype", "decoded_dtype"),
    [
        # another item size, or objects
        ("S1", "<m8[ns]"),
        ("<U1", "<m8[ns]"),
        ("<i4", "<i8"),
        ("<f8", "<f4"),
        ("<f8", "<i4"),
        ("<i8", "|O"),
        # the same item size
        ("<i4", "<f4"),
        ("<i4", "<u4"),
        ("<f4", "<u4"),
        ("<u8", "<i8"),
        ("S8", "<i8"),
        ("<c8", "<i8"),
        ("<M8[s]", "<u8"),
        ("<M8[s]", "<f8"),
        ("<M8[s]", "<m8[s]"),
        ("<M8[s]", "<M8[ns]"),
    ],
)
def test_serializer_decoded_dtype_mismatch(dtype: str, decoded_dtype: str) -> None:
    """
    Test that a chunk is refused if a serializer decodes it to a data type that it does not use
    for chunks of the data type of the array, even if the items have the same size.
    """
    spec = _spec(dtype)
    encoded = spec.prototype.buffer.from_bytes(np.arange(4, dtype="<i8").tobytes())
    with pytest.raises(ValueError, match="'numcodecs.pcodec' codec decoded a chunk to data type"):
        _stub_serializer(decoded_dtype)._decode_sync(encoded, spec)


@pytest.mark.parametrize(
    ("dtype", "decoded_dtype"),
    [("<i4", "<i4"), ("<f8", "<f8"), ("<M8[s]", "i8"), ("<m8[ns]", "i8")],
)
def test_serializer_round_trip(dtype: str, decoded_dtype: str) -> None:
    """
    Test that a serializer returns the values that were written. PCodec and ZFPY encode
    datetime64 and timedelta64 as int64 in native byte order, so they decode to another data type
    than the array has.
    """
    codec = _stub_serializer(decoded_dtype)
    data = np.array([1, 2, 300, 70000], dtype=dtype)
    spec = _spec(dtype)
    encoded = codec._encode_sync(spec.prototype.nd_buffer.from_ndarray_like(data), spec)
    decoded = codec._decode_sync(encoded, spec).as_numpy_array()
    assert decoded.dtype == data.dtype
    np.testing.assert_array_equal(decoded, data)


@pytest.mark.filterwarnings("ignore::zarr.errors.ZarrUserWarning")
@pytest.mark.filterwarnings("ignore::zarr.errors.UnstableSpecificationWarning")
@pytest.mark.parametrize("value_order", ["<", ">"])
@pytest.mark.parametrize("array_order", ["<", ">"])
@pytest.mark.parametrize(
    ("dtype", "codec_class", "codec_config"),
    [
        ("i4", _numcodecs.Delta, {"dtype": "{order}i4"}),
        ("i4", _numcodecs.Delta, {"dtype": "{order}i4", "astype": "<i8"}),
        ("M8[s]", _numcodecs.Delta, {"dtype": "{order}i8"}),
        ("f4", _numcodecs.FixedScaleOffset, {"offset": 1, "scale": 2, "astype": ">i2"}),
        ("f4", _numcodecs.Quantize, {"digits": 3}),
        ("f4", _numcodecs.AsType, {"encode_dtype": ">f8"}),
        ("f4", _numcodecs.BitRound, {"keepbits": 20}),
    ],
)
def test_filter_round_trip_byte_orders(
    dtype: str, codec_class: Any, codec_config: dict[str, Any], array_order: str, value_order: str
) -> None:
    """
    Filters give the right values for any byte order of the array and of the values written to it.

    Zarr V3 metadata has no byte order, so a reopened array has the native one.
    """
    codec_config = {
        k: v.format(order=array_order) if isinstance(v, str) else v for k, v in codec_config.items()
    }
    data = np.arange(1, 13).astype(f"{value_order}i8").astype(value_order + dtype)
    store: dict[str, Any] = {}
    array = create_array(
        store,
        shape=data.shape,
        chunks=(5,),
        dtype=array_order + dtype,
        filters=[codec_class(**codec_config)],
    )
    array[:] = data
    np.testing.assert_array_equal(array[:], data)
    np.testing.assert_array_equal(open_array(store)[:], data)


@pytest.mark.parametrize("byte_order", ["<", ">"])
def test_serializer_byte_order(byte_order: str) -> None:
    """Test that values are kept if a serializer decodes to another byte order than the array has."""
    data = np.arange(4, dtype=f"{byte_order}i4")
    spec = _spec("<i4")
    encoded = spec.prototype.buffer.from_bytes(data.tobytes())
    decoded = _stub_serializer(data.dtype.str)._decode_sync(encoded, spec).as_numpy_array()
    np.testing.assert_array_equal(decoded, data)


@pytest.mark.filterwarnings("ignore::zarr.errors.ZarrUserWarning")
# in native byte order, the only one that the bitround codec of numcodecs supports
@pytest.mark.parametrize("dtype", ["f2", "f4", "f8"])
def test_serializer_after_bitround(dtype: str) -> None:
    """
    Test that a serializer can follow the bitround filter, which encodes floats as integers of the
    same size.
    """
    bitround = _numcodecs.BitRound(keepbits=2)
    serializer = _stub_serializer(dtype.replace("f", "i"))
    data = np.array([1, 1.5, -300, 7000], dtype=dtype)
    spec = _spec(dtype)
    rounded = bitround._encode_sync(spec.prototype.nd_buffer.from_ndarray_like(data), spec)
    assert rounded.dtype.kind == "i"
    encoded = serializer._encode_sync(rounded, bitround.resolve_metadata(spec))
    decoded = bitround._decode_sync(serializer._decode_sync(encoded, spec), spec).as_numpy_array()
    np.testing.assert_array_equal(decoded, np.array([1, 1.5, -320, 7168], dtype=dtype))


# Configurations of numcodecs codecs with one date or time and one string data type, as
# (codec id, configuration). Which data type is the encoded one does not matter: encoding converts
# in the other direction than decoding.
TIME_STRING_CONFIGS: list[tuple[str, dict[str, Any]]] = [
    (codec_id, config)
    for time_dtype in ("m8[s]", "<m8[ns]", ">m8[s]", "M8[s]", "(1,)m8[s]")
    # NumPy converts the items of a subarray data type like those of any other array
    for string_dtype in ("S1", "S100", "<U1", ">U1", "T", "(1,)S1")
    for a, b in ((time_dtype, string_dtype), (string_dtype, time_dtype))
    for codec_id, config in (
        ("astype", {"encode_dtype": a, "decode_dtype": b}),
        ("fixedscaleoffset", {"offset": 0, "scale": 1, "dtype": a, "astype": b}),
        ("delta", {"dtype": a, "astype": b}),
    )
] + [
    ("categorize", {"labels": ["a"], "dtype": "<U1", "astype": time_dtype})
    for time_dtype in ("m8[s]", "M8[s]")
]
# numcodecs >= 0.18 refuses most of these configurations itself, before Zarr checks them
NUMCODECS_REFUSED = "is not supported|are not supported"
REFUSED = f"codec is configured with the data types .* for security reasons|{NUMCODECS_REFUSED}"


@pytest.mark.parametrize(("codec_id", "codec_config"), TIME_STRING_CONFIGS)
def test_get_numcodec_refuses_time_and_string(codec_id: str, codec_config: dict[str, Any]) -> None:
    """
    Test that a codec that would convert between a date or time and a string is never built. NumPy
    < 2.4.5 writes out of bounds when it converts timedelta64 to a short string.
    """
    with pytest.raises(ValueError, match=f"'{codec_id}' {REFUSED}"):
        get_numcodec({"id": codec_id, **codec_config})  # type: ignore[typeddict-item]


@pytest.mark.filterwarnings("ignore::zarr.errors.ZarrUserWarning")
@pytest.mark.filterwarnings("ignore::zarr.errors.UnstableSpecificationWarning")
@pytest.mark.parametrize("sharded", [False, True], ids=["chunks", "shards"])
@pytest.mark.parametrize("time_dtype", ["m8[s]", "M8[s]"])
@pytest.mark.parametrize("dtype", ["S1", "<U1"])
@pytest.mark.parametrize(
    "make_filter",
    [
        lambda time, string: _numcodecs.AsType(encode_dtype=time, decode_dtype=string),
        # the missing data type is that of the array
        lambda time, _: _numcodecs.AsType(encode_dtype=time),
        lambda time, string: _numcodecs.FixedScaleOffset(
            offset=0, scale=1, dtype=string, astype=time
        ),
        lambda time, _: _numcodecs.FixedScaleOffset(offset=0, scale=1, astype=time),
        lambda time, string: _numcodecs.Delta(dtype=string, astype=time),
    ],
    ids=["astype", "astype-default", "fixedscaleoffset", "fixedscaleoffset-default", "delta"],
)
def test_time_to_string_filter_refused(
    make_filter: Any, dtype: str, time_dtype: str, sharded: bool
) -> None:
    """
    Test that an array whose filter converts a date or time to a string can neither be created nor
    opened, so that no chunk is converted, and that nothing is written to the store.
    """
    codec = make_filter(time_dtype, dtype)
    shards = (4,) if sharded else None
    store: dict[str, Any] = {}
    with pytest.raises(ValueError, match=REFUSED):
        create_array(store, shape=(4,), chunks=(2,), shards=shards, dtype=dtype, filters=[codec])
    assert store == {}

    create_array(store, shape=(4,), chunks=(2,), shards=shards, dtype=dtype, compressors=None)
    metadata = json.loads(store["zarr.json"].to_bytes())
    codecs = metadata["codecs"]
    if sharded:
        codecs = codecs[0]["configuration"]["codecs"]
    codecs.insert(0, codec.to_dict())
    codecs[1] = {"name": "bytes", "configuration": {"endian": "little"}}
    store["zarr.json"] = default_buffer_prototype().buffer.from_bytes(json.dumps(metadata).encode())
    with pytest.raises(ValueError, match=REFUSED):
        open_array(store, mode="r")


@pytest.mark.filterwarnings("ignore::zarr.errors.ZarrUserWarning")
@pytest.mark.filterwarnings("ignore::zarr.errors.UnstableSpecificationWarning")
@pytest.mark.parametrize(
    # in native byte order, the one of an array that is opened
    ("dtype", "codec"),
    [
        ("f8", _numcodecs.AsType(encode_dtype="i4", decode_dtype="f8")),
        ("m8[s]", _numcodecs.AsType(encode_dtype="i8", decode_dtype="m8[s]")),
        ("i8", _numcodecs.AsType(encode_dtype="m8[s]", decode_dtype="i8")),
        ("M8[s]", _numcodecs.AsType(encode_dtype="M8[D]", decode_dtype="M8[s]")),
        ("U3", _numcodecs.AsType(encode_dtype="S3", decode_dtype="U3")),
        ("M8[s]", _numcodecs.Delta(dtype="i8")),
        ("m8[s]", _numcodecs.Delta(dtype="m8[s]")),
        ("f8", _numcodecs.FixedScaleOffset(offset=0, scale=1, dtype="f8", astype="u1")),
        ("f8", _numcodecs.Quantize(digits=3, dtype="f8")),
    ],
    ids=repr,
)
def test_filter_dtypes_accepted(dtype: str, codec: Any) -> None:
    """Test that filters that do not mix dates or times with strings still round trip."""
    data = np.array([0, 86400, 172800, 86400] if dtype[0] in "mM" else [0, 1, 2, 3]).astype(dtype)
    store: dict[str, Any] = {}
    create_array(store, shape=(4,), chunks=(2,), dtype=dtype, filters=[codec])[:] = data
    np.testing.assert_array_equal(open_array(store, mode="r")[:], data)


@pytest.mark.filterwarnings("ignore::zarr.errors.ZarrUserWarning")
@pytest.mark.filterwarnings("ignore::zarr.errors.UnstableSpecificationWarning")
@pytest.mark.parametrize("dtype", ["<i4", "<u8", "<f4", "<f8", "<M8[s]", ">M8[s]", "<m8[ns]"])
def test_pcodec_round_trip(dtype: str) -> None:
    """
    Test that an array with the PCodec serializer returns the values that were written. Unlike
    `test_serializer_round_trip`, this uses the pcodec package.
    """
    pytest.importorskip("pcodec")
    data = np.array([1, 2, 300, 70000], dtype=dtype)
    arr = create_array(
        {},
        shape=data.shape,
        chunks=(2,),
        dtype=data.dtype,
        serializer=_numcodecs.PCodec(),
        compressors=None,
    )
    arr[:] = data
    arr[1:2] = data[1:2]
    np.testing.assert_array_equal(arr[:], data)


@pytest.mark.filterwarnings("ignore::zarr.errors.ZarrUserWarning")
@pytest.mark.parametrize("dtype", ["<f2", "<f4", "<f8"])
@pytest.mark.parametrize("keepbits", [2, "all"])
def test_pcodec_after_bitround(dtype: str, keepbits: Any) -> None:
    """
    Test that the PCodec serializer can follow the bitround filter. The filter passes on
    integers, or the floats that it was given if it keeps every bit of the mantissa.
    """
    pytest.importorskip("pcodec")
    if keepbits == "all":
        keepbits = np.finfo(dtype).nmant
    data = np.array([1, 1.5, -300, 7000], dtype=dtype)
    arr = create_array(
        {},
        shape=data.shape,
        chunks=(2,),
        dtype=data.dtype,
        filters=[_numcodecs.BitRound(keepbits=keepbits)],
        serializer=_numcodecs.PCodec(),
        compressors=None,
    )
    arr[:] = data
    expected = data if keepbits != 2 else np.array([1, 1.5, -320, 7168], dtype=dtype)
    np.testing.assert_array_equal(arr[:], expected)
