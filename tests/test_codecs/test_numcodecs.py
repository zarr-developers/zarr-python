from __future__ import annotations

import contextlib
import pickle
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from numcodecs import GZip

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
    from zarr.core.common import JSON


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


@pytest.mark.parametrize("dtype", [np.float32, np.dtype("float32"), "<f4"])
def test_filter_numpy_dtype_config(dtype: Any) -> None:
    """Numpy dtype objects in a codec config are written as dtype strings (gh-3165)."""
    data = np.linspace(0, 10, 256, dtype="float32").reshape((16, 16))

    a = create_array(
        {},
        shape=data.shape,
        chunks=(16, 16),
        dtype=data.dtype,
        fill_value=0,
        filters=[
            _numcodecs.Quantize(digits=3, dtype=dtype),
            _numcodecs.Delta(dtype=dtype, astype=dtype),
        ],
    )

    a[:, :] = data.copy()
    b = open_array(a.store, mode="r")
    assert np.allclose(data, b[:, :], atol=0.001)
    assert b.filters == (
        _numcodecs.Quantize(digits=3, dtype="<f4"),
        _numcodecs.Delta(dtype="<f4", astype="<f4"),
    )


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
