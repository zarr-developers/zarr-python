from __future__ import annotations

import re
import threading
import warnings
from collections import defaultdict
from collections.abc import Mapping
from importlib.metadata import entry_points as get_entry_points
from typing import TYPE_CHECKING, Any

import numpy as np

from zarr.abc.numcodec import _check_numcodec_dtypes
from zarr.core.config import BadConfigError, config
from zarr.core.dtype import data_type_registry
from zarr.core.dtype.npy.structured import check_native_dtype_layout
from zarr.errors import UnknownCodecError, URLPipelineError, ZarrUserWarning

if TYPE_CHECKING:
    from importlib.metadata import EntryPoint

    from zarr.abc.codec import (
        ArrayArrayCodec,
        ArrayBytesCodec,
        BytesBytesCodec,
        Codec,
        CodecJSON_V2,
        CodecPipeline,
    )
    from zarr.abc.numcodec import Numcodec
    from zarr.abc.url_pipeline import URLPipelineAdapter
    from zarr.core.buffer import Buffer, NDBuffer
    from zarr.core.chunk_key_encodings import ChunkKeyEncoding
    from zarr.core.common import JSON, ZarrFormat

__all__ = [
    "Registry",
    "get_buffer_class",
    "get_chunk_key_encoding_class",
    "get_codec_class",
    "get_ndbuffer_class",
    "get_pipeline_class",
    "register_buffer",
    "register_chunk_key_encoding",
    "register_codec",
    "register_ndbuffer",
    "register_pipeline",
    "register_url_adapter",
]

_ZARR_CODEC_DOCS_URL = "https://zarr.readthedocs.io/en/stable/user-guide/extending/#custom-codecs"
_NUMCODECS_CODEC_DOCS_URL = (
    "https://numcodecs.readthedocs.io/en/stable/registry.html#numcodecs.registry.register_codec"
)

# Codecs zarr-python does not implement, mapped to the names of Python packages that do.
# These tables exist purely to make the "no implementation for this codec" error actionable;
# nothing here affects which codecs zarr can actually read or write. Values are what you would
# pass to `pip install`. Only add an entry you have verified against the package's declared
# entry points, and only for a package that is actually published.
#
# The two Zarr formats resolve codecs through different registries, so they get different
# tables: a name can mean one thing as a Zarr format 3 codec name and another as a Zarr
# format 2 codec id. For example, `imagecodecs_*` names are registered by
# `imagecodecs-zarr` and `virtual-tiff` under `zarr.codecs`, and by
# `imagecodecs-numcodecs` under `numcodecs.codecs`.

# Zarr format 3 codec names (entry point group "zarr.codecs").
_CODEC_PACKAGES: dict[str, tuple[str, ...]] = {
    "gribberish": ("gribberish",),
    # Verified against imagecodecs-zarr 2026.8.16's published zarr.codecs entry points:
    # https://pypi.org/project/imagecodecs-zarr/2026.8.16/
    # virtual-tiff also provides 13 of these names, plus jpeg8 and jetraw.
    # Keep exact names: neither package provides every possible imagecodecs_* name.
    "imagecodecs_aec": ("imagecodecs-zarr",),
    "imagecodecs_apng": ("imagecodecs-zarr",),
    "imagecodecs_avif": ("imagecodecs-zarr",),
    "imagecodecs_b2nd": ("imagecodecs-zarr",),
    "imagecodecs_bfloat16": ("imagecodecs-zarr",),
    "imagecodecs_bitorder": ("imagecodecs-zarr",),
    "imagecodecs_bitshuffle": ("imagecodecs-zarr",),
    "imagecodecs_blosc": ("imagecodecs-zarr",),
    "imagecodecs_blosc2": ("imagecodecs-zarr",),
    "imagecodecs_bmp": ("imagecodecs-zarr",),
    "imagecodecs_brotli": ("imagecodecs-zarr",),
    "imagecodecs_byteshuffle": ("imagecodecs-zarr",),
    "imagecodecs_bz2": ("imagecodecs-zarr",),
    "imagecodecs_ccittfax3": ("imagecodecs-zarr",),
    "imagecodecs_ccittfax4": ("imagecodecs-zarr",),
    "imagecodecs_ccittrle": ("imagecodecs-zarr",),
    "imagecodecs_checksum": ("imagecodecs-zarr",),
    "imagecodecs_chunked": ("imagecodecs-zarr",),
    "imagecodecs_cms": ("imagecodecs-zarr",),
    "imagecodecs_dds": ("imagecodecs-zarr",),
    "imagecodecs_deflate": ("imagecodecs-zarr", "virtual-tiff"),
    "imagecodecs_delta": ("imagecodecs-zarr", "virtual-tiff"),
    "imagecodecs_dicomrle": ("imagecodecs-zarr",),
    "imagecodecs_eer": ("imagecodecs-zarr",),
    "imagecodecs_exr": ("imagecodecs-zarr",),
    "imagecodecs_float24": ("imagecodecs-zarr",),
    "imagecodecs_floatpred": ("imagecodecs-zarr", "virtual-tiff"),
    "imagecodecs_gif": ("imagecodecs-zarr",),
    "imagecodecs_hcomp": ("imagecodecs-zarr",),
    "imagecodecs_heif": ("imagecodecs-zarr",),
    "imagecodecs_htj2k": ("imagecodecs-zarr",),
    "imagecodecs_isal": ("imagecodecs-zarr",),
    "imagecodecs_jetraw": ("virtual-tiff",),
    "imagecodecs_jpeg": ("imagecodecs-zarr", "virtual-tiff"),
    "imagecodecs_jpeg2k": ("imagecodecs-zarr", "virtual-tiff"),
    "imagecodecs_jpeg8": ("virtual-tiff",),
    "imagecodecs_jpegls": ("imagecodecs-zarr",),
    "imagecodecs_jpegxl": ("imagecodecs-zarr", "virtual-tiff"),
    "imagecodecs_jpegxr": ("imagecodecs-zarr", "virtual-tiff"),
    "imagecodecs_jpegxs": ("imagecodecs-zarr",),
    "imagecodecs_lerc": ("imagecodecs-zarr", "virtual-tiff"),
    "imagecodecs_ljpeg": ("imagecodecs-zarr",),
    "imagecodecs_lz4": ("imagecodecs-zarr",),
    "imagecodecs_lz4f": ("imagecodecs-zarr",),
    "imagecodecs_lz4h5": ("imagecodecs-zarr",),
    "imagecodecs_lzf": ("imagecodecs-zarr",),
    "imagecodecs_lzfse": ("imagecodecs-zarr",),
    "imagecodecs_lzham": ("imagecodecs-zarr",),
    "imagecodecs_lzma": ("imagecodecs-zarr",),
    "imagecodecs_lzo": ("imagecodecs-zarr",),
    "imagecodecs_lzw": ("imagecodecs-zarr", "virtual-tiff"),
    "imagecodecs_meshopt": ("imagecodecs-zarr",),
    "imagecodecs_openzl": ("imagecodecs-zarr",),
    "imagecodecs_packbits": ("imagecodecs-zarr", "virtual-tiff"),
    "imagecodecs_packints": ("imagecodecs-zarr",),
    "imagecodecs_pcodec": ("imagecodecs-zarr",),
    "imagecodecs_pcx": ("imagecodecs-zarr",),
    "imagecodecs_pglz": ("imagecodecs-zarr",),
    "imagecodecs_pixarlog": ("imagecodecs-zarr",),
    "imagecodecs_plio": ("imagecodecs-zarr",),
    "imagecodecs_png": ("imagecodecs-zarr", "virtual-tiff"),
    "imagecodecs_qoi": ("imagecodecs-zarr",),
    "imagecodecs_quantize": ("imagecodecs-zarr",),
    "imagecodecs_rcomp": ("imagecodecs-zarr",),
    "imagecodecs_rgbe": ("imagecodecs-zarr",),
    "imagecodecs_snappy": ("imagecodecs-zarr",),
    "imagecodecs_sperr": ("imagecodecs-zarr",),
    "imagecodecs_spng": ("imagecodecs-zarr",),
    "imagecodecs_sz3": ("imagecodecs-zarr",),
    "imagecodecs_szip": ("imagecodecs-zarr",),
    "imagecodecs_tga": ("imagecodecs-zarr",),
    "imagecodecs_tiff": ("imagecodecs-zarr",),
    "imagecodecs_ultrahdr": ("imagecodecs-zarr",),
    "imagecodecs_wavpack": ("imagecodecs-zarr",),
    "imagecodecs_webp": ("imagecodecs-zarr", "virtual-tiff"),
    "imagecodecs_wic": ("imagecodecs-zarr",),
    "imagecodecs_xor": ("imagecodecs-zarr",),
    "imagecodecs_zfp": ("imagecodecs-zarr",),
    "imagecodecs_zlib": ("imagecodecs-zarr",),
    "imagecodecs_zlibng": ("imagecodecs-zarr",),
    "imagecodecs_zopfli": ("imagecodecs-zarr",),
    "imagecodecs_zstd": ("imagecodecs-zarr", "virtual-tiff"),
    "imagecodecs_zstd1": ("imagecodecs-zarr",),
    "n5_default": ("zarr-n5",),
}

# As `_CODEC_PACKAGES`, but each key is matched against the start of the codec name. Packages
# that provide many codecs namespace them behind a shared prefix, so one entry covers them all.
_CODEC_PACKAGE_PREFIXES: dict[str, tuple[str, ...]] = {
    "any-numcodecs.": ("zarr-any-numcodecs",),
    "omfiles.": ("omfiles",),
    "virtual_tiff.": ("virtual-tiff",),
}

# Zarr format 2 codec ids (entry point group "numcodecs.codecs"). `numcodecs` itself gates
# several of its own codecs behind optional dependencies, so the package to install for those
# is an extra of numcodecs rather than a third-party distribution.
_NUMCODEC_PACKAGES: dict[str, tuple[str, ...]] = {
    "FITSAscii": ("kerchunk",),
    "FITSVarBintable": ("kerchunk",),
    "crc32c": ("numcodecs[crc32c]",),
    "fill_hdf_strings": ("kerchunk",),
    "grib": ("kerchunk",),
    "msgpack2": ("numcodecs[msgpack]",),
    "pcodec": ("numcodecs[pcodec]",),
    "rawgrib": ("gribscan",),
    "record_member": ("kerchunk",),
    "vc-delta3d": ("vc-delta3d",),
    "wavpack": ("wavpack-numcodecs",),
    "zfpy": ("numcodecs[zfpy]",),
}

# As `_NUMCODEC_PACKAGES`, but matched against the start of the codec id.
_NUMCODEC_PACKAGE_PREFIXES: dict[str, tuple[str, ...]] = {
    "gribscan.": ("gribscan",),
    "imagecodecs_": ("imagecodecs-numcodecs",),
}


def _packages_for_codec(name: str, *, zarr_format: ZarrFormat) -> tuple[str, ...]:
    """
    Names of Python packages known to provide an implementation of the codec ``name``.

    Returns an empty tuple if we don't know of any.

    Parameters
    ----------
    name : str
        The codec name (Zarr format 3) or codec id (Zarr format 2) we failed to resolve.
    zarr_format : ZarrFormat
        Which registry the codec was looked up in.
    """
    if zarr_format == 2:
        exact, prefixes = _NUMCODEC_PACKAGES, _NUMCODEC_PACKAGE_PREFIXES
    else:
        exact, prefixes = _CODEC_PACKAGES, _CODEC_PACKAGE_PREFIXES
    if name in exact:
        return exact[name]
    for prefix, packages in prefixes.items():
        if name.startswith(prefix):
            return packages
    return ()


def _missing_codec_message(name: str, *, zarr_format: ZarrFormat) -> str:
    """
    Build the error message raised when no implementation of the codec ``name`` is available.

    Parameters
    ----------
    name : str
        The codec name (Zarr format 3) or codec id (Zarr format 2) we failed to resolve.
    zarr_format : ZarrFormat
        Which registry the codec was looked up in. Zarr format 2 codecs are resolved through
        numcodecs, so that case points at the numcodecs registry rather than at zarr's.
    """
    if zarr_format == 2:
        docs_url, registry = _NUMCODECS_CODEC_DOCS_URL, "numcodecs"
    else:
        docs_url, registry = _ZARR_CODEC_DOCS_URL, "zarr"
    msg = (
        f"An implementation for codec {name!r} is not available. Register one explicitly "
        f"using the codec registry (see {docs_url}), or install a Python package that "
        f"registers a codec implementation with {registry}."
    )
    packages = _packages_for_codec(name, zarr_format=zarr_format)
    if packages:
        msg += f" Known packages supporting this codec: {', '.join(packages)}."
    return msg


class Registry[T](dict[str, type[T]]):
    def __init__(self) -> None:
        super().__init__()
        self.lazy_load_list: list[EntryPoint] = []

    def lazy_load(self, use_entrypoint_name: bool = False) -> None:
        for e in self.lazy_load_list:
            self.register(e.load(), qualname=e.name if use_entrypoint_name else None)

        self.lazy_load_list.clear()

    def register(self, cls: type[T], qualname: str | None = None) -> None:
        if qualname is None:
            qualname = fully_qualified_name(cls)
        self[qualname] = cls


_codec_registries: dict[str, Registry[Codec]] = defaultdict(Registry)
_builtin_codecs_registered = False
_pipeline_registry: Registry[CodecPipeline] = Registry()
_buffer_registry: Registry[Buffer] = Registry()
_ndbuffer_registry: Registry[NDBuffer] = Registry()
_chunk_key_encoding_registry: Registry[ChunkKeyEncoding] = Registry()
_url_adapter_registry: Registry[URLPipelineAdapter] = Registry()

"""
The registry module is responsible for managing implementations of codecs,
pipelines, buffers, ndbuffers, and chunk key encodings and collecting them from entrypoints.
The implementation used is determined by the config.

The registry module is also responsible for managing dtypes.
"""


def _collect_entrypoints() -> list[Registry[Any]]:
    """
    Collects codecs, pipelines, dtypes, buffers and ndbuffers from entrypoints.
    Entry points can either be single items or groups of items.
    Allowed syntax for entry_points.txt is e.g.

        [zarr.codecs]
        gzip = package:EntrypointGzipCodec1
        [zarr.codecs.gzip]
        some_name = package:EntrypointGzipCodec2
        another = package:EntrypointGzipCodec3

        [zarr]
        buffer = package:TestBuffer1
        [zarr.buffer]
        xyz = package:TestBuffer2
        abc = package:TestBuffer3
        ...
    """
    entry_points = get_entry_points()

    _buffer_registry.lazy_load_list.extend(entry_points.select(group="zarr.buffer"))
    _buffer_registry.lazy_load_list.extend(entry_points.select(group="zarr", name="buffer"))
    _ndbuffer_registry.lazy_load_list.extend(entry_points.select(group="zarr.ndbuffer"))
    _ndbuffer_registry.lazy_load_list.extend(entry_points.select(group="zarr", name="ndbuffer"))

    data_type_registry._lazy_load_list.extend(entry_points.select(group="zarr.data_type"))
    data_type_registry._lazy_load_list.extend(entry_points.select(group="zarr", name="data_type"))

    _chunk_key_encoding_registry.lazy_load_list.extend(
        entry_points.select(group="zarr.chunk_key_encoding")
    )
    _chunk_key_encoding_registry.lazy_load_list.extend(
        entry_points.select(group="zarr", name="chunk_key_encoding")
    )

    for entry_point in entry_points.select(group="zarr.url_adapters"):
        if _is_adapter_scheme(entry_point.name):
            _url_adapter_registry.lazy_load_list.append(entry_point)
        else:
            warnings.warn(
                f"ignoring the 'zarr.url_adapters' entry point {entry_point.name!r} "
                f"({entry_point.value!r}): not a valid adapter scheme",
                category=ZarrUserWarning,
                stacklevel=2,
            )

    _pipeline_registry.lazy_load_list.extend(entry_points.select(group="zarr.codec_pipeline"))
    _pipeline_registry.lazy_load_list.extend(
        entry_points.select(group="zarr", name="codec_pipeline")
    )
    for e in entry_points.select(group="zarr.codecs"):
        _codec_registries[e.name].lazy_load_list.append(e)
    for group in entry_points.groups:
        if group.startswith("zarr.codecs."):
            codec_name = group.split(".")[2]
            _codec_registries[codec_name].lazy_load_list.extend(entry_points.select(group=group))
    return [
        *_codec_registries.values(),
        _pipeline_registry,
        _buffer_registry,
        _ndbuffer_registry,
        _chunk_key_encoding_registry,
        _url_adapter_registry,
    ]


def _reload_config() -> None:
    config.refresh()


def fully_qualified_name(cls: type) -> str:
    module = cls.__module__
    return f"{module}.{cls.__qualname__}"


def register_codec(key: str, codec_cls: type[Codec], *, qualname: str | None = None) -> None:
    if key not in _codec_registries:
        _codec_registries[key] = Registry()
    _codec_registries[key].register(codec_cls, qualname=qualname)


def _register_builtin_codecs() -> None:
    """Register built-in codecs after the registry and codec implementations are initialized."""
    global _builtin_codecs_registered
    if _builtin_codecs_registered:
        return

    from zarr import codecs
    from zarr.codecs import numcodecs

    register_codec("blosc", codecs.BloscCodec)
    register_codec("cast_value", codecs.CastValue)
    register_codec("bytes", codecs.BytesCodec)

    # Compatibility with earlier versions of ZEP1.
    register_codec("endian", codecs.BytesCodec)
    register_codec("crc32c", codecs.Crc32cCodec)
    register_codec("gzip", codecs.GzipCodec)
    register_codec("scale_offset", codecs.ScaleOffset)
    register_codec("sharding_indexed", codecs.ShardingCodec)
    register_codec("zstd", codecs.ZstdCodec)
    register_codec("vlen-utf8", codecs.VLenUTF8Codec)
    register_codec("vlen-bytes", codecs.VLenBytesCodec)
    register_codec("transpose", codecs.TransposeCodec)

    # Compatibility with codecs formerly contained in numcodecs.zarr3.
    register_codec("numcodecs.bz2", numcodecs.BZ2, qualname="zarr.codecs.numcodecs.BZ2")
    register_codec("numcodecs.crc32", numcodecs.CRC32, qualname="zarr.codecs.numcodecs.CRC32")
    register_codec("numcodecs.crc32c", numcodecs.CRC32C, qualname="zarr.codecs.numcodecs.CRC32C")
    register_codec("numcodecs.lz4", numcodecs.LZ4, qualname="zarr.codecs.numcodecs.LZ4")
    register_codec("numcodecs.lzma", numcodecs.LZMA, qualname="zarr.codecs.numcodecs.LZMA")
    register_codec("numcodecs.zfpy", numcodecs.ZFPY, qualname="zarr.codecs.numcodecs.ZFPY")
    register_codec("numcodecs.adler32", numcodecs.Adler32, qualname="zarr.codecs.numcodecs.Adler32")
    register_codec("numcodecs.astype", numcodecs.AsType, qualname="zarr.codecs.numcodecs.AsType")
    register_codec(
        "numcodecs.bitround", numcodecs.BitRound, qualname="zarr.codecs.numcodecs.BitRound"
    )
    register_codec("numcodecs.blosc", numcodecs.Blosc, qualname="zarr.codecs.numcodecs.Blosc")
    register_codec("numcodecs.delta", numcodecs.Delta, qualname="zarr.codecs.numcodecs.Delta")
    register_codec(
        "numcodecs.fixedscaleoffset",
        numcodecs.FixedScaleOffset,
        qualname="zarr.codecs.numcodecs.FixedScaleOffset",
    )
    register_codec(
        "numcodecs.fletcher32", numcodecs.Fletcher32, qualname="zarr.codecs.numcodecs.Fletcher32"
    )
    register_codec("numcodecs.gzip", numcodecs.GZip, qualname="zarr.codecs.numcodecs.GZip")
    register_codec(
        "numcodecs.jenkins_lookup3",
        numcodecs.JenkinsLookup3,
        qualname="zarr.codecs.numcodecs.JenkinsLookup3",
    )
    register_codec("numcodecs.pcodec", numcodecs.PCodec, qualname="zarr.codecs.numcodecs.PCodec")
    register_codec(
        "numcodecs.packbits", numcodecs.PackBits, qualname="zarr.codecs.numcodecs.PackBits"
    )
    register_codec(
        "numcodecs.quantize", numcodecs.Quantize, qualname="zarr.codecs.numcodecs.Quantize"
    )
    register_codec("numcodecs.shuffle", numcodecs.Shuffle, qualname="zarr.codecs.numcodecs.Shuffle")
    register_codec("numcodecs.zlib", numcodecs.Zlib, qualname="zarr.codecs.numcodecs.Zlib")
    register_codec("numcodecs.zstd", numcodecs.Zstd, qualname="zarr.codecs.numcodecs.Zstd")
    _builtin_codecs_registered = True


def register_pipeline(pipe_cls: type[CodecPipeline]) -> None:
    _pipeline_registry.register(pipe_cls)


def register_ndbuffer(cls: type[NDBuffer], qualname: str | None = None) -> None:
    _ndbuffer_registry.register(cls, qualname)


def register_buffer(cls: type[Buffer], qualname: str | None = None) -> None:
    _buffer_registry.register(cls, qualname)


def register_chunk_key_encoding(key: str, cls: type) -> None:
    _chunk_key_encoding_registry.register(cls, key)


def get_codec_class(key: str, reload_config: bool = False) -> type[Codec]:
    if reload_config:
        _reload_config()

    if key in _codec_registries:
        # logger.debug("Auto loading codec '%s' from entrypoint", codec_id)
        _codec_registries[key].lazy_load()

    codec_classes = _codec_registries[key]
    if not codec_classes:
        raise UnknownCodecError(_missing_codec_message(key, zarr_format=3))
    config_entry = config.get("codecs", {}).get(key)
    if config_entry is None:
        if len(codec_classes) == 1:
            return next(iter(codec_classes.values()))
        warnings.warn(
            f"Codec '{key}' not configured in config. Selecting any implementation.",
            stacklevel=2,
            category=ZarrUserWarning,
        )
        return list(codec_classes.values())[-1]
    selected_codec_cls = codec_classes.get(config_entry)
    if selected_codec_cls is None:
        # Not UnknownCodecError: the codec is known, the implementation named in the config is
        # not registered. That is a configuration problem, which is what the sibling getters in
        # this module raise BadConfigError for.
        raise BadConfigError(
            f"Codec {key!r} is configured to use the implementation {config_entry!r}, which is "
            f"not registered. Registered implementations of this codec: "
            f"{sorted(codec_classes)}."
        )
    return selected_codec_cls


def _resolve_codec(data: dict[str, JSON]) -> Codec:
    """
    Get a codec instance from a dict representation of that codec.
    """
    # TODO: narrow the type of the input to only those dicts that map on to codec class instances.
    return get_codec_class(data["name"]).from_dict(data)  # type: ignore[arg-type]


def _parse_bytes_bytes_codec(data: dict[str, JSON] | Codec) -> BytesBytesCodec:
    """
    Normalize the input to a `BytesBytesCodec` instance.
    If the input is already a `BytesBytesCodec`, it is returned as is. If the input is a dict, it
    is converted to a `BytesBytesCodec` instance via the `_resolve_codec` function.
    """
    from zarr.abc.codec import BytesBytesCodec

    if isinstance(data, dict):
        result = _resolve_codec(data)
        if not isinstance(result, BytesBytesCodec):
            msg = f"Expected a dict representation of a BytesBytesCodec; got a dict representation of a {type(result)} instead."
            raise TypeError(msg)
    else:
        if not isinstance(data, BytesBytesCodec):
            raise TypeError(f"Expected a BytesBytesCodec. Got {type(data)} instead.")
        result = data
    return result


def _parse_array_bytes_codec(data: dict[str, JSON] | Codec) -> ArrayBytesCodec:
    """
    Normalize the input to a `ArrayBytesCodec` instance.
    If the input is already a `ArrayBytesCodec`, it is returned as is. If the input is a dict, it
    is converted to a `ArrayBytesCodec` instance via the `_resolve_codec` function.
    """
    from zarr.abc.codec import ArrayBytesCodec

    if isinstance(data, dict):
        result = _resolve_codec(data)
        if not isinstance(result, ArrayBytesCodec):
            msg = f"Expected a dict representation of an ArrayBytesCodec; got a dict representation of a {type(result)} instead."
            raise TypeError(msg)
    else:
        if not isinstance(data, ArrayBytesCodec):
            raise TypeError(f"Expected an ArrayBytesCodec. Got {type(data)} instead.")
        result = data
    return result


def _parse_array_array_codec(data: dict[str, JSON] | Codec) -> ArrayArrayCodec:
    """
    Normalize the input to a `ArrayArrayCodec` instance.
    If the input is already a `ArrayArrayCodec`, it is returned as is. If the input is a dict, it
    is converted to a `ArrayArrayCodec` instance via the `_resolve_codec` function.
    """
    from zarr.abc.codec import ArrayArrayCodec

    if isinstance(data, dict):
        result = _resolve_codec(data)
        if not isinstance(result, ArrayArrayCodec):
            msg = f"Expected a dict representation of an ArrayArrayCodec; got a dict representation of a {type(result)} instead."
            raise TypeError(msg)
    else:
        if not isinstance(data, ArrayArrayCodec):
            raise TypeError(f"Expected an ArrayArrayCodec. Got {type(data)} instead.")
        result = data
    return result


def get_pipeline_class(reload_config: bool = False) -> type[CodecPipeline]:
    if reload_config:
        _reload_config()
    _pipeline_registry.lazy_load()
    path = config.get("codec_pipeline.path")
    pipeline_class = _pipeline_registry.get(path)
    if pipeline_class:
        return pipeline_class
    raise BadConfigError(
        f"Pipeline class '{path}' not found in registered pipelines: {list(_pipeline_registry)}."
    )


def get_buffer_class(reload_config: bool = False) -> type[Buffer]:
    if reload_config:
        _reload_config()
    _buffer_registry.lazy_load()

    path = config.get("buffer")
    buffer_class = _buffer_registry.get(path)
    if buffer_class:
        return buffer_class
    raise BadConfigError(
        f"Buffer class '{path}' not found in registered buffers: {list(_buffer_registry)}."
    )


def get_ndbuffer_class(reload_config: bool = False) -> type[NDBuffer]:
    if reload_config:
        _reload_config()
    _ndbuffer_registry.lazy_load()
    path = config.get("ndbuffer")
    ndbuffer_class = _ndbuffer_registry.get(path)
    if ndbuffer_class:
        return ndbuffer_class
    raise BadConfigError(
        f"NDBuffer class '{path}' not found in registered buffers: {list(_ndbuffer_registry)}."
    )


def get_chunk_key_encoding_class(key: str) -> type[ChunkKeyEncoding]:
    _chunk_key_encoding_registry.lazy_load(use_entrypoint_name=True)
    if key not in _chunk_key_encoding_registry:
        raise KeyError(
            f"Chunk key encoding '{key}' not found in registered chunk key encodings: {list(_chunk_key_encoding_registry)}."
        )
    return _chunk_key_encoding_registry[key]


# An RFC 3986 URL scheme (ASCII only), e.g. "s3" or "foo.myscheme".
# Use with fullmatch.
_URL_SCHEME_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9+.\-]*")

# Schemes zarr-python handles itself: the native `file:` and `memory:` roots
# and the `zarr:`/`zarr2:`/`zarr3:` format segments.
_RESERVED_URL_SCHEMES = frozenset({"file", "memory", "zarr", "zarr2", "zarr3"})


def _is_adapter_scheme(scheme: str) -> bool:
    return bool(_URL_SCHEME_RE.fullmatch(scheme)) and scheme.lower() not in _RESERVED_URL_SCHEMES


def register_url_adapter(scheme: str, cls: type[URLPipelineAdapter]) -> None:
    """
    Register a [`URLPipelineAdapter`][zarr.abc.url_pipeline.URLPipelineAdapter]
    class for a URL scheme (case-insensitive).

    Registering a scheme that already has an adapter replaces it and emits a
    [`ZarrUserWarning`][zarr.errors.ZarrUserWarning].

    Raises
    ------
    ValueError
        If `scheme` is not a valid URL scheme, or is one zarr-python handles
        itself (`file`, `memory`, `zarr`, `zarr2`, `zarr3`).
    """
    if not _URL_SCHEME_RE.fullmatch(scheme):
        raise ValueError(f"{scheme!r} is not a valid URL scheme")
    if not _is_adapter_scheme(scheme):
        raise ValueError(
            f"the URL scheme {scheme!r} is handled by zarr-python itself and cannot be "
            "given to a URL pipeline adapter"
        )
    key = scheme.lower()
    previous = _url_adapter_registry.get(key)
    if previous is not None and previous is not cls:
        warnings.warn(
            f"URL pipeline adapter for scheme {scheme!r} is being replaced: "
            f"{fully_qualified_name(previous)} -> {fully_qualified_name(cls)}",
            category=ZarrUserWarning,
            stacklevel=2,
        )
    _url_adapter_registry.register(cls, key)


def _list_url_adapter_schemes() -> set[str]:
    """
    The set of URL schemes with a registered URL pipeline adapter.

    Includes adapters advertised via not-yet-loaded `zarr.url_adapters`
    entry points; consulting this does not import any adapter code.
    Schemes are case-insensitive and reported lowercased.
    """
    schemes = set(_url_adapter_registry) | {
        e.name.lower() for e in _url_adapter_registry.lazy_load_list
    }
    return {scheme for scheme in schemes if _is_adapter_scheme(scheme)}


_url_adapter_lock = threading.Lock()


def _get_url_adapter(scheme: str) -> type[URLPipelineAdapter]:
    """
    Get the URL pipeline adapter class registered for `scheme`.

    Loads pending `zarr.url_adapters` entry points for this scheme only, so
    resolving one scheme never imports other providers' packages. When the
    scheme is already registered (e.g. with `register_url_adapter`), a
    same-named entry point is discarded with a
    [`ZarrUserWarning`][zarr.errors.ZarrUserWarning]; when several entry
    points share the name, the first one wins and a warning names the rest.

    Raises
    ------
    URLPipelineError
        If no adapter is registered for the scheme, or if the entry point
        providing it fails to import.
    """
    key = scheme.lower()
    if not _is_adapter_scheme(key):
        raise URLPipelineError(
            f"'{key}:' is handled by zarr-python itself and cannot be an adapter segment"
        )
    # Claim this scheme's entry points under the lock so concurrent loads of
    # different schemes can't clobber the list; import outside it, since an
    # import may be slow or itself resolve URL adapters.
    with _url_adapter_lock:
        registered = _url_adapter_registry.get(key)
        pending = [e for e in _url_adapter_registry.lazy_load_list if e.name.lower() == key]
        if pending:
            _url_adapter_registry.lazy_load_list[:] = [
                e for e in _url_adapter_registry.lazy_load_list if e.name.lower() != key
            ]
    if pending and registered is not None:
        warnings.warn(
            f"URL pipeline adapter for scheme {scheme!r} is already registered "
            f"({fully_qualified_name(registered)}); ignoring entry point(s) "
            f"{[e.value for e in pending]} of the same name",
            category=ZarrUserWarning,
            stacklevel=2,
        )
    elif pending:
        entry_point, *duplicates = pending
        if duplicates:
            warnings.warn(
                f"multiple 'zarr.url_adapters' entry points are named {entry_point.name!r}; "
                f"using {entry_point.value!r} and ignoring {[e.value for e in duplicates]}",
                category=ZarrUserWarning,
                stacklevel=2,
            )
        try:
            cls = entry_point.load()
        except Exception as exc:
            # leave the entry points discoverable so a transient import
            # failure is not permanent
            with _url_adapter_lock:
                _url_adapter_registry.lazy_load_list.extend(pending)
            raise URLPipelineError(
                f"the 'zarr.url_adapters' entry point {entry_point.name!r} could not be loaded"
            ) from exc
        with _url_adapter_lock:
            if key not in _url_adapter_registry:
                _url_adapter_registry.register(cls, qualname=key)
    try:
        return _url_adapter_registry[key]
    except KeyError:
        raise URLPipelineError(
            f"no URL pipeline adapter is registered for scheme {scheme!r}. Adapters are "
            "provided by packages via the 'zarr.url_adapters' entry-point group."
        ) from None


_collect_entrypoints()


def get_numcodec(data: CodecJSON_V2[str]) -> Numcodec:
    """
    Resolve a numcodec codec from the numcodecs registry.

    This requires the Numcodecs package to be installed.

    Parameters
    ----------
    data : CodecJSON_V2
        The JSON metadata for the codec.

    Returns
    -------
    codec : Numcodec

    Raises
    ------
    UnknownCodecError
        If ``data`` carries a string ``"id"`` that is not registered with numcodecs. Any other
        failure, including a registered codec rejecting its configuration and a ``data`` that is
        not a mapping, propagates from numcodecs unchanged.
    ValueError
        If ``data`` names a NumPy data type that is too large. NumPy < 2.6 lets the item size and
        the field offsets of such a data type wrap, which leads to memory access out of bounds.
        Also if the codec is configured with both a date or time and a string data type, which is
        unsafe to convert with NumPy < 2.4.5.

    Examples
    --------
    ```python
    from zarr.registry import get_numcodec
    codec = get_numcodec({'id': 'zlib', 'level': 1})
    codec
    # Zlib(level=1)
    ```
    """

    from numcodecs.registry import codec_registry, entries, get_codec

    # Check whether numcodecs can resolve the id *before* handing off, rather than catching what
    # `get_codec` raises. Catching cannot tell "this id is unregistered" from "a registered codec
    # rejected its configuration" or from "a wrapper codec failed to resolve an inner codec", and
    # relabelling either of those with this id would attach a package hint that is simply wrong.
    # This mirrors the two lookups `get_codec` performs (it then tests the result for
    # truthiness rather than membership, which only differs for a falsy registry value).
    # Widened to `object` deliberately: `data` is annotated as a TypedDict, but this is a public
    # function and callers pass whatever they like. numcodecs coerces with `dict(config)` and
    # raises for anything that is not a mapping, which is the behaviour to preserve.
    raw: object = data
    codec_id = raw.get("id") if isinstance(raw, Mapping) else None
    if isinstance(codec_id, str) and codec_id not in codec_registry and codec_id not in entries:
        raise UnknownCodecError(_missing_codec_message(codec_id, zarr_format=2))
    codec: Numcodec = get_codec(data)
    # numcodecs does not check the data types in the configuration.
    for value in getattr(codec, "__dict__", {}).values():
        if isinstance(value, np.dtype):
            check_native_dtype_layout(value)
    _check_numcodec_dtypes(codec)
    return codec
