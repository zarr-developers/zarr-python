from __future__ import annotations

import json
import subprocess
import sys
from importlib.metadata import EntryPoint

import numcodecs.registry
import pytest

import zarr
import zarr.registry
from zarr.core.buffer import default_buffer_prototype
from zarr.core.config import BadConfigError, config
from zarr.core.metadata.v3 import parse_codecs
from zarr.errors import UnknownCodecError
from zarr.registry import (
    _CODEC_PACKAGE_PREFIXES,
    _CODEC_PACKAGES,
    _NUMCODEC_PACKAGE_PREFIXES,
    _NUMCODECS_CODEC_DOCS_URL,
    _ZARR_CODEC_DOCS_URL,
    _missing_codec_message,
    _packages_for_codec,
    get_codec_class,
    get_numcodec,
)
from zarr.storage import MemoryStore


@pytest.mark.parametrize(
    "imports",
    [
        "import zarr.registry\nimport zarr.codecs",
        "import zarr.codecs\nimport zarr.registry",
        "import zarr",
    ],
    ids=["registry-first", "codecs-first", "zarr-only"],
)
def test_builtin_codecs_register_in_any_import_order(imports: str) -> None:
    """The package bootstrap registers each codec even when registry is imported first."""
    builtin = {
        "blosc": "BloscCodec",
        "cast_value": "CastValue",
        "bytes": "BytesCodec",
        "endian": "BytesCodec",
        "crc32c": "Crc32cCodec",
        "gzip": "GzipCodec",
        "scale_offset": "ScaleOffset",
        "sharding_indexed": "ShardingCodec",
        "zstd": "ZstdCodec",
        "vlen-utf8": "VLenUTF8Codec",
        "vlen-bytes": "VLenBytesCodec",
        "transpose": "TransposeCodec",
    }
    numcodecs = {
        "bz2": "BZ2",
        "crc32": "CRC32",
        "crc32c": "CRC32C",
        "lz4": "LZ4",
        "lzma": "LZMA",
        "zfpy": "ZFPY",
        "adler32": "Adler32",
        "astype": "AsType",
        "bitround": "BitRound",
        "blosc": "Blosc",
        "delta": "Delta",
        "fixedscaleoffset": "FixedScaleOffset",
        "fletcher32": "Fletcher32",
        "gzip": "GZip",
        "jenkins_lookup3": "JenkinsLookup3",
        "pcodec": "PCodec",
        "packbits": "PackBits",
        "quantize": "Quantize",
        "shuffle": "Shuffle",
        "zlib": "Zlib",
        "zstd": "Zstd",
    }
    script = f"""
{imports}
import zarr.codecs as codecs
import zarr.codecs.numcodecs as numcodecs
from zarr.registry import _codec_registries, _register_builtin_codecs, get_codec_class

for name, class_name in {builtin!r}.items():
    cls = getattr(codecs, class_name)
    assert get_codec_class(name) is cls, name
    assert _codec_registries[name][f'{{cls.__module__}}.{{cls.__qualname__}}'] is cls, name
for name, class_name in {numcodecs!r}.items():
    cls = getattr(numcodecs, class_name)
    key = f'numcodecs.{{name}}'
    assert get_codec_class(key) is cls, key
    assert _codec_registries[key][f'zarr.codecs.numcodecs.{{class_name}}'] is cls, key
snapshot = {{key: dict(value) for key, value in _codec_registries.items()}}
_register_builtin_codecs()
assert snapshot == {{key: dict(value) for key, value in _codec_registries.items()}}
"""
    completed = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr


def test_builtin_codec_bootstrap_preserves_custom_registration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Running bootstrap again must not replace user-provided implementations."""
    from zarr.codecs import BytesCodec
    from zarr.registry import Registry, _codec_registries, _register_builtin_codecs, register_codec

    class CustomBytesCodec(BytesCodec):
        pass

    monkeypatch.setitem(
        _codec_registries["bytes"], "zarr.codecs.bytes.BytesCodec", CustomBytesCodec
    )
    monkeypatch.setitem(_codec_registries, "custom_builtin_test", Registry())
    register_codec("custom_builtin_test", CustomBytesCodec)
    before = {name: dict(registry) for name, registry in _codec_registries.items()}

    _register_builtin_codecs()

    assert before == {name: dict(registry) for name, registry in _codec_registries.items()}
    assert get_codec_class("custom_builtin_test") is CustomBytesCodec


def test_builtin_codec_bootstrap_preserves_lazy_entrypoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zarr.codecs import BytesCodec
    from zarr.registry import Registry, _codec_registries, _register_builtin_codecs

    name = "custom_entrypoint_test"
    registry: Registry[BytesCodec] = Registry()
    registry.lazy_load_list.append(
        EntryPoint(name=name, value="zarr.codecs.bytes:BytesCodec", group="zarr.codecs")
    )
    monkeypatch.setitem(_codec_registries, name, registry)

    _register_builtin_codecs()

    assert get_codec_class(name) is BytesCodec
    assert registry.lazy_load_list == []


@pytest.fixture
def unregistered_v3_codec(monkeypatch: pytest.MonkeyPatch) -> str:
    """Guarantee a Zarr format 3 codec name resolves to nothing.

    The registry is entry-point driven, so a name the hint table advertises resolves for real
    in any environment where the advertised package happens to be installed.
    """
    name = "n5_default"
    monkeypatch.setitem(zarr.registry._codec_registries, name, zarr.registry.Registry())
    return name


@pytest.fixture
def unregistered_v2_codec(monkeypatch: pytest.MonkeyPatch) -> str:
    """As above, for a numcodecs codec id."""
    codec_id = "wavpack"
    monkeypatch.delitem(numcodecs.registry.codec_registry, codec_id, raising=False)
    monkeypatch.delitem(numcodecs.registry.entries, codec_id, raising=False)
    return codec_id


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("n5_default", ("zarr-n5",)),
        ("gribberish", ("gribberish",)),
        ("imagecodecs_jpeg2k", ("imagecodecs-zarr", "virtual-tiff")),
        ("omfiles.pfor", ("omfiles",)),
        ("any-numcodecs.array-array", ("zarr-any-numcodecs",)),
        ("totally-made-up", ()),
    ],
)
def test_packages_for_codec_v3(name: str, expected: tuple[str, ...]) -> None:
    """Exact names and prefixes both resolve; unknown names resolve to nothing."""
    assert _packages_for_codec(name, zarr_format=3) == expected


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("wavpack", ("wavpack-numcodecs",)),
        ("grib", ("kerchunk",)),
        ("zfpy", ("numcodecs[zfpy]",)),
        ("crc32c", ("numcodecs[crc32c]",)),
        ("gribscan.rawgrib", ("gribscan",)),
        ("imagecodecs_jpeg2k", ("imagecodecs-numcodecs",)),
        ("totally-made-up", ()),
    ],
)
def test_packages_for_numcodec_v2(name: str, expected: tuple[str, ...]) -> None:
    """Zarr format 2 codec ids resolve against the numcodecs table."""
    assert _packages_for_codec(name, zarr_format=2) == expected


def test_packages_for_codec_is_format_specific() -> None:
    """The same name can mean different packages in each format's registry."""
    assert _packages_for_codec("imagecodecs_jpeg2k", zarr_format=3) == (
        "imagecodecs-zarr",
        "virtual-tiff",
    )
    assert _packages_for_codec("imagecodecs_jpeg2k", zarr_format=2) == ("imagecodecs-numcodecs",)
    # `crc32c` is a codec zarr implements in format 3, so only format 2 gets a hint for it.
    assert _packages_for_codec("crc32c", zarr_format=3) == ()


def test_missing_codec_message_with_known_packages() -> None:
    """The message names the codec, the docs page, and every known package."""
    msg = _missing_codec_message("n5_default", zarr_format=3)
    assert msg == (
        "An implementation for codec 'n5_default' is not available. Register one explicitly "
        f"using the codec registry (see {_ZARR_CODEC_DOCS_URL}), or install a Python package "
        "that registers a codec implementation with zarr. Known packages supporting this "
        "codec: zarr-n5."
    )


def test_missing_codec_message_without_known_packages() -> None:
    """With no known package we still explain how to register one by hand."""
    msg = _missing_codec_message("totally-made-up", zarr_format=3)
    assert msg == (
        "An implementation for codec 'totally-made-up' is not available. Register one "
        f"explicitly using the codec registry (see {_ZARR_CODEC_DOCS_URL}), or install a "
        "Python package that registers a codec implementation with zarr."
    )
    assert "Known packages" not in msg


def test_missing_codec_message_for_zarr_format_2() -> None:
    """Format 2 codecs live in the numcodecs registry, so the message must say so."""
    msg = _missing_codec_message("wavpack", zarr_format=2)
    assert msg == (
        "An implementation for codec 'wavpack' is not available. Register one explicitly "
        f"using the codec registry (see {_NUMCODECS_CODEC_DOCS_URL}), or install a Python "
        "package that registers a codec implementation with numcodecs. Known packages "
        "supporting this codec: wavpack-numcodecs."
    )


def test_no_prefix_shadows_another_prefix() -> None:
    """First-match prefix lookup is only deterministic while no prefix contains another."""
    for table in (_CODEC_PACKAGE_PREFIXES, _NUMCODEC_PACKAGE_PREFIXES):
        for a in table:
            for b in table:
                assert a == b or not a.startswith(b)


def test_mapping_does_not_shadow_builtin_codecs() -> None:
    """A codec zarr implements itself must never appear in the format 3 hint table."""
    import zarr.codecs  # noqa: F401  (importing registers the built-in codecs)
    from zarr.registry import _codec_registries

    # Select on the implementing class's module rather than on "is this registry non-empty":
    # a third-party entry-point codec lazy-loaded by an earlier test would otherwise show up
    # here and fail the assertion even though it shadows nothing.
    implemented = {
        name
        for name, reg in _codec_registries.items()
        if any(cls.__module__.startswith("zarr.") for cls in reg.values())
    }
    assert implemented, "expected importing zarr.codecs to populate the registry"
    assert not (implemented & set(_CODEC_PACKAGES))
    for prefix in _CODEC_PACKAGE_PREFIXES:
        assert not any(name.startswith(prefix) for name in implemented)


def test_get_codec_class_unknown_raises_with_package_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unregistered codec with a known package names that package in the error."""
    from collections import defaultdict

    monkeypatch.setattr(zarr.registry, "_codec_registries", defaultdict(zarr.registry.Registry))
    with pytest.raises(UnknownCodecError, match="Known packages supporting this codec: zarr-n5"):
        get_codec_class("n5_default")


def test_get_codec_class_unknown_raises_without_package_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unregistered codec we know nothing about still explains manual registration."""
    from collections import defaultdict

    monkeypatch.setattr(zarr.registry, "_codec_registries", defaultdict(zarr.registry.Registry))
    with pytest.raises(UnknownCodecError, match="An implementation for codec 'nope' is not"):
        get_codec_class("nope")


def test_unknown_codec_error_is_exported() -> None:
    """UnknownCodecError is public API now that we tell users to catch it."""
    import zarr.errors

    assert "UnknownCodecError" in zarr.errors.__all__


def test_get_numcodec_unknown_raises_with_package_hint(unregistered_v2_codec: str) -> None:
    """A Zarr format 2 codec id we don't have names the package that provides it."""
    with pytest.raises(
        UnknownCodecError, match="Known packages supporting this codec: wavpack-numcodecs"
    ):
        get_numcodec({"id": unregistered_v2_codec})


def test_get_numcodec_unknown_points_at_numcodecs_registry() -> None:
    """The Zarr format 2 message links the numcodecs registry, not zarr's extending guide."""
    with pytest.raises(UnknownCodecError) as excinfo:
        get_numcodec({"id": "definitely-not-a-real-codec"})
    assert _NUMCODECS_CODEC_DOCS_URL in str(excinfo.value)
    assert _ZARR_CODEC_DOCS_URL not in str(excinfo.value)


def test_get_numcodec_known_codec_still_works() -> None:
    """The happy path is untouched."""
    from numcodecs import GZip

    assert get_numcodec({"id": "gzip", "level": 2}) == GZip(level=2)  # type: ignore[typeddict-unknown-key]


def test_get_numcodec_without_an_id_keeps_the_numcodecs_error() -> None:
    """With no codec id there is nothing to look up, so numcodecs' own error stands."""
    # Not asserting on numcodecs' exception class: it only gained a dedicated
    # `numcodecs.errors.UnknownCodecError` in 0.15.1, and zarr supports numcodecs >= 0.14.
    with pytest.raises(ValueError, match="codec not available") as excinfo:
        get_numcodec({"level": 2})  # type: ignore[typeddict-item,typeddict-unknown-key]
    assert not isinstance(excinfo.value, UnknownCodecError)


def test_get_numcodec_does_not_relabel_a_bad_configuration() -> None:
    """A registered codec rejecting its config is not a missing codec.

    Telling the user to install a package they already have would be the same misleading
    error this module exists to remove, pointing the other way.
    """
    with pytest.raises(ValueError, match="keepbits must be zero or positive") as excinfo:
        get_numcodec({"id": "bitround", "keepbits": -1})  # type: ignore[typeddict-unknown-key]
    assert not isinstance(excinfo.value, UnknownCodecError)
    assert str(excinfo.value) == "keepbits must be zero or positive"


@pytest.mark.parametrize("via", ["zarr", "numcodecs"])
def test_get_numcodec_does_not_relabel_a_missing_inner_codec(via: str) -> None:
    """A wrapper codec failing on an inner codec must not be blamed on the outer id.

    The outer id is registered, so relabelling it would advertise a package the user has
    already installed. Covers both routes a real wrapper takes to resolve its inner codec:
    zarr's ``get_numcodec`` and numcodecs' own ``get_codec``.
    """
    import numcodecs.registry
    from numcodecs.abc import Codec

    resolve = get_numcodec if via == "zarr" else numcodecs.registry.get_codec

    class WrapperCodec(Codec):  # type: ignore[misc]
        codec_id = "test_wrapper"

        @classmethod
        def from_config(cls, config: dict[str, object]) -> WrapperCodec:
            resolve({"id": "some-missing-inner-codec"})
            return cls()

        def encode(self, buf: object) -> object:
            return buf

        def decode(self, buf: object, out: object = None) -> object:
            return buf

    numcodecs.registry.register_codec(WrapperCodec, codec_id="test_wrapper")
    try:
        with pytest.raises(ValueError, match="some-missing-inner-codec") as excinfo:
            get_numcodec({"id": "test_wrapper"})
        assert "test_wrapper" not in str(excinfo.value)
    finally:
        numcodecs.registry.codec_registry.pop("test_wrapper", None)


@pytest.mark.parametrize(
    ("data", "message"),
    [("abc", "dictionary update sequence"), (["ab"], "codec not available")],
)
def test_get_numcodec_non_mapping_input_still_raises_value_error(
    data: object, message: str
) -> None:
    """Input that is not a mapping must reach numcodecs rather than raising AttributeError.

    Reading ``id`` off the input unconditionally turned numcodecs' ValueError into an
    AttributeError, which is not a ValueError and so escaped handlers that caught it. Both
    params end in a ValueError from numcodecs, by different routes: ``"abc"`` fails
    ``dict(config)`` coercion, while ``["ab"]`` coerces to ``{"a": "b"}`` and then has no id.
    """
    with pytest.raises(ValueError, match=message):
        get_numcodec(data)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("imagecodecs_jpeg2k", ("imagecodecs-zarr", "virtual-tiff")),
        ("imagecodecs_jpeg8", ("virtual-tiff",)),
        ("imagecodecs_jetraw", ("virtual-tiff",)),
        ("imagecodecs_jpegls", ("imagecodecs-zarr",)),
        ("imagecodecs_avif", ("imagecodecs-zarr",)),
        ("imagecodecs_blosc", ("imagecodecs-zarr",)),
        ("imagecodecs_lzma", ("imagecodecs-zarr",)),
        ("imagecodecs_wavpack", ("imagecodecs-zarr",)),
        ("imagecodecs_zstd1", ("imagecodecs-zarr",)),
        ("imagecodecs_not_a_codec", ()),
    ],
)
def test_missing_imagecodec_reports_packages(
    name: str, expected: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing imagecodecs name their providers without guessing from the prefix."""
    monkeypatch.setitem(zarr.registry._codec_registries, name, zarr.registry.Registry())
    message = (
        f"An implementation for codec {name!r} is not available. Register one explicitly "
        f"using the codec registry (see {_ZARR_CODEC_DOCS_URL}), or install a Python package "
        "that registers a codec implementation with zarr."
    )
    if expected:
        message += f" Known packages supporting this codec: {', '.join(expected)}."
    with pytest.raises(UnknownCodecError) as excinfo:
        get_codec_class(name)
    assert str(excinfo.value) == message


def test_resolve_codec_reports_missing_codec() -> None:
    """The other public entry point into `get_codec_class` gets the message too."""
    import zarr

    with pytest.raises(UnknownCodecError, match="Known packages supporting this codec: zarr-n5"):
        zarr.create_array({}, shape=(4,), dtype="uint8", compressors=[{"name": "n5_default"}])


async def test_open_array_with_missing_v3_codec_reports_package(
    unregistered_v3_codec: str,
) -> None:
    """Opening a Zarr format 3 array naming a codec we lack points at the package."""
    store = MemoryStore()
    metadata = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": [4],
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
        "chunk_key_encoding": {"name": "default"},
        "data_type": "float64",
        "fill_value": 0.0,
        "codecs": [{"name": "bytes"}, {"name": unregistered_v3_codec}],
        "attributes": {},
    }
    await store.set(
        "zarr.json",
        default_buffer_prototype().buffer.from_bytes(json.dumps(metadata).encode()),
    )
    with pytest.raises(UnknownCodecError, match="Known packages supporting this codec: zarr-n5"):
        zarr.open_array(store=store, mode="r")


async def test_open_array_with_missing_v2_codec_reports_package(
    unregistered_v2_codec: str,
) -> None:
    """Same, for a Zarr format 2 array whose compressor id we lack."""
    store = MemoryStore()
    metadata = {
        "zarr_format": 2,
        "shape": [4],
        "chunks": [4],
        "dtype": "<f8",
        "compressor": {"id": unregistered_v2_codec},
        "fill_value": 0.0,
        "order": "C",
        "filters": None,
    }
    await store.set(
        ".zarray",
        default_buffer_prototype().buffer.from_bytes(json.dumps(metadata).encode()),
    )
    with pytest.raises(
        UnknownCodecError, match="Known packages supporting this codec: wavpack-numcodecs"
    ):
        zarr.open_array(store=store, mode="r")


def test_get_codec_class_with_unregistered_config_pin_raises_bad_config_error() -> None:
    """A config pinning an implementation that isn't registered is a config error."""
    with config.set({"codecs.bytes": "some.package.RemovedBytesCodec"}):
        with pytest.raises(BadConfigError, match="RemovedBytesCodec"):
            get_codec_class("bytes")


def test_parse_codecs_with_unregistered_config_pin_raises_bad_config_error() -> None:
    """The same, through the array-open path, and never as a bare KeyError."""
    with config.set({"codecs.bytes": "some.package.RemovedBytesCodec"}):
        with pytest.raises(BadConfigError, match="RemovedBytesCodec"):
            parse_codecs([{"name": "bytes"}])


@pytest.fixture
def keyerror_codec(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> str:
    """Register a codec whose ``from_dict`` raises a KeyError and return its name.

    Parametrize indirectly with the KeyError's args tuple: ``("required_option",)`` for a
    codec that indexes its configuration directly, ``()`` for a bare ``raise KeyError``.
    """
    from zarr.codecs import BytesCodec
    from zarr.registry import register_codec

    keyerror_args: tuple[object, ...] = request.param

    class KeyErrorCodec(BytesCodec):
        @classmethod
        def from_dict(cls, data: object) -> KeyErrorCodec:
            raise KeyError(*keyerror_args)

    name = "test_keyerror"
    monkeypatch.setitem(zarr.registry._codec_registries, name, zarr.registry.Registry())
    register_codec(name, KeyErrorCodec)
    return name


@pytest.mark.parametrize(
    ("keyerror_codec", "expected_message"),
    [
        (
            ("required_option",),
            "KeyError 'required_option' while parsing the configuration for codec 'test_keyerror'.",
        ),
        ((), "KeyError while parsing the configuration for codec 'test_keyerror'."),
    ],
    indirect=["keyerror_codec"],
    ids=["with_key", "argless"],
)
def test_parse_codecs_converts_keyerror_from_from_dict(
    keyerror_codec: str, expected_message: str
) -> None:
    """A KeyError out of a codec's from_dict becomes a MetadataValidationError naming the codec.

    A bare KeyError out of metadata parsing is caught by the array-then-group fallback in
    `zarr.api.asynchronous.open`, which then reports an unrelated group error. The KeyError
    may carry no arguments, in which case the message simply omits the key.
    """
    from zarr.errors import MetadataValidationError

    with pytest.raises(MetadataValidationError) as excinfo:
        parse_codecs([{"name": keyerror_codec, "configuration": {}}])
    assert str(excinfo.value) == expected_message
    assert isinstance(excinfo.value.__cause__, KeyError)


@pytest.mark.parametrize("keyerror_codec", [()], indirect=True, ids=["argless"])
async def test_open_with_argless_keyerror_codec_raises_value_error(keyerror_codec: str) -> None:
    """`zarr.open` on an array whose codec raises a bare KeyError reports the codec, not IndexError.

    An argless KeyError must propagate as a MetadataValidationError naming the codec.
    Opening still fails because the codec configuration could not be parsed.
    """
    from zarr.errors import MetadataValidationError

    store = MemoryStore()
    metadata = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": [4],
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
        "chunk_key_encoding": {"name": "default"},
        "data_type": "float64",
        "fill_value": 0.0,
        "codecs": [{"name": keyerror_codec}],
        "attributes": {},
    }
    await store.set(
        "zarr.json",
        default_buffer_prototype().buffer.from_bytes(json.dumps(metadata).encode()),
    )
    with pytest.raises(MetadataValidationError, match=keyerror_codec):
        zarr.open(store=store, mode="r")
