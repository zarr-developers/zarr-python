"""zarr-python's verdict on the array documents zarr-metadata's strategies draw.

zarr-metadata's strategies draw documents that the spec allows. Each codec in them
is drawn for the data type and the chunk the codecs before it hand on, so new codecs
and nestings are covered as soon as zarr-metadata defines them.

zarr-python refuses one kind of valid document on purpose: one whose fill value the
codecs cannot encode, because an unwritten chunk holds the fill value. The test decides
which documents those are by encoding a chunk that holds the fill value. A document
refused although its fill value encodes, or accepted although it does not, is a bug.

The codecs themselves are the reference, so a codec that is wrong in the same way when
it encodes a chunk and when it encodes the fill value is not caught here.

`_DIVERGENCES` lists the known divergences from the spec. The strategies here leave out
each one they can, and a strict xfail test below pins each one, so that fixing it fails
that test and prompts removing the exclusion.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import warnings
from functools import partial
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import pytest

# Not installed in the `min_deps` env: see the `conformance` dependency group.
pytest.importorskip("zarr_metadata.testing")

from hypothesis import event, given, reject, settings
from hypothesis import strategies as st
from zarr_metadata.definition import canonical_of, resolve
from zarr_metadata.testing.strategies import (
    DEFAULT_STRATEGIES,
    ChunkGridStrategy,
    array_documents,
)
from zarr_metadata.v3.chunk_grid import RECTILINEAR_CHUNK_GRID
from zarr_metadata.v3.codec import CAST_VALUE_CODEC
from zarr_metadata.v3.data_type import RAW_BYTES_DATA_TYPE
from zarr_metadata.v3.definition import (
    CORE_AND_EXTENSIONS_CONTEXT,
    ChunkGridDefinition,
    CodecDefinition,
    DataTypeDefinition,
)

import zarr
from zarr.abc.codec import ArrayArrayCodec, SupportsSyncCodec
from zarr.core.array_spec import ArrayConfig, ArraySpec
from zarr.core.buffer import default_buffer_prototype
from zarr.core.dtype import get_data_type_from_json, get_data_type_from_native_dtype
from zarr.core.metadata.v3 import ArrayV3Metadata, parse_codecs

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from zarr_metadata.testing.strategies import Configurations, Strategies

_HAS_CAST_VALUE_RS: Final = importlib.util.find_spec("cast_value_rs") is not None

_DIVERGENCES: Final = {
    "data type spellings": (
        "A data type written as an object, such as `{'name': 'int8'}` or one with "
        "`must_understand`, is refused. Data types are written in their simplest spelling."
    ),
    "raw bits": "The core `r*` data types are not implemented. None are drawn.",
    "sharding behind transpose": (
        "A sharding codec after a `transpose` is validated against the untransposed "
        "chunk. No document with a transpose that moves an axis before one is tested."
    ),
    "cast_value hex scalar map": (
        "A `scalar_map` entry that writes a float as a hex string is refused while a value "
        "is cast, whether or not the entry maps that value. Encoding the fill value fails "
        "the same way, so the property does not see it. Not excluded."
    ),
    "expanded rectilinear runs": (
        "zarr-python expands each run-length pair of rectilinear edges into a list, so a "
        "valid run of many chunks exhausts memory. No grid listing more than "
        "`_MAX_LISTED_CHUNKS` chunks along an axis is drawn."
    ),
}

_MAX_LISTED_CHUNKS: Final = 10_000


def _listed_chunks(dimension: Any) -> int:
    """How many chunks a dimension's edges list, counting each run; 0 for a bare length."""
    if isinstance(dimension, int):
        return 0
    return sum(edge[1] if isinstance(edge, tuple | list) else 1 for edge in dimension)


def _readable(configuration: Mapping[str, Any]) -> bool:
    """Whether zarr-python reads the rectilinear grid without a known divergence."""
    return all(
        _listed_chunks(dimension) <= _MAX_LISTED_CHUNKS
        for dimension in configuration["chunk_shapes"]
    )


def _readable_grids(
    configurations: Callable[[tuple[int, ...] | None, Strategies], Configurations],
    shape: tuple[int, ...] | None,
    strategies: Strategies,
) -> Configurations:
    return configurations(shape, strategies).filter(_readable)


def _supported(strategies: Strategies) -> Strategies:
    """`strategies` without the known divergences in `_DIVERGENCES`."""
    out = {
        definition: strategy
        for definition, strategy in strategies.items()
        if definition is not RAW_BYTES_DATA_TYPE
        and (_HAS_CAST_VALUE_RS or definition is not CAST_VALUE_CODEC)
    }
    grid_strategy = out.get(RECTILINEAR_CHUNK_GRID)
    if isinstance(grid_strategy, ChunkGridStrategy):
        out[RECTILINEAR_CHUNK_GRID] = dataclasses.replace(
            grid_strategy, configurations=partial(_readable_grids, grid_strategy.configurations)
        )
    return out


_VALUE_DATA_TYPES: Final = frozenset(
    {"int8", "uint8", "int16", "uint16", "int32", "uint32", "float32", "float64"}
)
_VALUE_CODECS: Final = frozenset(
    {"bytes", "cast_value", "scale_offset", "sharding_indexed", "transpose"}
)


def _value_transforming(strategies: Strategies) -> Strategies:
    """Integer and float data types, regular grids, and the codecs that change values.

    In this slice a fill value is often one the codecs cannot encode, which is where
    zarr-python's one deliberate refusal is decided.
    """
    return {
        definition: strategy
        for definition, strategy in strategies.items()
        if not (
            isinstance(definition, DataTypeDefinition) and definition.name not in _VALUE_DATA_TYPES
        )
        and not (isinstance(definition, CodecDefinition) and definition.name not in _VALUE_CODECS)
        and not (isinstance(definition, ChunkGridDefinition) and definition.name != "regular")
    }


_DOCUMENTS: Final = {
    "every-definition": array_documents(strategies=_supported(DEFAULT_STRATEGIES)),
    "value-transforming": array_documents(
        shapes=st.lists(st.integers(1, 16), min_size=1, max_size=2).map(tuple),
        strategies=_value_transforming(_supported(DEFAULT_STRATEGIES)),
    ),
}


def _codec_name(codec: str | Mapping[str, Any]) -> str:
    return codec if isinstance(codec, str) else codec["name"]


def _moves_an_axis(codec: str | Mapping[str, Any]) -> bool:
    if isinstance(codec, str) or codec["name"] != "transpose":
        return False
    order = codec["configuration"]["order"]
    return list(order) != sorted(order)


def _shard_behind_transpose(codecs: list[Any]) -> bool:
    """Whether a transpose that moves an axis precedes the array's own sharding codec.

    Only the array's own codecs: inside a shard, each codec is validated against the
    chunk the codecs before it leave.
    """
    return any(map(_moves_an_axis, codecs)) and "sharding_indexed" in map(_codec_name, codecs)


def _simplest_data_type(data_type: Any) -> Any:
    read, problems = resolve(data_type, DataTypeDefinition, CORE_AND_EXTENSIONS_CONTEXT)
    return json.loads(json.dumps(canonical_of(read, problems)))


def _simplest_data_types(codecs: list[Any]) -> None:
    """Write each data type a `cast_value` casts to in its simplest spelling, in place."""
    for codec in codecs:
        if _codec_name(codec) == "cast_value":
            configuration = codec["configuration"]
            configuration["data_type"] = _simplest_data_type(configuration["data_type"])
        elif _codec_name(codec) == "sharding_indexed":
            _simplest_data_types(codec["configuration"]["codecs"])
            _simplest_data_types(codec["configuration"]["index_codecs"])


def _array_array_codecs(codecs: list[Any]) -> list[ArrayArrayCodec]:
    """The codecs that transform an array on its way to bytes: the array's own, then the shards'."""
    out: list[ArrayArrayCodec] = []
    for declaration in codecs:
        if _codec_name(declaration) == "sharding_indexed":
            return out + _array_array_codecs(declaration["configuration"]["codecs"])
        (codec,) = parse_codecs([declaration])
        if isinstance(codec, ArrayArrayCodec):
            out.append(codec)
    return out


def _fill_value_encodes(document: dict[str, Any]) -> bool:
    """Whether the codecs encode a chunk of one element, the fill value."""
    data_type = get_data_type_from_json(document["data_type"], zarr_format=3)
    fill_value = data_type.from_json_scalar(document["fill_value"], zarr_format=3)
    chunk = np.full((1,) * len(document["shape"]), fill_value, dtype=data_type.to_native_dtype())
    prototype = default_buffer_prototype()
    for codec in _array_array_codecs(document["codecs"]):
        spec = ArraySpec(
            shape=chunk.shape,
            dtype=data_type,
            fill_value=chunk.reshape(-1)[0],
            config=ArrayConfig.from_dict({}),
            prototype=prototype,
        )
        evolved = codec.evolve_from_array_spec(spec)
        assert isinstance(evolved, SupportsSyncCodec)
        try:
            encoded = evolved._encode_sync(prototype.nd_buffer.from_numpy_array(chunk), spec)
        except ValueError:
            return False
        assert encoded is not None
        before, chunk = chunk, encoded.as_numpy_array()
        if chunk.dtype != before.dtype:
            data_type = get_data_type_from_native_dtype(chunk.dtype)
    return True


def _refusal(document: dict[str, Any]) -> Exception | None:
    """The error zarr-python refuses `document` with, or None if it accepts it."""
    try:
        ArrayV3Metadata.from_dict(document)
    except Exception as error:  # noqa: BLE001
        return error
    return None


# Few documents tell a right verdict from a wrong one, so the profiles' 300 examples often
# miss a bug. With 2000, each slice caught an inner chain probed with the data type's
# default scalar, and codecs re-validated against the array's own data type, for at least
# 16 of 20 random seeds.
@settings(max_examples=2000)
@pytest.mark.parametrize("slice_", list(_DOCUMENTS))
@given(data=st.data())
def test_refuses_exactly_the_fill_values_the_codecs_cannot_encode(
    slice_: str, data: st.DataObject
) -> None:
    """zarr-python refuses a document if, and only if, the codecs cannot encode its fill value."""
    # As a reader sees it: zarr-metadata draws JSON arrays as tuples.
    document = json.loads(json.dumps(data.draw(_DOCUMENTS[slice_])))
    if _shard_behind_transpose(document["codecs"]):
        reject()  # "sharding behind transpose" in _DIVERGENCES
    document["data_type"] = _simplest_data_type(document["data_type"])
    _simplest_data_types(document["codecs"])
    with warnings.catch_warnings(), zarr.config.set({"array.rectilinear_chunks": True}):
        # numpy warns when it computes with NaN and infinity.
        warnings.simplefilter("ignore")
        encodes = _fill_value_encodes(document)
        error = _refusal(document)
    event("fill value encodes" if encodes else "fill value does not encode")
    if encodes:
        assert error is None, f"zarr-python refuses a document the spec allows: {error!r}"
    else:
        assert isinstance(error, ValueError)


def _document(
    data_type: Any, fill_value: Any, codecs: list[Any], chunk_shape: tuple[int, ...] = (4,)
) -> dict[str, Any]:
    return {
        "zarr_format": 3,
        "node_type": "array",
        "shape": chunk_shape,
        "data_type": data_type,
        "fill_value": fill_value,
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": chunk_shape}},
        "chunk_key_encoding": {"name": "default"},
        "codecs": codecs,
    }


@pytest.mark.xfail(strict=True, raises=ValueError, reason=_DIVERGENCES["data type spellings"])
@pytest.mark.parametrize(
    "data_type",
    [
        {"name": "int8"},
        {"name": "int8", "configuration": {}},
        {"name": "int8", "must_understand": True},
    ],
)
def test_data_type_object_spelling(data_type: dict[str, Any]) -> None:
    ArrayV3Metadata.from_dict(_document(data_type, 0, [{"name": "bytes"}]))


@pytest.mark.xfail(strict=True, raises=ValueError, reason=_DIVERGENCES["raw bits"])
def test_raw_bits_data_type() -> None:
    ArrayV3Metadata.from_dict(_document("r16", [0, 0], [{"name": "bytes"}]))


@pytest.mark.xfail(strict=True, raises=ValueError, reason=_DIVERGENCES["sharding behind transpose"])
def test_sharding_behind_transpose() -> None:
    # The transposed chunk is (4, 2), which inner chunks of (4, 1) divide.
    sharding = {
        "name": "sharding_indexed",
        "configuration": {
            "chunk_shape": (4, 1),
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        },
    }
    transpose = {"name": "transpose", "configuration": {"order": (1, 0)}}
    ArrayV3Metadata.from_dict(_document("uint8", 0, [transpose, sharding], chunk_shape=(2, 4)))


@pytest.mark.skipif(not _HAS_CAST_VALUE_RS, reason="cast-value-rs not installed")
@pytest.mark.xfail(strict=True, raises=ValueError, reason=_DIVERGENCES["cast_value hex scalar map"])
def test_cast_value_scalar_map_hex_float() -> None:
    cast = {
        "name": "cast_value",
        "configuration": {
            "data_type": "float32",
            "scalar_map": {"encode": [[1, "0x7fc00000"]]},
        },
    }
    ArrayV3Metadata.from_dict(
        _document("uint8", 0, [cast, {"name": "bytes", "configuration": {"endian": "little"}}])
    )


@pytest.mark.xfail(
    strict=True, raises=MemoryError, reason=_DIVERGENCES["expanded rectilinear runs"]
)
def test_rectilinear_run_is_not_expanded() -> None:
    """A run of 2**62 chunks of length 2 is read without listing them."""
    document = _document("uint8", 0, [{"name": "bytes"}], chunk_shape=(2**63 - 1,))
    document["chunk_grid"] = {
        "name": "rectilinear",
        "configuration": {"kind": "inline", "chunk_shapes": [[[2, 2**62]]]},
    }
    with zarr.config.set({"array.rectilinear_chunks": True}):
        ArrayV3Metadata.from_dict(document)
