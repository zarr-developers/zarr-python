from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any, Literal, Self, TypedDict, cast

import numpy as np

from zarr.abc.codec import BaseCodec, CodecPipeline
from zarr.core.common import (
    MemoryOrder,
    parse_bool,
    parse_fill_value,
    parse_int,
    parse_order,
    parse_shapelike,
)
from zarr.core.config import config as zarr_config

if TYPE_CHECKING:
    from typing import NotRequired

    from zarr.abc.codec import Codec
    from zarr.core.buffer import BufferPrototype
    from zarr.core.dtype.wrapper import TBaseDType, TBaseScalar, ZDType


class CodecClassMap(Mapping[str, "type[Codec]"]):
    """
    An immutable, hashable mapping from codec names to the classes that implement them.

    `ArrayConfig.codec_class_map` holds one. It lists overrides only: a codec name that is
    not in it resolves through the codec registry (`zarr.registry.get_codec_class`).

    Parameters
    ----------
    data : Mapping[str, type[Codec]]
        The codec classes, by codec name. The mapping is copied.

    Raises
    ------
    TypeError
        If a key is not a string or a value is not a codec class.
    """

    _data: dict[str, type[Codec]]
    _hash: int

    def __init__(self, data: Mapping[str, type[Codec]]) -> None:
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected a mapping of codec names to codec classes. Got {data!r}.")
        # The annotation is what callers should pass; check what they did pass.
        for name, codec_cls in cast("Mapping[object, object]", data).items():
            if not isinstance(name, str):
                raise TypeError(f"Expected a codec name (a string). Got {name!r}.")
            if not (isinstance(codec_cls, type) and issubclass(codec_cls, BaseCodec)):
                raise TypeError(f"Expected a codec class for codec {name!r}. Got {codec_cls!r}.")
        self._data = dict(data)
        # `ArraySpec` hashes its config, which holds this map, on hot paths.
        self._hash = hash(frozenset(self._data.items()))

    def __getitem__(self, name: str) -> type[Codec]:
        return self._data[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __hash__(self) -> int:
        return self._hash

    def __reduce__(self) -> tuple[type[Self], tuple[dict[str, type[Codec]]]]:
        # Class hashes differ between processes, so unpickling recomputes the hash.
        return (type(self), (self._data,))

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._data!r})"


def parse_codec_pipeline_class(data: object) -> type[CodecPipeline] | None:
    """
    Check that `data` is `None` or a `CodecPipeline` subclass, and return it.
    """
    if data is None or (isinstance(data, type) and issubclass(data, CodecPipeline)):
        return data
    raise TypeError(f"Expected None or a CodecPipeline subclass. Got {data!r}.")


class ArrayConfigParams(TypedDict):
    """
    A TypedDict model of the attributes of an ArrayConfig class, but with no required fields.
    This allows for partial construction of an ArrayConfig, with the assumption that the unset
    keys will be taken from a global configuration.
    """

    order: NotRequired[MemoryOrder]
    write_empty_chunks: NotRequired[bool]
    read_missing_chunks: NotRequired[bool]
    sharding_coalesce_max_gap_bytes: NotRequired[int]
    sharding_coalesce_max_bytes: NotRequired[int]
    codec_class_map: NotRequired[Mapping[str, type[Codec]]]
    codec_pipeline_class: NotRequired[type[CodecPipeline] | None]


ArrayConfigKey = Literal[
    "order",
    "write_empty_chunks",
    "read_missing_chunks",
    "sharding_coalesce_max_gap_bytes",
    "sharding_coalesce_max_bytes",
    "codec_class_map",
    "codec_pipeline_class",
]

ZARR_CONFIG_ARRAY_KEYS: tuple[ArrayConfigKey, ...] = (
    "order",
    "write_empty_chunks",
    "read_missing_chunks",
    "sharding_coalesce_max_gap_bytes",
    "sharding_coalesce_max_bytes",
)
"""The `ArrayConfig` fields whose default comes from the `array` namespace of `zarr.config`.
The other fields default to their `ArrayConfig.__init__` defaults."""


@dataclass(frozen=True)
class ArrayConfig:
    """
    A model of the runtime configuration of an array.

    Parameters
    ----------
    order : MemoryOrder
        The memory layout of the arrays returned when reading data from the store.
    write_empty_chunks : bool
        If True, empty chunks will be written to the store.
    read_missing_chunks : bool
        If True, missing chunks will be filled with the array's fill value on read.
        If False, reading missing chunks will raise a ``ChunkNotFoundError``.
    sharding_coalesce_max_gap_bytes : int
        When reading multiple chunks from the same shard, nearby byte ranges
        separated by no more than this many bytes are coalesced into a single
        request to the store.
    sharding_coalesce_max_bytes : int
        Requests will not be coalesced if doing so would exceed this byte size.
    codec_class_map : CodecClassMap
        Classes for codecs, by codec name. The codecs of a Zarr format 3 array that the map
        names are instances of the classes it maps them to, whether the array is created,
        opened, or given this config by `with_config`: a codec read from the stored metadata
        is read with the mapped class, and a codec object of any other class (a subclass of
        the mapped class included) is read again from its JSON form with the mapped class.
        A codec read again loses the settings that are not in that form (such as the
        sharding codec's `subchunk_write_order`), and the codecs nested in its configuration
        are read again through the codec registry, which raises if the registry has no
        class for one of them. Codecs the map does not name resolve through the codec
        registry when read, and codec objects the map does not name are kept as they are.
        The map does not reach codecs nested in another codec's configuration (such as the
        inner codecs of sharding), nor Zarr format 2 arrays, whose codecs come from numcodecs.
    codec_pipeline_class : type[CodecPipeline] | None
        The class of the array's codec pipeline. If `None`, the class named by
        `codec_pipeline.path` in `zarr.config` is used. The sharding codec builds the
        pipelines for its inner chunks with the class `zarr.config` names.
    """

    order: MemoryOrder
    write_empty_chunks: bool
    read_missing_chunks: bool
    sharding_coalesce_max_gap_bytes: int
    sharding_coalesce_max_bytes: int
    codec_class_map: CodecClassMap
    codec_pipeline_class: type[CodecPipeline] | None

    def __init__(
        self,
        order: MemoryOrder,
        write_empty_chunks: bool,
        *,
        read_missing_chunks: bool = True,
        sharding_coalesce_max_gap_bytes: int = 1 << 20,  # 1 MiB
        sharding_coalesce_max_bytes: int = 16 << 20,  # 16 MiB
        codec_class_map: Mapping[str, type[Codec]] | None = None,
        codec_pipeline_class: type[CodecPipeline] | None = None,
    ) -> None:
        order_parsed = parse_order(order)
        write_empty_chunks_parsed = parse_bool(write_empty_chunks)
        read_missing_chunks_parsed = parse_bool(read_missing_chunks)
        sharding_coalesce_max_gap_bytes_parsed = parse_int(sharding_coalesce_max_gap_bytes)
        sharding_coalesce_max_bytes_parsed = parse_int(sharding_coalesce_max_bytes)
        codec_class_map_parsed = CodecClassMap({} if codec_class_map is None else codec_class_map)
        codec_pipeline_class_parsed = parse_codec_pipeline_class(codec_pipeline_class)

        object.__setattr__(self, "order", order_parsed)
        object.__setattr__(self, "write_empty_chunks", write_empty_chunks_parsed)
        object.__setattr__(self, "read_missing_chunks", read_missing_chunks_parsed)
        object.__setattr__(
            self, "sharding_coalesce_max_gap_bytes", sharding_coalesce_max_gap_bytes_parsed
        )
        object.__setattr__(self, "sharding_coalesce_max_bytes", sharding_coalesce_max_bytes_parsed)
        object.__setattr__(self, "codec_class_map", codec_class_map_parsed)
        object.__setattr__(self, "codec_pipeline_class", codec_pipeline_class_parsed)

    @classmethod
    def from_dict(cls, data: ArrayConfigParams) -> Self:
        """
        Create an ArrayConfig from a dict. The keys of that dict are a subset of the
        attributes of the ArrayConfig class. Any keys in `ZARR_CONFIG_ARRAY_KEYS` missing from
        that dict will be set to the values in the `array` namespace of `zarr.config`; the
        others take their `ArrayConfig.__init__` defaults. Keys that are not attributes of the
        ArrayConfig class raise a `TypeError`.
        """
        unknown = set(data) - {f.name for f in fields(ArrayConfig)}
        if unknown:
            raise TypeError(
                f"Unknown array config keys: {sorted(unknown)}. "
                f"Valid keys are {[f.name for f in fields(ArrayConfig)]}."
            )
        kwargs_out: ArrayConfigParams = {}
        for f in fields(ArrayConfig):
            field_name = cast("ArrayConfigKey", f.name)
            if field_name in data:
                kwargs_out[field_name] = data[field_name]
            elif field_name in ZARR_CONFIG_ARRAY_KEYS:
                kwargs_out[field_name] = zarr_config.get(f"array.{field_name}")
        return cls(**kwargs_out)

    def to_dict(self) -> ArrayConfigParams:
        """
        Serialize an instance of this class to a dict.
        """
        return {
            "order": self.order,
            "write_empty_chunks": self.write_empty_chunks,
            "read_missing_chunks": self.read_missing_chunks,
            "sharding_coalesce_max_gap_bytes": self.sharding_coalesce_max_gap_bytes,
            "sharding_coalesce_max_bytes": self.sharding_coalesce_max_bytes,
            "codec_class_map": dict(self.codec_class_map),
            "codec_pipeline_class": self.codec_pipeline_class,
        }


ArrayConfigLike = ArrayConfig | ArrayConfigParams


def parse_array_config(data: ArrayConfigLike | None) -> ArrayConfig:
    """
    Convert various types of data to an ArrayConfig.
    """
    if data is None:
        return ArrayConfig.from_dict({})
    elif isinstance(data, ArrayConfig):
        return data
    else:
        return ArrayConfig.from_dict(data)


@dataclass(frozen=True, eq=False)
class ArraySpec:
    shape: tuple[int, ...]
    dtype: ZDType[TBaseDType, TBaseScalar]
    fill_value: Any
    config: ArrayConfig
    prototype: BufferPrototype

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: ZDType[TBaseDType, TBaseScalar],
        fill_value: Any,
        config: ArrayConfig,
        prototype: BufferPrototype,
    ) -> None:
        shape_parsed = parse_shapelike(shape)
        fill_value_parsed = parse_fill_value(fill_value)

        object.__setattr__(self, "shape", shape_parsed)
        object.__setattr__(self, "dtype", dtype)
        object.__setattr__(self, "fill_value", fill_value_parsed)
        object.__setattr__(self, "config", config)
        object.__setattr__(self, "prototype", prototype)

    def _key(self) -> tuple[object, ...]:
        """Returns the tuple used for equality/hash identity."""
        fill_value = self.fill_value
        if isinstance(fill_value, np.generic):
            # fill_values should be byte-identical, otherwise they correspond to different values in memory / on disk.
            # Importantly, this ensures np.nan == np.nan, NaT == NaT, and -0.0 != 0.0.
            # It also fixes np.void fill_values being unhashable (#3054).
            fill_value = fill_value.tobytes()
        return (self.shape, self.dtype, fill_value, self.config, self.prototype)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ArraySpec):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def order(self) -> MemoryOrder:
        return self.config.order
