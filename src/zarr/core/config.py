"""
Typed configuration for zarr.

The module exposes a single `config` object (a `ZarrConfigManager` instance) that
holds all runtime settings.  Values can be read, overridden, and restored through a
simple string-key API:

- `config.get(key)` — read a dotted-key value (e.g. `config.get("async.concurrency")`).
- `config.set({key: value})` — permanent override; also usable as a context manager to
  restore the previous state on exit.
- `config.reset()` — rebuild from defaults + environment.
- `config.refresh()` — alias for `reset`; called by the registry after env changes.
- `config.defaults` — nested dict of built-in default values.
- `config.enable_gpu()` — switch buffer/ndbuffer to GPU implementations.

Environment variables use the `ZARR_` prefix and `__` for nesting:

```bash
export ZARR_CODECS__BYTES="your.module.NewBytesCodec"
```

Programmatic override:

```python
from your.module import NewBytesCodec
from zarr.core.config import config

config.set({"codecs.bytes": "your.module.NewBytesCodec"})
```

For selecting custom implementations of codecs, pipelines, buffers, and ndbuffers,
register the implementation in the registry first, then set the path via `config.set`.
"""

from __future__ import annotations

import difflib
import os
import threading
import warnings
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, fields, is_dataclass, replace
from types import MappingProxyType
from typing import Any, Literal, Self, TypedDict, cast, get_type_hints, overload

from donfig.config_obj import canonical_name

from zarr.core.json_parse import parse_field
from zarr.errors import ZarrDeprecationWarning, ZarrUserWarning

DEFAULT_CODECS: dict[str, str] = {
    "blosc": "zarr.codecs.blosc.BloscCodec",
    "gzip": "zarr.codecs.gzip.GzipCodec",
    "zstd": "zarr.codecs.zstd.ZstdCodec",
    "bytes": "zarr.codecs.bytes.BytesCodec",
    "endian": "zarr.codecs.bytes.BytesCodec",
    "crc32c": "zarr.codecs.crc32c_.Crc32cCodec",
    "sharding_indexed": "zarr.codecs.sharding.ShardingCodec",
    "transpose": "zarr.codecs.transpose.TransposeCodec",
    "vlen-utf8": "zarr.codecs.vlen_utf8.VLenUTF8Codec",
    "vlen-bytes": "zarr.codecs.vlen_utf8.VLenBytesCodec",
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
    "numcodecs.jenkins_lookup3": "zarr.codecs.numcodecs.JenkinsLookup3",
    "numcodecs.pcodec": "zarr.codecs.numcodecs.PCodec",
    "numcodecs.packbits": "zarr.codecs.numcodecs.PackBits",
    "numcodecs.shuffle": "zarr.codecs.numcodecs.Shuffle",
    "numcodecs.quantize": "zarr.codecs.numcodecs.Quantize",
    "numcodecs.zlib": "zarr.codecs.numcodecs.Zlib",
    "numcodecs.zstd": "zarr.codecs.numcodecs.Zstd",
}

# Map serialized dotted-key segments to Python field names where they differ
# (Python keywords cannot be used as identifiers).
_FIELD_ALIASES: dict[str, str] = {"async": "async_"}
_SERIALIZED_NAMES: dict[str, str] = {v: k for k, v in _FIELD_ALIASES.items()}


class _ConfigNode:
    """Mixin giving the frozen config dataclasses donfig-style item access.

    donfig returned configuration subtrees as plain `dict`s, so callers could
    write `config.get("array")["order"]`.  The typed config returns dataclass
    instances instead; this mixin restores subscripting (`node["order"]`, and
    dotted `node["a.b"]`) alongside the typed attribute access (`node.order`),
    raising `KeyError` for unknown keys just like the old dicts did.

    `__slots__ = ()` keeps the subclasses fully slotted (no `__dict__`).
    """

    __slots__ = ()

    def __getitem__(self, key: str) -> object:
        # `self` is always a config node (a frozen dataclass); `get_path` walks
        # such nodes structurally, so the cast is sound.
        return get_path(cast("ZarrConfig", self), key)

    def __contains__(self, key: object) -> bool:
        # Mirror donfig's `"array" in config.get(...)` support. Only string keys
        # can resolve; a non-string (or unknown key) is simply not contained.
        if not isinstance(key, str):
            return False
        try:
            get_path(cast("ZarrConfig", self), key)
        except KeyError:
            return False
        return True

    def __iter__(self) -> Iterator[str]:
        # Yield immediate child key names (serialized), so iteration, `keys()`,
        # and `dict(node)` behave like the plain dicts donfig returned. Note this
        # deliberately does NOT make the node a `collections.abc.Mapping`: the
        # internal `isinstance(obj, Mapping)` checks must stay false for config
        # nodes so they are distinguished from the open `codecs` mapping.
        return iter(_children(self))

    def keys(self) -> list[str]:
        return _children(self)

    def __len__(self) -> int:
        return len(_children(self))


@dataclass(frozen=True, slots=True)
class ArraySettings(_ConfigNode):
    order: Literal["C", "F"] = "C"
    write_empty_chunks: bool = False
    read_missing_chunks: bool = True
    target_shard_size_bytes: int | None = None
    rectilinear_chunks: bool = False
    sharding_coalesce_max_gap_bytes: int = 1 << 20
    sharding_coalesce_max_bytes: int = 16 << 20
    # Decoding data with the pickle codec can execute arbitrary code,
    # so it must be explicitly enabled.
    allow_unsafe_pickle_decode: bool = False


@dataclass(frozen=True, slots=True)
class AsyncSettings(_ConfigNode):
    concurrency: int = 10
    timeout: float | None = None


@dataclass(frozen=True, slots=True)
class ThreadingSettings(_ConfigNode):
    max_workers: int | None = None


@dataclass(frozen=True, slots=True)
class CodecPipelineSettings(_ConfigNode):
    # FusedCodecPipeline remains opt-in via codec_pipeline.path.
    path: str = "zarr.core.codec_pipeline.BatchedCodecPipeline"
    batch_size: int = 1
    # Only read by FusedCodecPipeline; BatchedCodecPipeline ignores it.
    max_workers: int | None = None


@dataclass(frozen=True, slots=True)
class ZarrConfig(_ConfigNode):
    default_zarr_format: Literal[2, 3] = 3
    array: ArraySettings = field(default_factory=ArraySettings)
    async_: AsyncSettings = field(default_factory=AsyncSettings)
    threading: ThreadingSettings = field(default_factory=ThreadingSettings)
    json_indent: int = 2
    codec_pipeline: CodecPipelineSettings = field(default_factory=CodecPipelineSettings)
    # A plain dict (not MappingProxyType) so snapshots stay picklable /
    # deep-copyable; public read access goes through the manager's `codecs`
    # property, which wraps this in a read-only view.
    codecs: Mapping[str, str] = field(default_factory=lambda: dict(DEFAULT_CODECS))
    buffer: str = "zarr.buffer.cpu.Buffer"
    ndbuffer: str = "zarr.buffer.cpu.NDBuffer"


def make_default_config() -> ZarrConfig:
    """Return a fresh `ZarrConfig` populated with the built-in defaults."""
    return ZarrConfig()


def _resolve_field(obj: object, segment: str) -> str:
    """Translate a serialized key segment to the dataclass field name."""
    field_name = _FIELD_ALIASES.get(segment, segment)
    return cast(str, canonical_name(field_name, dict.fromkeys(_children(obj))))


def get_path(cfg: ZarrConfig, key: str) -> object:
    """Read a dotted-string key from a `ZarrConfig` snapshot.

    Raises
    ------
    KeyError
        If the key does not resolve to a value.
    """
    obj: object = cfg
    segments = key.split(".")
    for i, segment in enumerate(segments):
        if isinstance(obj, Mapping):
            # remaining segments index into an open mapping (e.g. codecs.*)
            remainder = ".".join(segments[i:])
            try:
                return obj[canonical_name(remainder, obj)]
            except KeyError:
                raise KeyError(key) from None
        # A prior segment resolved to a scalar leaf, but the key has more
        # segments — descend no further. Without this guard, `hasattr` would
        # match ordinary Python attributes/methods (e.g. `array.order.upper`
        # returning `str.upper`, or `default_zarr_format.numerator` returning
        # the int's numerator) instead of raising for the invalid key.
        if not is_dataclass(obj):
            raise KeyError(key)
        field_name = _resolve_field(obj, segment)
        if field_name not in {f.name for f in fields(obj)}:
            raise KeyError(key)
        obj = getattr(obj, field_name)
    return obj


def replace_path(cfg: ZarrConfig, key: str, value: object) -> ZarrConfig:
    """Return a new `ZarrConfig` with the dotted-string key set to ``value``."""
    segments = key.split(".")
    return cast(ZarrConfig, _replace_recursive(cfg, segments, value, key))


# `obj: Any` is load-bearing here: the function dispatches dynamically between a
# `Mapping` (codecs subtree) and a dataclass instance, and `dataclasses.replace`
# requires a dataclass-typed argument that `object` would reject.
def _replace_recursive(obj: Any, segments: list[str], value: object, key: str) -> object:
    segment = segments[0]
    if isinstance(obj, Mapping):
        remainder = ".".join(segments)
        # Plain dict (see the `codecs` field note); the manager property wraps
        # it read-only for public access.
        return {**obj, canonical_name(remainder, obj): value}
    if not is_dataclass(obj):
        # `key` tries to descend past a scalar leaf (e.g. `array.order.upper`).
        raise KeyError(key)
    field_name = _resolve_field(obj, segment)
    if field_name not in {f.name for f in fields(obj)}:
        raise KeyError(key)
    # `is_dataclass` narrows `obj` to `... | type[...]`, which `replace` rejects;
    # at runtime `obj` is always a dataclass *instance* here, so re-widen to Any.
    node: Any = obj
    child = getattr(node, field_name)
    if len(segments) == 1:
        # Refuse to overwrite a structured subtree (a nested dataclass) wholesale
        # — doing so would drop its sibling fields and break typed attribute
        # access. Set leaf keys instead. The open `codecs` mapping is not a
        # dataclass, so wholesale replacement there is still allowed.
        if is_dataclass(child):
            raise TypeError(
                f"Cannot assign to the structured config subtree {key!r} directly; "
                f"set leaf keys instead, e.g. config.set({{'{key}.<field>': ...}})."
            )
        return replace(node, **{field_name: value})
    new_child = _replace_recursive(child, segments[1:], value, key)
    return replace(node, **{field_name: new_child})


def delete_path(cfg: ZarrConfig, key: str) -> ZarrConfig:
    """Return a new `ZarrConfig` with ``key`` removed from an open mapping.

    Only keys inside an open mapping (``codecs.*``) can be deleted; structured
    fields always exist and cannot be removed. Used to undo a scoped ``set`` that
    *added* a new codec key when its ``with`` block exits.
    """
    segments = key.split(".")
    return cast("ZarrConfig", _delete_recursive(cfg, segments, key))


def _delete_recursive(obj: Any, segments: list[str], key: str) -> object:
    if isinstance(obj, Mapping):
        remainder = ".".join(segments)
        remainder = canonical_name(remainder, obj)
        return {k: v for k, v in obj.items() if k != remainder}
    if not is_dataclass(obj):
        raise KeyError(key)
    field_name = _resolve_field(obj, segments[0])
    if field_name not in {f.name for f in fields(obj)}:
        raise KeyError(key)
    node: Any = obj
    child = getattr(node, field_name)
    if len(segments) == 1:
        # a structured field can't be deleted; only open-mapping leaves can
        raise KeyError(key)
    return replace(node, **{field_name: _delete_recursive(child, segments[1:], key)})


_ROSTER_LIMIT = 10


def _children(obj: object) -> list[str]:
    """Return the immediate child key names of a config node (else an empty list)."""
    if isinstance(obj, Mapping):
        return list(obj)
    if is_dataclass(obj):
        return [_SERIALIZED_NAMES.get(f.name, f.name) for f in fields(obj)]
    return []


def _resolve_for_suggestion(cfg: ZarrConfig, key: str) -> tuple[str, list[str], str]:
    """Walk ``key`` as far as it resolves.

    Returns the deepest resolvable dotted prefix, that node's child key names,
    and the first segment that failed to resolve (the remainder is treated as a
    single key once an open mapping like ``codecs`` is reached). For
    ``"array.bogus"`` this is ``("array", [<ArraySettings fields>], "bogus")``;
    for an unknown top-level key, ``("", [<top-level keys>], <key>)``.
    """
    obj: object = cfg
    prefix = ""
    segments = key.split(".")
    for i, segment in enumerate(segments):
        if isinstance(obj, Mapping):
            # the remainder indexes into an open mapping as a single key
            return prefix, _children(obj), ".".join(segments[i:])
        if not is_dataclass(obj):
            # a prior segment resolved to a scalar leaf; nothing deeper is valid
            return prefix, _children(obj), segment
        field_name = _resolve_field(obj, segment)
        if field_name not in {f.name for f in fields(obj)}:
            return prefix, _children(obj), segment
        obj = getattr(obj, field_name)
        prefix = f"{prefix}.{segment}" if prefix else segment
    return prefix, _children(obj), ""


def _unknown_key_error(key: str, cfg: ZarrConfig) -> KeyError:
    """Build a `KeyError` for an unknown config key.

    Resolves ``key`` to the deepest valid level, then suggests the closest child
    key there if one is similar enough; otherwise lists the available keys at
    that level (capped at `_ROSTER_LIMIT`).
    """
    msg = f"{key!r} is not a valid configuration key."
    prefix, children, failed = _resolve_for_suggestion(cfg, key)
    matches = difflib.get_close_matches(failed, children, n=1) if failed != "" else []
    if len(matches) > 0:
        suggestion = f"{prefix}.{matches[0]}" if prefix != "" else matches[0]
        return KeyError(f"{msg} Did you mean {suggestion!r}?")
    if len(children) > 0:
        shown = sorted(children)
        roster = ", ".join(shown[:_ROSTER_LIMIT])
        if len(shown) > _ROSTER_LIMIT:
            roster += f", ... ({len(shown) - _ROSTER_LIMIT} more)"
        where = f" under {prefix!r}" if prefix != "" else ""
        msg = f"{msg} Valid keys{where}: {roster}."
    return KeyError(msg)


def to_nested_dict(cfg: ZarrConfig) -> dict[str, Any]:
    """Convert a `ZarrConfig` to a donfig-style nested dict (serialized keys).

    Returns a heterogeneous, JSON-like tree (nested dicts and scalars) that
    callers navigate by key, so `Any` values are appropriate here.
    """

    # `obj: Any` is also load-bearing: `dataclasses.fields` requires a
    # dataclass-typed argument that `object` would reject.
    def convert(obj: Any) -> Any:
        if isinstance(obj, Mapping):
            return dict(obj)
        if hasattr(type(obj), "__dataclass_fields__"):
            out: dict[str, Any] = {}
            for f in fields(obj):
                serialized = _SERIALIZED_NAMES.get(f.name, f.name)
                out[serialized] = convert(getattr(obj, f.name))
            return out
        return obj

    return convert(cfg)  # type: ignore[no-any-return]


def _config_value_type(cfg: ZarrConfig, key: str) -> Any:
    """Resolve a schema type, including names in the open codecs mapping."""
    node: object = cfg
    segments = key.split(".")
    for index, segment in enumerate(segments):
        if isinstance(node, Mapping):
            if not ".".join(segments[index:]):
                raise KeyError(key)
            return str
        if not is_dataclass(node):
            raise KeyError(key)
        field_name = _resolve_field(node, segment)
        hints = get_type_hints(type(node))
        if field_name not in hints:
            raise KeyError(key)
        value_type = hints[field_name]
        node = getattr(node, field_name)
    return value_type


def apply_overrides(cfg: ZarrConfig, overrides: Mapping[str, object]) -> ZarrConfig:
    """Validate and apply collected leaf values; unknown keys are errors here."""
    for key, value in overrides.items():
        value_type = _config_value_type(cfg, key)
        cfg = replace_path(cfg, key, parse_field(value, value_type, key))
    return cfg


# These names belong to other Zarr consumers, not the runtime config schema.
# Donfig reads discovery controls directly from os.environ; benchmarks read
# their cache-control flag there as well. Collection never mutates os.environ.
_ENVIRONMENT_CONTROLS = frozenset({"ZARR_CONFIG", "ZARR_ROOT_CONFIG", "ZARR_BENCHMARK_CLEAR_CACHE"})


class CollectedEnvironment(TypedDict):
    config: dict[str, str]
    controls: dict[str, str]


def collect_environment(environment: Mapping[str, str]) -> CollectedEnvironment:
    """Classify recognized ZARR_ names and warn about unknown environment names.

    Config names are derived from the schema, with an open ``codecs.*``
    namespace. Control values remain raw and are left to their owning consumer.
    Parsing and value validation happen after this stage.
    """
    result: CollectedEnvironment = {"config": {}, "controls": {}}
    schema = make_default_config()
    for name, value in environment.items():
        if not name.startswith("ZARR_"):
            continue
        if name in _ENVIRONMENT_CONTROLS:
            result["controls"][name] = value
            continue
        key = name[len("ZARR_") :].lower().replace("__", ".")
        try:
            _config_value_type(schema, key)
        except KeyError:
            warnings.warn(
                f"Unrecognized zarr environment variable {name!r} (config key {key!r}) — ignoring.",
                ZarrUserWarning,
                stacklevel=2,
            )
        else:
            result["config"][name] = value
    return result


def collect_config() -> dict[str, object]:
    """Collect known config keys through donfig, preserving parsing and precedence.

    Environment controls are recognized separately and never become config
    values. Unknown keys in external input are warned about and skipped here;
    recognized values are left for ``create_config`` to validate.
    """
    import donfig

    defaults = make_default_config()
    environment = collect_environment(os.environ)
    # Donfig merges external sources; construction supplies typed defaults.
    # Keeping defaults out also lets invalid leaf values reach our validator
    # instead of failing inside donfig's recursive merge against a scalar.
    reader = donfig.Config("zarr", env=environment["config"])
    return _collect_config_values(defaults, reader.config)


def _collect_config_values(
    schema: ZarrConfig, data: Mapping[str, object], prefix: str = ""
) -> dict[str, object]:
    """Flatten recognized namespaces, preserving malformed leaves for validation."""
    collected: dict[str, object] = {}
    for name, value in data.items():
        key = f"{prefix}.{name}" if prefix else name
        try:
            value_type = _config_value_type(schema, key)
        except KeyError:
            warnings.warn(
                f"Unrecognized zarr config key {key!r} from environment or YAML — ignoring.",
                ZarrUserWarning,
                stacklevel=2,
            )
        else:
            if isinstance(value, Mapping) and (
                is_dataclass(value_type) or key == "codecs" or key.startswith("codecs.")
            ):
                collected.update(_collect_config_values(schema, value, key))
            else:
                collected[key] = value
    return collected


def create_config(overrides: Mapping[str, object]) -> ZarrConfig:
    """Create a typed config from collected values, without reading external state."""
    return apply_overrides(make_default_config(), overrides)


def build_config() -> ZarrConfig:
    """Collect external configuration, then validate and construct the snapshot."""
    return create_config(collect_config())


_MISSING = object()


# A per-key record of how to undo a scoped `set`: (resolved_key, existed_before,
# previous_value). If the key did not exist before (a newly added `codecs.*`
# entry), it is removed on exit instead of restored.
_RestoreEntry = tuple[str, bool, object]


class _ConfigSet:
    """Context manager returned by ``ZarrConfigManager.set``.

    ``set`` applies its overrides immediately to the process-global config, so a
    bare ``config.set(...)`` is permanent and visible from every thread (donfig's
    last-writer-wins semantics). Used as a ``with`` block, the overrides are
    reverted on ``__exit__``: each key it set is restored to its previous value
    (or removed, if it was newly added), matching ``donfig``. Reverting only the
    keys it touched leaves concurrent changes to *other* keys intact.

    Note: like ``donfig``, a ``with config.set(...)`` is **not** isolated to the
    calling thread / async task — during the block the change is globally visible.
    Context-local isolation is a possible future enhancement (see gh-4101).
    """

    def __init__(self, manager: ZarrConfigManager, restore: list[_RestoreEntry]) -> None:
        self._manager = manager
        self._restore = restore

    def __enter__(self) -> Self:
        # The overrides were already applied globally by `set`; nothing to do.
        return self

    def __exit__(self, *exc: object) -> None:
        self._manager._revert(self._restore)


class ZarrConfigManager:
    """Typed, donfig-compatible configuration object."""

    def __init__(self) -> None:
        self._base: ZarrConfig = build_config()
        # Serializes read-modify-write of the process-global `_base` so
        # concurrent `set`s / reverts to different keys don't lose updates
        # (each rebuilds a whole immutable snapshot from `_base`).
        self._lock = threading.Lock()

    def __getstate__(self) -> dict[str, Any]:
        # Locks cannot be copied or pickled. Capture state under the lock, then
        # let the copy/pickle protocol process the snapshot independently.
        with self._lock:
            return {key: value for key, value in self.__dict__.items() if key != "_lock"}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._lock = threading.Lock()

    # --- state resolution -------------------------------------------------
    def _current(self) -> ZarrConfig:
        # A single process-global snapshot: a `set` (bare or scoped) is globally
        # visible, and a `with config.set(...)` reverts its keys on exit. This
        # mirrors donfig; there is no per-thread/async overlay.
        return self._base

    def _revert(self, restore: list[_RestoreEntry]) -> None:
        # Undo a scoped `set` on `with`-block exit: restore each key it touched to
        # its previous value (or remove a key it newly added), leaving concurrent
        # changes to other keys intact.
        with self._lock:
            cfg = self._base
            for resolved, existed, old in reversed(restore):
                cfg = replace_path(cfg, resolved, old) if existed else delete_path(cfg, resolved)
            self._base = cfg

    # --- typed attribute access ------------------------------------------
    @property
    def default_zarr_format(self) -> Literal[2, 3]:
        return self._current().default_zarr_format

    @property
    def array(self) -> ArraySettings:
        return self._current().array

    @property
    def async_(self) -> AsyncSettings:
        return self._current().async_

    @property
    def threading(self) -> ThreadingSettings:
        return self._current().threading

    @property
    def codec_pipeline(self) -> CodecPipelineSettings:
        return self._current().codec_pipeline

    @property
    def json_indent(self) -> int:
        return self._current().json_indent

    @property
    def codecs(self) -> Mapping[str, str]:
        # Read-only view: the underlying snapshot field is a plain dict (kept
        # picklable), but callers must not mutate a live snapshot in place.
        return MappingProxyType(self._current().codecs)

    @property
    def buffer(self) -> str:
        return self._current().buffer

    @property
    def ndbuffer(self) -> str:
        return self._current().ndbuffer

    # --- string API: get --------------------------------------------------
    @overload
    def get(self, key: Literal["default_zarr_format"]) -> Literal[2, 3]: ...
    @overload
    def get(self, key: Literal["array.order"]) -> Literal["C", "F"]: ...
    @overload
    def get(self, key: Literal["array.write_empty_chunks"]) -> bool: ...
    @overload
    def get(self, key: Literal["array.read_missing_chunks"]) -> bool: ...
    @overload
    def get(self, key: Literal["array.target_shard_size_bytes"]) -> int | None: ...
    @overload
    def get(self, key: Literal["array.rectilinear_chunks"]) -> bool: ...
    @overload
    def get(self, key: Literal["array.sharding_coalesce_max_gap_bytes"]) -> int: ...
    @overload
    def get(self, key: Literal["array.sharding_coalesce_max_bytes"]) -> int: ...
    @overload
    def get(self, key: Literal["array.allow_unsafe_pickle_decode"]) -> bool: ...
    @overload
    def get(self, key: Literal["async.concurrency"]) -> int: ...
    @overload
    def get(self, key: Literal["async.timeout"]) -> float | None: ...
    @overload
    def get(self, key: Literal["threading.max_workers"]) -> int | None: ...
    @overload
    def get(self, key: Literal["json_indent"]) -> int: ...
    @overload
    def get(self, key: Literal["codec_pipeline.path"]) -> str: ...
    @overload
    def get(self, key: Literal["codec_pipeline.batch_size"]) -> int: ...
    @overload
    def get(self, key: Literal["codec_pipeline.max_workers"]) -> int | None: ...
    @overload
    def get(self, key: Literal["buffer"]) -> str: ...
    @overload
    def get(self, key: Literal["ndbuffer"]) -> str: ...
    @overload
    # The fallback `-> Any` is deliberate: it lets `config.get("codecs", {})` be
    # used as a mapping (e.g. `.get(name)` in the registry) and supports unknown
    # keys. `object` here would force every such call site to narrow first.
    def get(self, key: str, default: object = ...) -> Any: ...

    def get(self, key: str, default: object = _MISSING) -> Any:
        resolved = self._apply_deprecation(key, raise_on_removed=False)
        if resolved is None:
            # Key was removed; treat as absent — honour the caller's default.
            if default is _MISSING:
                raise KeyError(key)
            return default
        current = self._current()
        try:
            return get_path(current, resolved)
        except KeyError:
            if default is _MISSING:
                raise _unknown_key_error(key, current) from None
            return default

    # --- string API: set --------------------------------------------------
    #
    # NOTE: `set` accepts `Mapping[str, Any]`, so — unlike `get`, which is fully
    # typed via per-key overloads — it does NOT statically validate values:
    # `config.set({"array.order": "Q"})` is not a type error; invalid values
    # surface at use sites. External values are validated by `create_config`.
    #
    # Static value typing would require an *open* TypedDict — declared structured
    # keys validated by type, PLUS arbitrary `codecs.<name>` string keys allowed
    # (PEP 728 `extra_items`/`closed`). mypy (2.x) supports PEP 728 in no syntax
    # and offers no feature flag for it. A *closed* TypedDict would instead reject
    # the open codec-selection idiom
    # `config.set({"codecs.bytes": "your.module.NewBytesCodec"})` and any
    # dynamically built `dict[str, Any]` — a backwards-compatibility regression
    # (the `codecs` namespace maps a codec name to a class path and is extended at
    # runtime by users/plugins, so its keys cannot be enumerated statically).
    # So `set` is intentionally permissive and validated at runtime: unknown
    # structured keys raise (see `replace_path`), while `codecs.*` stays writable.
    #
    # REVISIT when mypy ships PEP 728 open-TypedDict support, or if zarr adopts a
    # type checker that supports it (e.g. pyright's open/closed TypedDicts). At
    # that point `set` can take an open TypedDict for static value validation
    # while keeping `codecs.*` open.
    def set(self, updates: Mapping[str, object] | None = None, **kwargs: object) -> _ConfigSet:
        """Apply one or more config overrides.

        Accepts either a mapping of dotted keys to values, keyword arguments
        (for top-level keys), or both::

            config.set({"array.order": "F"})
            config.set(default_zarr_format=2)

        `set` validates *keys* — an unknown key raises with a suggestion — but
        does **not** validate *values*: `config.set({"array.order": "Q"})` is
        accepted, and the invalid value surfaces later at its use site rather
        than here. Static value typing is prevented by the open `codecs.*`
        namespace (see the implementation comment above). Values loaded from
        environment variables and YAML are validated by `create_config`.
        """
        all_updates: dict[str, object] = {}
        if updates:
            all_updates.update(updates)
        all_updates.update((key.replace("__", "."), value) for key, value in kwargs.items())
        # Apply immediately and globally (donfig semantics). Hold the lock across
        # the read-modify-write of `_base` so concurrent `set`s to different keys
        # don't clobber each other (each rebuilds a full snapshot). Record how to
        # undo each key so a `with config.set(...)` can revert on exit.
        restore: list[_RestoreEntry] = []
        with self._lock:
            cfg = self._base
            for key, value in all_updates.items():
                resolved = self._apply_deprecation(key, raise_on_removed=True)
                try:
                    old = get_path(cfg, resolved)
                    existed = True
                except KeyError:
                    old = None
                    existed = False
                try:
                    cfg = replace_path(cfg, resolved, value)
                except KeyError:
                    raise _unknown_key_error(key, cfg) from None
                restore.append((resolved, existed, old))
            self._base = cfg
        return _ConfigSet(self, restore)

    # --- lifecycle --------------------------------------------------------
    def reset(self) -> None:
        # Rebuild the global base from defaults + env/YAML. Build outside the lock
        # (it reads env/YAML) and swap atomically under it.
        new_base = build_config()
        with self._lock:
            self._base = new_base

    def refresh(self) -> None:
        self.reset()

    def enable_gpu(self) -> _ConfigSet:
        return self.set(
            {"buffer": "zarr.buffer.gpu.Buffer", "ndbuffer": "zarr.buffer.gpu.NDBuffer"}
        )

    # --- compat / introspection ------------------------------------------
    def __getitem__(self, key: str) -> Any:
        # donfig-style item access: `config["array.order"]` mirrors `get`.
        return self.get(key)

    def __contains__(self, key: object) -> bool:
        # donfig-style membership: `"array.order" in config`.
        if not isinstance(key, str):
            return False
        try:
            self.get(key)
        except KeyError:
            return False
        return True

    def __iter__(self) -> Iterator[str]:
        # Defining `__getitem__` above would otherwise make Python fall back to
        # the legacy integer-index iteration protocol (`config[0]` -> confusing
        # `'int' object has no attribute 'split'`). The manager is a keyed config,
        # not a sequence, so fail clearly instead.
        raise TypeError(
            "ZarrConfigManager is not iterable; use config.to_dict() to iterate "
            "its contents, or config.get(<key>) for a single value."
        )

    @property
    def defaults(self) -> dict[str, Any]:
        return to_nested_dict(make_default_config())

    def to_dict(self) -> dict[str, Any]:
        return to_nested_dict(self._current())

    def update(self, updates: Mapping[str, object]) -> None:
        self.set(updates)

    def pprint(self) -> None:
        import pprint as _pp

        _pp.pprint(self.to_dict())

    # --- deprecations -----------------------------------------------------
    @overload
    def _apply_deprecation(self, key: str, *, raise_on_removed: Literal[True]) -> str: ...
    @overload
    def _apply_deprecation(self, key: str, *, raise_on_removed: Literal[False]) -> str | None: ...

    def _apply_deprecation(self, key: str, *, raise_on_removed: bool) -> str | None:
        """Resolve a possibly-deprecated config key.

        Parameters
        ----------
        key : str
            The dotted config key supplied by the caller.
        raise_on_removed : bool
            When `True` (used by `set`), raise `BadConfigError` if the key has been
            removed.  When `False` (used by `get`), return `None` instead so the
            caller can treat the key as absent and honour the caller's default.

        Returns
        -------
        str or None
            The canonical (possibly redirected) key, or `None` when the key was
            removed and `raise_on_removed` is `False`.
        """
        if key not in deprecations:
            return key
        new_key = deprecations[key]
        if new_key is None:
            if raise_on_removed:
                raise BadConfigError(
                    f"Configuration key {key!r} has been removed and no longer has any effect."
                )
            return None
        warnings.warn(
            f"Configuration key {key!r} has been renamed to {new_key!r}.",
            ZarrDeprecationWarning,
            stacklevel=3,
        )
        return new_key


class BadConfigError(ValueError):
    _msg = "bad Config: %r"


# these keys were removed from the config as part of the 3.1.0 release.
# These deprecations should be removed in 3.1.1 or thereabouts.
deprecations: dict[str, str | None] = {
    "array.v2_default_compressor.numeric": None,
    "array.v2_default_compressor.string": None,
    "array.v2_default_compressor.bytes": None,
    "array.v2_default_filters.string": None,
    "array.v2_default_filters.bytes": None,
    "array.v3_default_filters.numeric": None,
    "array.v3_default_filters.raw": None,
    "array.v3_default_filters.bytes": None,
    "array.v3_default_serializer.numeric": None,
    "array.v3_default_serializer.string": None,
    "array.v3_default_serializer.bytes": None,
    "array.v3_default_compressors.string": None,
    "array.v3_default_compressors.bytes": None,
    "array.v3_default_compressors": None,
}

# Backwards-compatible alias: before the typed rewrite, this module exposed the
# donfig subclass as `Config`. Keep the name so `from zarr.core.config import
# Config` and `isinstance(x, Config)` continue to work for downstream code.
Config = ZarrConfigManager

config = ZarrConfigManager()


def parse_indexing_order(data: object) -> Literal["C", "F"]:
    return cast("Literal['C', 'F']", parse_field(data, Literal["C", "F"], "order"))
