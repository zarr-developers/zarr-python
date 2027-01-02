# Generated from parts of src/zarr/registry.py by scripts/sync_legacy.py. Change that file, not this one.
"""The parts of `zarr.registry` that stores use: buffers and URL pipeline adapters."""

from __future__ import annotations

import re
import threading
import warnings
from importlib.metadata import entry_points as get_entry_points
from typing import TYPE_CHECKING, Any

from zarr_storage.legacy.core.config import BadConfigError, config
from zarr_storage.legacy.errors import URLPipelineError, ZarrUserWarning

if TYPE_CHECKING:
    from importlib.metadata import EntryPoint

    from zarr_storage.legacy.abc.url_pipeline import URLPipelineAdapter
    from zarr_storage.legacy.core.buffer import Buffer, NDBuffer

__all__ = [
    "Registry",
    "get_buffer_class",
    "get_ndbuffer_class",
    "register_buffer",
    "register_ndbuffer",
    "register_url_adapter",
]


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


_buffer_registry: Registry[Buffer] = Registry()

_ndbuffer_registry: Registry[NDBuffer] = Registry()

_url_adapter_registry: Registry[URLPipelineAdapter] = Registry()


def _reload_config() -> None:
    config.refresh()


def fully_qualified_name(cls: type) -> str:
    module = cls.__module__
    return f"{module}.{cls.__qualname__}"


def register_ndbuffer(cls: type[NDBuffer], qualname: str | None = None) -> None:
    _ndbuffer_registry.register(cls, qualname)


def register_buffer(cls: type[Buffer], qualname: str | None = None) -> None:
    _buffer_registry.register(cls, qualname)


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
    Register a [`URLPipelineAdapter`][zarr_storage.legacy.abc.url_pipeline.URLPipelineAdapter]
    class for a URL scheme (case-insensitive).

    Registering a scheme that already has an adapter replaces it and emits a
    [`ZarrUserWarning`][zarr_storage.legacy.errors.ZarrUserWarning].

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
    [`ZarrUserWarning`][zarr_storage.legacy.errors.ZarrUserWarning]; when several entry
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


def _collect_entrypoints() -> list[Registry[Any]]:
    """Collect buffers, ndbuffers and URL adapters from zarr's entry-point groups."""
    entry_points = get_entry_points()
    _buffer_registry.lazy_load_list.extend(entry_points.select(group="zarr.buffer"))
    _buffer_registry.lazy_load_list.extend(entry_points.select(group="zarr", name="buffer"))
    _ndbuffer_registry.lazy_load_list.extend(entry_points.select(group="zarr.ndbuffer"))
    _ndbuffer_registry.lazy_load_list.extend(entry_points.select(group="zarr", name="ndbuffer"))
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
    return [_buffer_registry, _ndbuffer_registry, _url_adapter_registry]


_collect_entrypoints()
