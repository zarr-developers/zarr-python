"""Write `zarr_storage.legacy` from zarr's store code, or check that it matches.

`zarr_storage.legacy` is a copy of the store code in `src/zarr`, until zarr depends on it and the
code in `src/zarr` becomes re-exports (zarr-developers/zarr-python#4682). Until then `src/zarr` is
where changes are made, and this script carries them over, so no fix is written twice:

    just zarr-storage sync-legacy          # rewrite the copy
    just zarr-storage sync-legacy --check  # fail if the copy is out of date; CI runs this

The module `zarr.X` lives at `zarr_storage.legacy.X`. Most modules are copied whole, with only their
imports changed (`COPIED`). Some also serve arrays and codecs, so only the parts that stores use are
taken (`EXTRACTED`). The copy must not import zarr, since zarr will depend on this package; a new
import of a zarr module that isn't copied is an error here.

A few lines of an extracted module can't be taken as they are, such as the function that collects
every kind of entry point, and are written out in this script instead. `ADAPTED` holds a digest of
the zarr code each stands for, so a change to that code is an error here too.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
SOURCE = PACKAGE.parent.parent / "src" / "zarr"
LEGACY = PACKAGE / "src" / "zarr_storage" / "legacy"
BANNER = "# Generated from {source} by scripts/sync_legacy.py. Change that file, not this one.\n"

COPIED = (
    "abc/buffer.py",
    "abc/store.py",
    "abc/url_pipeline.py",
    "buffer/__init__.py",
    "buffer/cpu.py",
    "buffer/gpu.py",
    "core/_coalesce.py",
    "core/_json.py",
    "core/buffer/__init__.py",
    "core/buffer/core.py",
    "core/buffer/cpu.py",
    "core/buffer/gpu.py",
    "core/sync.py",
    "errors.py",
    "experimental/cache_store.py",
    "storage/__init__.py",
    "storage/_common.py",
    "storage/_fsspec.py",
    "storage/_local.py",
    "storage/_logging.py",
    "storage/_memory.py",
    "storage/_obstore.py",
    "storage/_url_pipeline.py",
    "storage/_utils.py",
    "storage/_wrapper.py",
    "storage/_zip.py",
    "testing/__init__.py",
    "testing/buffer.py",
    "testing/store.py",
    "testing/utils.py",
)


@dataclass(frozen=True)
class Extracted:
    """A module of which only `names` are taken, after `header` and before `footer`."""

    path: str
    names: tuple[str, ...]
    header: str
    footer: str = ""
    replacements: tuple[tuple[str, str], ...] = ()
    """Text of the definitions to replace, for a name that is imported differently in `header`."""


COMMON = Extracted(
    path="core/common.py",
    names=(
        "ZARR_JSON",
        "ZARRAY_JSON",
        "ZGROUP_JSON",
        "ZATTRS_JSON",
        "ZMETADATA_V2_JSON",
        "BytesLike",
        "ZarrFormat",
        "JSON",
        "AccessModeLiteral",
        "ANY_ACCESS_MODE",
        "concurrent_iter",
        "concurrent_map",
    ),
    header='''"""The parts of `zarr.core.common` that stores use."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final, Literal

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
''',
)

ENDIAN = Extracted(
    path="codecs/bytes.py",
    names=("EndianLiteral",),
    header='''"""The part of `zarr.codecs.bytes` that buffers use."""

from __future__ import annotations

from typing import Literal
''',
)

CONFIG_KEYS = ("async", "threading", "buffer", "ndbuffer")
"""The top-level keys of zarr's configuration that stores read."""

CONFIG = Extracted(
    path="core/config.py",
    names=("BadConfigError", "Config"),
    header='''"""The parts of `zarr.core.config` that stores use.

Like zarr's, this configuration is named `"zarr"`, so it reads the same files and `ZARR_...`
environment variables. Until zarr depends on this package it is a separate object from
`zarr.config`: setting a value on one does not change the other.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from donfig import Config as DConfig

if TYPE_CHECKING:
    from donfig.config_obj import ConfigSet
''',
    footer="""
config = Config("zarr", defaults=[{{{defaults}}}])
""",
)

REGISTRY = Extracted(
    path="registry.py",
    names=(
        "Registry",
        "_buffer_registry",
        "_ndbuffer_registry",
        "_url_adapter_registry",
        "_reload_config",
        "fully_qualified_name",
        "register_ndbuffer",
        "register_buffer",
        "get_buffer_class",
        "get_ndbuffer_class",
        "_URL_SCHEME_RE",
        "_RESERVED_URL_SCHEMES",
        "_is_adapter_scheme",
        "register_url_adapter",
        "_list_url_adapter_schemes",
        "_url_adapter_lock",
        "_get_url_adapter",
    ),
    header='''"""The parts of `zarr.registry` that stores use: buffers and URL pipeline adapters."""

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
''',
    footer='''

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
''',
)

STRATEGIES = Extracted(
    path="testing/strategies.py",
    names=("keys", "paths", "zarr_key_chars", "node_names", "key_ranges"),
    header='''"""The Hypothesis strategies of `zarr.testing.strategies` that draw keys and key ranges."""

import sys

import hypothesis.strategies as st
from hypothesis.strategies import SearchStrategy

from zarr_storage.legacy.abc.store import (
    ByteRequest,
    OffsetByteRequest,
    RangeByteRequest,
    SuffixByteRequest,
)
''',
)

STATEFUL = Extracted(
    path="testing/stateful.py",
    names=("MAX_BINARY_SIZE", "SyncStoreWrapper", "ZarrStoreStateMachine"),
    header='''"""The store state machine of `zarr.testing.stateful`."""

import builtins
from collections.abc import Iterable
from typing import Any

import hypothesis.strategies as st
from hypothesis import assume, note
from hypothesis.stateful import (
    RuleBasedStateMachine,
    initialize,
    invariant,
    precondition,
    rule,
)
from hypothesis.strategies import DataObject

from zarr_storage.legacy.abc.store import (
    OffsetByteRequest,
    RangeByteRequest,
    Store,
    SuffixByteRequest,
)
from zarr_storage.legacy.core.buffer import Buffer, BufferPrototype, cpu, default_buffer_prototype
from zarr_storage.legacy.core.sync import SyncMixin
from zarr_storage.legacy.storage import LocalStore
from zarr_storage.legacy.testing.strategies import key_ranges
from zarr_storage.legacy.testing.strategies import keys as zarr_keys
''',
    replacements=(("zarr.core.sync.SyncMixin", "SyncMixin"),),
)

EXTRACTED = (COMMON, CONFIG, ENDIAN, REGISTRY, STRATEGIES, STATEFUL)

ADAPTED = {
    ("registry.py", "_collect_entrypoints"): "3e39f06b738fbf9c",
    ("core/config.py", "deprecations"): "3b147091f0c86f09",
}
"""Definitions in zarr that text in this script stands for, by file and name, with the digest of the
code as it was when that text was written."""

HAND_WRITTEN = {"__init__.py"}
"""Files under `legacy` that this script leaves alone."""

MODULES = {
    "zarr." + path.removesuffix(".py").removesuffix("/__init__").replace("/", ".")
    for path in (*COPIED, *(module.path for module in EXTRACTED))
}

_IMPORT = re.compile(r"^(\s*(?:>>> |\.\.\. )?(?:from|import) )zarr\.", re.MULTILINE)
_CROSS_REFERENCE = re.compile(r"\]\[(zarr\.[\w.]+)\]")
"""A mkdocs reference, such as `[text][zarr.storage.URLPipeline]`."""


def _rewrite_cross_reference(match: re.Match[str]) -> str:
    target = match[1]
    # This package's site doesn't document `core`; zarr's does.
    documented = (module for module in MODULES if not module.startswith("zarr.core."))
    if any(target.startswith(f"{module}.") for module in documented):
        return f"][zarr_storage.legacy.{target.removeprefix('zarr.')}]"
    return match[0]


def is_zarr(module: str) -> bool:
    return module == "zarr" or module.startswith("zarr.")


def rewrite_imports(text: str, path: str) -> str:
    """`text` with its imports of, and docstring references to, zarr modules pointed at the copy;
    `ValueError` for an import of a zarr module that isn't copied."""
    for node in ast.walk(ast.parse(text)):
        match node:
            case ast.ImportFrom(module=str(module), level=0) if is_zarr(module):
                if module not in MODULES:
                    raise ValueError(
                        f"{path}:{node.lineno} imports {module}, which is not part of the copy. "
                        "Copy it too (COPIED or EXTRACTED), or keep stores free of it."
                    )
            case ast.ImportFrom(level=level) if level > 0:
                raise ValueError(
                    f"{path}:{node.lineno} has a relative import; use an absolute one."
                )
            case ast.Import(names=names) if any(is_zarr(alias.name) for alias in names):
                raise ValueError(
                    f"{path}:{node.lineno} uses `import zarr...`, whose uses this script can't "
                    "rewrite. Use `from zarr.x import y`."
                )
            case ast.Call(
                func=ast.Attribute(value=ast.Name(id="config"), attr="get"),
                args=[ast.Constant(value=str(key)), *_],
            ) if key.split(".")[0] not in CONFIG_KEYS:
                raise ValueError(
                    f"{path}:{node.lineno} reads the configuration key {key!r}, which the copy's "
                    "configuration lacks. Add its first part to CONFIG_KEYS."
                )
            case _:
                continue
    text = _CROSS_REFERENCE.sub(_rewrite_cross_reference, text)
    return _IMPORT.sub(r"\1zarr_storage.legacy.", text)


def found_names(node: ast.stmt) -> set[str]:
    """The names that `node` defines."""
    match node:
        case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(name=name):
            return {name}
        case ast.Assign(targets=targets):
            return {target.id for target in targets if isinstance(target, ast.Name)}
        case ast.AnnAssign(target=ast.Name(id=name)):
            return {name}
        case _:
            return set()


def extract(text: str, names: tuple[str, ...], path: str) -> str:
    """Every definition of `names` in `text` (overloads included), in their order there, each with
    the comments directly above it and the docstring directly below it."""
    lines = text.splitlines()
    found: set[str] = set()
    parts: list[str] = []
    body = ast.parse(text).body
    for node, following in zip(body, [*body[1:], None], strict=True):
        wanted = found_names(node) & set(names)
        if not wanted:
            continue
        found |= wanted
        decorators = getattr(node, "decorator_list", [])
        first = min([node.lineno, *(d.lineno for d in decorators)]) - 1
        while first > 0 and lines[first - 1].startswith("#"):
            first -= 1
        last = node.end_lineno
        match node, following:
            case (
                ast.Assign() | ast.AnnAssign(),
                ast.Expr(value=ast.Constant(value=str()), lineno=start),
            ) if start == node.end_lineno + 1:
                last = following.end_lineno
            case _:
                pass
        parts.append("\n".join(lines[first:last]))
    missing = set(names) - found
    if missing:
        raise ValueError(f"{path} no longer defines {sorted(missing)}.")
    return "\n\n".join(parts)


def digest(path: str, name: str) -> str:
    """A digest of the code that defines `name` in the zarr module at `path`."""
    code = extract((SOURCE / path).read_text(), (name,), path)
    return hashlib.sha256(code.encode()).hexdigest()[:16]


def check_adapted() -> None:
    """Raise `ValueError` if zarr changed code that text in this script stands for."""
    for (path, name), expected in ADAPTED.items():
        actual = digest(path, name)
        if actual != expected:
            raise ValueError(
                f"`{name}` in {path} changed. This script has its own version of the part stores "
                f"use: bring that up to date, then set the digest in ADAPTED to {actual!r}."
            )


def config_defaults(text: str) -> str:
    """The entries of zarr's default configuration under `CONFIG_KEYS`, as source."""
    for node in ast.walk(ast.parse(text)):
        match node:
            case ast.Call(
                func=ast.Name(id="Config"),
                args=[ast.Constant(value="zarr")],
                keywords=[
                    ast.keyword(arg="defaults", value=ast.List(elts=[ast.Dict() as defaults])),
                    ast.keyword(arg="deprecations"),
                ],
            ):
                entries = {
                    key.value: ast.unparse(value)
                    for key, value in zip(defaults.keys, defaults.values, strict=True)
                    if isinstance(key, ast.Constant)
                }
                return ", ".join(f"{key!r}: {entries[key]}" for key in CONFIG_KEYS)
            case _:
                continue
    raise ValueError(
        "core/config.py no longer builds Config('zarr', defaults=[{...}], deprecations=...)."
    )


def generate() -> dict[str, str]:
    """Every generated file of the copy, by its path under `legacy`, before formatting."""
    check_adapted()
    files: dict[str, str] = {}
    for path in COPIED:
        text = (SOURCE / path).read_text()
        files[path] = BANNER.format(source=f"src/zarr/{path}") + rewrite_imports(text, path)
    for module in EXTRACTED:
        text = (SOURCE / module.path).read_text()
        definitions = extract(text, module.names, module.path)
        for old, new in module.replacements:
            if old not in definitions:
                raise ValueError(f"{module.path} no longer contains {old!r}.")
            definitions = definitions.replace(old, new)
        if any(
            isinstance(n, ast.Name) and n.id == "zarr" for n in ast.walk(ast.parse(definitions))
        ):
            raise ValueError(f"The definitions taken from {module.path} use `zarr`.")
        definitions = rewrite_imports(definitions, module.path)
        footer = module.footer
        if module is CONFIG:
            footer = footer.format(defaults=config_defaults(text))
        files[module.path] = (
            BANNER.format(source=f"parts of src/zarr/{module.path}")
            + module.header
            + "\n\n"
            + definitions
            + "\n"
            + footer
        )
    for path in list(files):
        for parent in Path(path).parents:
            if parent != Path():
                files.setdefault(f"{parent}/__init__.py", "")
    return files


def ruff_version() -> str:
    """The ruff that pre-commit runs, so formatting the copy agrees with it."""
    config = (PACKAGE.parent.parent / ".pre-commit-config.yaml").read_text()
    match = re.search(r"ruff-pre-commit\n\s+rev: v(\S+)", config)
    if match is None:
        raise ValueError(".pre-commit-config.yaml no longer pins ruff-pre-commit.")
    return match[1]


def write(root: Path) -> None:
    """Write the copy under `root`, formatted, and remove every other `.py` file there."""
    files = generate()
    for stale in files_under(root).keys() - files.keys():
        (root / stale).unlink()
    for path, text in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text)
    for command in (["check", "--quiet", "--fix", "--select", "I"], ["format", "--quiet"]):
        subprocess.run(
            ["uvx", f"ruff@{ruff_version()}", *command, str(root)],
            check=True,
            cwd=PACKAGE,  # where ruff finds its configuration and the first-party modules
        )


def files_under(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root).as_posix()): path.read_text()
        for path in sorted(root.rglob("*.py"))
        if str(path.relative_to(root).as_posix()) not in HAND_WRITTEN
    }


def out_of_date() -> list[str]:
    """The files of the copy that differ from what `write` would write."""
    # Inside the package, so ruff finds the same first-party modules and configuration.
    with tempfile.TemporaryDirectory(dir=LEGACY.parent, prefix="legacy_check_") as directory:
        write(Path(directory))
        expected = files_under(Path(directory))
    actual = files_under(LEGACY)
    return sorted(
        path for path in expected.keys() | actual.keys() if expected.get(path) != actual.get(path)
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Copy zarr's store code to zarr_storage.legacy.")
    parser.add_argument("--check", action="store_true", help="report differences; write nothing")
    if not parser.parse_args().check:
        write(LEGACY)
        return 0
    stale = out_of_date()
    if stale:
        print(
            "zarr_storage.legacy differs from zarr's store code; run `just zarr-storage sync-legacy`:"
        )
        print(*(f"  {path}" for path in stale), sep="\n")
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
