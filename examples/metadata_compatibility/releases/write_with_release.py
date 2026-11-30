"""
Write metadata the way a release of `zarr` wrote it, for the Metadata compatibility page.

Run it with the release to test, not with this checkout:

    uv run --no-project --python 3.12 --with "zarr==3.0.0" python write_with_release.py DIR [CASE ...]

Each case writes a small store under DIR with the API call that the page names in an
entry's "Written by" line, and decides whether the release wrote the metadata that the
entry describes. A case is named after its entry on the page, followed by the variant
it writes, as in `chunk-size-zero/explicit-0/format-2`. With no CASE, every case runs;
`--list` lists them.

For each case the script prints every metadata document it stored, then one line:

    RESULT {"case": ..., "outcome": "written" | "not written" | "could not run", ...}

"not written" includes a release that refused to write the metadata. "could not run"
means the case failed in a way it does not expect, for example because the release
lacks an API the case uses. `check_written_by.py` runs this script with every release
and compares the results with the page.

This script has no PEP 723 header on purpose: it runs with whichever release `--with`
names. It works with zarr 2.18.7 and every zarr 3 release; older zarr 2 releases need an
older numcodecs (`--with "numcodecs<0.16"`).
"""

from __future__ import annotations

import json
import math
import sys
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

try:
    import numpy as np

    import zarr
except ImportError as import_error:
    print(f"SETUP FAILED: {import_error!r}")
    raise SystemExit(3) from import_error

if TYPE_CHECKING:
    from collections.abc import Callable

ZARR_2 = zarr.__version__.startswith("2.")
METADATA_NAMES = {"zarr.json", ".zarray", ".zgroup", ".zattrs", ".zmetadata"}
REFUSALS: tuple[type[Exception], ...] = (ValueError, KeyError)


class Refused(Exception):
    """The release refused to write the metadata."""


def format_keywords(zarr_format: int) -> dict[str, int]:
    """The keyword that selects a Zarr format; zarr 2 writes only Zarr format 2."""
    return {} if ZARR_2 else {"zarr_format": zarr_format}


def check_format(zarr_format: int) -> None:
    """Refuse a Zarr format 3 case in zarr 2, which cannot write Zarr format 3."""
    if ZARR_2 and zarr_format == 3:
        raise Refused("zarr 2 writes only Zarr format 2")


def create_array(
    path: Path,
    zarr_format: int,
    refusals: tuple[type[Exception], ...] = REFUSALS,
    **keywords: object,
) -> None:
    """Create an array with `zarr.create_array`, or with `zarr.open` in zarr 2."""
    check_format(zarr_format)
    try:
        if ZARR_2:
            zarr.open(str(path), mode="w", **keywords)
        else:
            zarr.create_array(str(path), zarr_format=zarr_format, overwrite=True, **keywords)
    except refusals as error:
        raise Refused(repr(error)) from error


def open_array(path: Path, zarr_format: int, **keywords: object) -> None:
    """Create an array with `zarr.open`, the API older than `zarr.create_array`."""
    check_format(zarr_format)
    try:
        zarr.open(str(path), mode="w", **format_keywords(zarr_format), **keywords)
    except REFUSALS as error:
        raise Refused(repr(error)) from error


def array_document(path: Path, zarr_format: int) -> dict[str, object]:
    """The array metadata document stored at `path`."""
    name = "zarr.json" if zarr_format == 3 else ".zarray"
    document: dict[str, object] = json.loads((path / name).read_text(encoding="utf-8"))
    return document


def chunk_shape_json(path: Path, zarr_format: int) -> str:
    """The stored regular chunk shape (Zarr format 2 `chunks`) as JSON text."""
    document = array_document(path, zarr_format)
    if zarr_format == 2:
        return json.dumps(document["chunks"])
    grid = document["chunk_grid"]
    assert isinstance(grid, dict)
    return json.dumps(grid["configuration"].get("chunk_shape"))


def data_type_name(path: Path) -> object:
    """The name of the stored Zarr format 3 data type."""
    data_type = array_document(path, 3)["data_type"]
    return data_type.get("name") if isinstance(data_type, dict) else data_type


# Each case writes under `path` and returns whether the release wrote the metadata.


def explicit_chunk_size(path: Path, zarr_format: int, size: object) -> bool:
    """`chunks=(size,)` on an axis of length 20 is stored as that chunk size."""
    create_array(path, zarr_format, shape=(20,), chunks=(size,), dtype="i4")
    return chunk_shape_json(path, zarr_format) in ("[0]", "[false]")


def zero_length_axis(path: Path, zarr_format: int, **keywords: object) -> bool:
    """`zarr.open` on a zero-length axis stores chunk size 0."""
    open_array(path, zarr_format, shape=(0,), dtype="i4", **keywords)
    return chunk_shape_json(path, zarr_format) in ("[0]", "[false]")


def chunk_size_true(path: Path, zarr_format: int) -> bool:
    """`chunks=(True,)` is stored as JSON `true`."""
    create_array(path, zarr_format, shape=(20,), chunks=(True,), dtype="i4")
    return chunk_shape_json(path, zarr_format) == "[true]"


def regular_grid_edge_lists(path: Path) -> bool:
    """`chunks=(2, (5, 10, 5))` is stored as a `regular` grid that lists edge lengths."""
    # Releases that do not read nested chunks refuse them with a TypeError. With the flag,
    # releases that read them as a rectilinear grid write one instead of refusing.
    refusals = (*REFUSALS, TypeError)
    check_format(3)
    with zarr.config.set({"array.rectilinear_chunks": True}):
        create_array(path, 3, refusals, shape=(4, 20), chunks=(2, (5, 10, 5)), dtype="i4")
    grid = array_document(path, 3)["chunk_grid"]
    assert isinstance(grid, dict)
    return grid["name"] == "regular" and chunk_shape_json(path, 3) == "[2, [5, 10, 5]]"


def rectilinear_float_edges(path: Path) -> bool:
    """`chunks=((4.0, 16.0),)` is stored as a rectilinear grid with float edge lengths."""
    # Releases that read chunk edges as integers only refuse floats with a TypeError.
    refusals = (*REFUSALS, TypeError)
    check_format(3)
    with zarr.config.set({"array.rectilinear_chunks": True}):
        create_array(path, 3, refusals, shape=(20,), chunks=((4.0, 16.0),), dtype="i4")
    grid = array_document(path, 3)["chunk_grid"]
    assert isinstance(grid, dict)
    return grid["name"] == "rectilinear" and "4.0" in json.dumps(grid["configuration"])


def v2_empty_filters(path: Path) -> bool:
    """`filters=[]` is stored as `"filters": []`."""
    create_array(path, 2, shape=(20,), chunks=(5,), dtype="i4", filters=[])
    return array_document(path, 2)["filters"] == []


def consolidated_metadata_null(path: Path) -> bool:
    """A new Zarr format 3 group is stored with `"consolidated_metadata": null`."""
    check_format(3)
    zarr.open_group(str(path), mode="w", zarr_format=3)
    document = json.loads((path / "zarr.json").read_text(encoding="utf-8"))
    return "consolidated_metadata" in document and document["consolidated_metadata"] is None


def v2_datetime_without_unit(path: Path, typestr: str) -> bool:
    """A NumPy `datetime64` or `timedelta64` with no unit is stored with no unit."""
    create_array(path, 2, shape=(4,), chunks=(2,), dtype=np.dtype(typestr), fill_value=None)
    return array_document(path, 2)["dtype"] == typestr


def string_fill_value_number(path: Path) -> bool:
    """A Zarr format 2 variable-length string array is stored with the fill value `0`."""
    if ZARR_2:
        from numcodecs import VLenUTF8

        # The fill value zarr 2 gives such an array by default.
        zarr.open(str(path), mode="w", shape=(4,), dtype=object, object_codec=VLenUTF8())
    else:
        create_array(path, 2, shape=(4,), dtype=str, fill_value=0)
    return json.dumps(array_document(path, 2)["fill_value"]) == "0"


def structured_data_type(path: Path) -> bool:
    """A NumPy structured data type is stored as the `structured` data type."""
    create_array(path, 3, shape=(2,), dtype=np.dtype([("x", "<i4")]))
    return data_type_name(path) == "structured"


def bytes_codec_without_endian(path: Path) -> bool:
    """A structured data type with multi-byte fields gets a `bytes` codec with no `endian`."""
    create_array(path, 3, shape=(2,), dtype=np.dtype([("x", "<i4")]))
    codecs = array_document(path, 3)["codecs"]
    assert isinstance(codecs, list)
    return {"name": "bytes"} in codecs


def variable_length_bytes(path: Path) -> bool:
    """Variable-length bytes are stored as the `variable_length_bytes` data type."""
    check_format(3)
    try:
        from zarr.dtype import VariableLengthBytes
    except ImportError:
        # zarr 3.0 has no `zarr.dtype`; it read NumPy's `bytes` as variable-length bytes.
        dtype: object = bytes
    else:
        dtype = VariableLengthBytes()
    create_array(path, 3, shape=(2,), dtype=dtype)
    return data_type_name(path) == "variable_length_bytes"


def fixed_length_bytes(path: Path, typestr: str, name: str) -> bool:
    """A NumPy `S` or `V` data type is stored as the data type `name`."""
    create_array(path, 3, shape=(2,), dtype=typestr)
    return data_type_name(path) == name


def numcodecs_codec_names(path: Path) -> bool:
    """A codec from `zarr.codecs.numcodecs` is stored as `numcodecs.<id>`."""
    check_format(3)
    try:
        from zarr.codecs.numcodecs import Zlib
    except ImportError as error:
        raise Refused(f"no zarr.codecs.numcodecs: {error!r}") from error
    create_array(path, 3, shape=(2,), dtype="i4", compressors=[Zlib(level=1)])
    codecs = array_document(path, 3)["codecs"]
    assert isinstance(codecs, list)
    return any(codec.get("name") == "numcodecs.zlib" for codec in codecs)


def v2_consolidated_group_entries(path: Path) -> bool:
    """A child group entry in Zarr format 2 `.zmetadata` has a `consolidated_metadata` member."""
    group = zarr.open_group(str(path), mode="w", **format_keywords(2))
    group.create_group("child")
    zarr.consolidate_metadata(str(path), **format_keywords(2))
    entries = json.loads((path / ".zmetadata").read_text(encoding="utf-8"))["metadata"]
    return "consolidated_metadata" in entries["child/.zgroup"]


def nan_infinity_tokens(path: Path, zarr_format: int, node: str) -> bool:
    """Non-finite floats in user attributes are stored as `NaN`, `Infinity`, `-Infinity`."""
    check_format(zarr_format)
    if node == "group":
        stored = zarr.open_group(str(path), mode="w", **format_keywords(zarr_format))
    else:
        stored = zarr.open(
            str(path), mode="w", shape=(2,), dtype="i4", **format_keywords(zarr_format)
        )
    try:
        stored.attrs.update({"a": math.nan, "b": math.inf, "c": -math.inf})
    except REFUSALS as error:
        raise Refused(repr(error)) from error
    text = (path / (".zattrs" if zarr_format == 2 else "zarr.json")).read_text(encoding="utf-8")
    return all(token in text for token in (": NaN", ": Infinity", ": -Infinity"))


CASES: dict[str, Callable[[Path], bool]] = {
    "chunk-size-zero/explicit-0/format-2": partial(explicit_chunk_size, zarr_format=2, size=0),
    "chunk-size-zero/explicit-0/format-3": partial(explicit_chunk_size, zarr_format=3, size=0),
    "chunk-size-zero/explicit-false/format-2": partial(
        explicit_chunk_size, zarr_format=2, size=False
    ),
    "chunk-size-zero/explicit-false/format-3": partial(
        explicit_chunk_size, zarr_format=3, size=False
    ),
    "chunk-size-zero/zero-length-default/format-2": partial(zero_length_axis, zarr_format=2),
    "chunk-size-zero/zero-length-default/format-3": partial(zero_length_axis, zarr_format=3),
    "chunk-size-zero/zero-length-minus-1/format-2": partial(
        zero_length_axis, zarr_format=2, chunks=-1
    ),
    "chunk-size-zero/zero-length-minus-1/format-3": partial(
        zero_length_axis, zarr_format=3, chunks=-1
    ),
    "chunk-size-true/format-2": partial(chunk_size_true, zarr_format=2),
    "chunk-size-true/format-3": partial(chunk_size_true, zarr_format=3),
    "regular-grid-edge-lists": regular_grid_edge_lists,
    "rectilinear-float-edges": rectilinear_float_edges,
    "v2-empty-filters": v2_empty_filters,
    "consolidated-metadata-null": consolidated_metadata_null,
    "v2-datetime-without-unit/datetime64": partial(v2_datetime_without_unit, typestr="<M8"),
    "v2-datetime-without-unit/timedelta64": partial(v2_datetime_without_unit, typestr="<m8"),
    "string-fill-value-number": string_fill_value_number,
    "structured-data-type": structured_data_type,
    "bytes-codec-without-endian": bytes_codec_without_endian,
    "variable-length-bytes": variable_length_bytes,
    "null-terminated-bytes": partial(
        fixed_length_bytes, typestr="S4", name="null_terminated_bytes"
    ),
    "raw-bytes": partial(fixed_length_bytes, typestr="V4", name="raw_bytes"),
    "numcodecs-codec-names": numcodecs_codec_names,
    "v2-consolidated-group-entries": v2_consolidated_group_entries,
    "nan-infinity-tokens/format-2-group": partial(nan_infinity_tokens, zarr_format=2, node="group"),
    "nan-infinity-tokens/format-2-array": partial(nan_infinity_tokens, zarr_format=2, node="array"),
    "nan-infinity-tokens/format-3-group": partial(nan_infinity_tokens, zarr_format=3, node="group"),
    "nan-infinity-tokens/format-3-array": partial(nan_infinity_tokens, zarr_format=3, node="array"),
}


def print_documents(root: Path) -> None:
    """Print every metadata document stored under `root`."""
    for path in sorted(root.rglob("*")):
        if path.name in METADATA_NAMES:
            text = " ".join(path.read_text(encoding="utf-8").split())
            print(f"  {path.relative_to(root)}: {text}")


def run(case: str, root: Path) -> dict[str, str]:
    """Run one case in its own directory under `root`; return its result."""
    path = root / case
    path.mkdir(parents=True, exist_ok=True)
    try:
        wrote = CASES[case](path)
    except Refused as refusal:
        return {"outcome": "not written", "detail": f"refused: {refusal}"}
    except Exception as error:  # noqa: BLE001 -- reported as "could not run", never hidden
        return {"outcome": "could not run", "detail": repr(error)}
    return {"outcome": "written" if wrote else "not written", "detail": ""}


def main() -> None:
    arguments = sys.argv[1:]
    if not arguments or arguments[0] == "--list":
        print(__doc__)
        print("Cases:", *CASES, sep="\n  ")
        raise SystemExit(0 if arguments else 2)
    root, cases = Path(arguments[0]), arguments[1:] or list(CASES)
    unknown = [case for case in cases if case not in CASES]
    if unknown:
        raise SystemExit(f"unknown cases: {', '.join(unknown)}")
    for case in cases:
        result = run(case, root)
        print_documents(root / case)
        print("RESULT " + json.dumps({"case": case, "zarr": zarr.__version__, **result}))


if __name__ == "__main__":
    main()
