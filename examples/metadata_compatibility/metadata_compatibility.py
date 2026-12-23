# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "zarr @ git+https://github.com/zarr-developers/zarr-python.git@main",
#   "numpy",
# ]
# ///

"""
Reproduce the entries of the Metadata compatibility page of the documentation.

That page lists kinds of stored metadata that `zarr` reads or writes although the
Zarr specifications forbid writing them, or although they use a name the
zarr-extensions registry does not define. Each function below reproduces one
entry, and is named after it, with `_` for `-`: it stores small arrays or groups
with that kind of metadata in a directory, and asserts that `zarr` reads or
writes them as the page says.

Run it with `uv run metadata_compatibility.py`. Give it a directory to keep the
stores, one directory per entry, named after it, for reading with another Zarr
implementation: `uv run metadata_compatibility.py samples`.
"""

# --8<-- [start:helpers]
from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

import zarr
from zarr.codecs.numcodecs import Zlib
from zarr.core.buffer import default_buffer_prototype
from zarr.dtype import Int32, Structured, UInt8, VariableLengthBytes
from zarr.errors import UnstableSpecificationWarning

if TYPE_CHECKING:
    from collections.abc import Iterator


def array_v3(**members: object) -> dict[str, object]:
    """A valid Zarr format 3 array metadata document, with the given members replaced."""
    document: dict[str, object] = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": [20],
        "data_type": "int32",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [5]}},
        "chunk_key_encoding": {"name": "default"},
        "fill_value": 0,
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
    }
    return document | members


def array_v2(**members: object) -> dict[str, object]:
    """A valid Zarr format 2 array metadata document, with the given members replaced."""
    document: dict[str, object] = {
        "zarr_format": 2,
        "shape": [20],
        "chunks": [5],
        "dtype": "<i4",
        "compressor": None,
        "fill_value": 0,
        "order": "C",
        "filters": None,
    }
    return document | members


def write_json(path: Path, document: object) -> None:
    """Store a metadata document as JSON, the way any software might have written it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")


def read_json(path: Path) -> dict[str, object]:
    """Read a stored metadata document, accepting the tokens that `json.dumps` writes."""
    document: dict[str, object] = json.loads(path.read_text(encoding="utf-8"))
    return document


def stored_again(array: zarr.Array) -> dict[str, object]:
    """The metadata document `zarr` stores the next time it saves this array's metadata.

    Compare a member as JSON text (`json.dumps`) where its type matters: in Python,
    `True == 1` and `4.0 == 4`.
    """
    documents = array.metadata.to_buffer_dict(default_buffer_prototype())
    name = "zarr.json" if "zarr.json" in documents else ".zarray"
    document: dict[str, object] = json.loads(documents[name].to_bytes())
    return document


def consolidated(path: Path, document: dict[str, object]) -> dict[str, object]:
    """Store `document` as array `a` of a new Zarr format 3 group at `path`, consolidate
    the group, and return the entry of `a` in the consolidated metadata."""
    write_json(path / "zarr.json", {"zarr_format": 3, "node_type": "group"})
    write_json(path / "a" / "zarr.json", document)
    with record_warnings():
        zarr.consolidate_metadata(path)
    stored = read_json(path / "zarr.json")["consolidated_metadata"]
    assert isinstance(stored, dict)
    entry: dict[str, object] = stored["metadata"]["a"]
    return entry


@contextmanager
def record_warnings() -> Iterator[list[warnings.WarningMessage]]:
    """Collect every warning given inside the block."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield caught


def rejection(path: Path) -> str:
    """The error `zarr` gives when it refuses to open the array at `path`, or `""`."""
    try:
        zarr.open_array(path, mode="r")
    except (TypeError, ValueError) as error:
        return str(error)
    return ""


# --8<-- [end:helpers]


# --8<-- [start:structured-data-type]
def structured_data_type(path: Path) -> None:
    """`zarr.dtype.Structured` is stored as `structured`, which is read as `struct`."""
    data_type = {"name": "structured", "configuration": {"fields": [["x", "uint8"]]}}
    with record_warnings() as caught:
        zarr.create_array(
            path,
            shape=(2,),
            dtype=Structured(fields=(("x", UInt8()),)),
            fill_value=(7,),
            zarr_format=3,
            overwrite=True,
        )
    stored = read_json(path / "zarr.json")
    assert stored["data_type"] == data_type
    assert stored["fill_value"] == "Bw=="
    assert UnstableSpecificationWarning in {warning.category for warning in caught}

    with record_warnings() as caught:
        array = zarr.open_array(path, mode="r")
    assert array[:]["x"].tolist() == [7, 7]
    assert caught == []
    assert stored_again(array)["data_type"] == {
        "name": "struct",
        "configuration": {"fields": [{"name": "x", "data_type": "uint8"}]},
    }


# --8<-- [end:structured-data-type]


# --8<-- [start:bytes-codec-without-endian]
def bytes_codec_without_endian(path: Path) -> None:
    """A `bytes` codec with no `endian` on multi-byte structured data is little-endian."""
    with record_warnings():
        zarr.create_array(
            path / "written",
            shape=(2,),
            dtype=Structured(fields=(("x", Int32()),)),
            compressors=None,
            zarr_format=3,
            overwrite=True,
        )
    assert read_json(path / "written" / "zarr.json")["codecs"] == [{"name": "bytes"}]

    # The same metadata, with a chunk that holds the little-endian bytes of 1 and 2.
    data_type = {"name": "structured", "configuration": {"fields": [["x", "int32"]]}}
    document = array_v3(
        shape=[2],
        chunk_grid={"name": "regular", "configuration": {"chunk_shape": [2]}},
        data_type=data_type,
        fill_value="AAAAAA==",
        codecs=[{"name": "bytes"}],
    )
    write_json(path / "read" / "zarr.json", document)
    (path / "read" / "c").mkdir(exist_ok=True)
    (path / "read" / "c" / "0").write_bytes(np.array([1, 2], dtype="<i4").tobytes())

    for name in ("written", "read"):
        with record_warnings() as caught:
            array = zarr.open_array(path / name, mode="r")
        assert len(caught) == 1
        assert "Missing 'endian' for structured dtype" in str(caught[0].message)
    assert array[:]["x"].tolist() == [1, 2]


# --8<-- [end:bytes-codec-without-endian]


# --8<-- [start:variable-length-bytes]
def variable_length_bytes(path: Path) -> None:
    """Variable-length bytes are stored as `variable_length_bytes`; `bytes` is read too."""
    with record_warnings() as caught:
        zarr.create_array(
            path / "written", shape=(2,), dtype=VariableLengthBytes(), zarr_format=3, overwrite=True
        )
    assert read_json(path / "written" / "zarr.json")["data_type"] == "variable_length_bytes"
    assert UnstableSpecificationWarning in {warning.category for warning in caught}
    assert zarr.open_array(path / "written", mode="r")[0] == b""

    # The registered name, with a base64 fill value, is read and re-saved under the other name.
    codecs = [{"name": "vlen-bytes"}]
    document = array_v3(data_type="bytes", fill_value="AQI=", codecs=codecs)
    write_json(path / "registered" / "zarr.json", document)
    array = zarr.open_array(path / "registered", mode="r")
    assert array.fill_value == b"\x01\x02"
    with record_warnings():
        assert stored_again(array)["data_type"] == "variable_length_bytes"

    # The registered name with the fill value that zarr 3.0 wrote is rejected.
    document = array_v3(data_type="bytes", fill_value=[], codecs=codecs)
    write_json(path / "zarr_3_0" / "zarr.json", document)
    assert "Invalid type: []" in rejection(path / "zarr_3_0")


# --8<-- [end:variable-length-bytes]


# --8<-- [start:null-terminated-bytes]
def null_terminated_bytes(path: Path) -> None:
    """A NumPy `S` data type is stored under an unregistered name, with a warning."""
    with record_warnings() as caught:
        zarr.create_array(path, shape=(2,), dtype="S4", zarr_format=3, overwrite=True)
    assert read_json(path / "zarr.json")["data_type"] == {
        "name": "null_terminated_bytes",
        "configuration": {"length_bytes": 4},
    }
    assert UnstableSpecificationWarning in {warning.category for warning in caught}

    assert zarr.open_array(path, mode="r").dtype == np.dtype("S4")


# --8<-- [end:null-terminated-bytes]


# --8<-- [start:raw-bytes]
def raw_bytes(path: Path) -> None:
    """A NumPy `V` data type is stored under an unregistered name, with a warning."""
    with record_warnings() as caught:
        zarr.create_array(path, shape=(2,), dtype="V4", zarr_format=3, overwrite=True)
    assert read_json(path / "zarr.json")["data_type"] == {
        "name": "raw_bytes",
        "configuration": {"length_bytes": 4},
    }
    assert UnstableSpecificationWarning in {warning.category for warning in caught}

    assert zarr.open_array(path, mode="r").dtype == np.dtype("V4")


# --8<-- [end:raw-bytes]


# --8<-- [start:numcodecs-codec-names]
def numcodecs_codec_names(path: Path) -> None:
    """A numcodecs codec is stored as `numcodecs.<id>`; reading needs its `configuration`."""
    with record_warnings() as caught:
        zarr.create_array(
            path / "written",
            shape=(2,),
            dtype="int32",
            compressors=[Zlib(level=1)],
            zarr_format=3,
            overwrite=True,
        )
    stored = read_json(path / "written" / "zarr.json")["codecs"]
    assert isinstance(stored, list)
    assert stored[-1] == {"name": "numcodecs.zlib", "configuration": {"level": 1}}
    assert caught == []

    assert zarr.open_array(path / "written", mode="r")[:].tolist() == [0, 0]

    codecs = [{"name": "bytes", "configuration": {"endian": "little"}}, {"name": "numcodecs.zlib"}]
    write_json(path / "no_configuration" / "zarr.json", array_v3(codecs=codecs))
    assert "does not have a 'configuration' key" in rejection(path / "no_configuration")

    # numcodecs has a `json2` codec, but `zarr.codecs.numcodecs` does not.
    codecs = [{"name": "numcodecs.json2", "configuration": {}}]
    write_json(path / "not_wrapped" / "zarr.json", array_v3(codecs=codecs))
    assert "codec 'numcodecs.json2' is not available" in rejection(path / "not_wrapped")


# --8<-- [end:numcodecs-codec-names]


# --8<-- [start:v2-consolidated-group-entries]
def v2_consolidated_group_entries(path: Path) -> None:
    """A group entry in Zarr format 2 consolidated metadata carries an extra member."""
    group = zarr.create_group(path / "written", zarr_format=2, overwrite=True)
    group.create_group("child").create_group("grandchild")

    zarr.consolidate_metadata(path / "written", zarr_format=2)
    document = read_json(path / "written" / ".zmetadata")
    entries = document["metadata"]
    assert isinstance(entries, dict)
    member = {"kind": "inline", "must_understand": False, "metadata": {}}
    for key in ("child/.zgroup", "child/grandchild/.zgroup"):
        assert entries[key] == {"zarr_format": 2, "consolidated_metadata": member}
    written = zarr.open_consolidated(path / "written", zarr_format=2)

    # The same consolidated metadata without the member reads the same.
    for key in ("child/.zgroup", "child/grandchild/.zgroup"):
        entries[key] = {"zarr_format": 2}
    write_json(path / "conformant" / ".zmetadata", document)
    write_json(path / "conformant" / ".zgroup", {"zarr_format": 2})
    conformant = zarr.open_consolidated(path / "conformant", zarr_format=2)
    assert written.metadata.consolidated_metadata is not None
    assert written.metadata.consolidated_metadata == conformant.metadata.consolidated_metadata


# --8<-- [end:v2-consolidated-group-entries]


# --8<-- [start:nan-infinity-tokens]
def nan_infinity_tokens(path: Path) -> None:
    """A non-finite float in user attributes is stored as a token that is not JSON."""
    attributes = {"a": math.nan, "b": math.inf, "c": -math.inf}
    with record_warnings() as caught:
        zarr.create_group(path / "format_3", attributes=attributes, zarr_format=3, overwrite=True)
    stored = (path / "format_3" / "zarr.json").read_text(encoding="utf-8")
    assert '"a": NaN' in stored
    assert '"b": Infinity' in stored
    assert '"c": -Infinity' in stored
    assert caught == []

    with record_warnings() as caught:
        group = zarr.open_group(path / "format_3", mode="r")
    assert math.isnan(group.attrs["a"])
    assert group.attrs["b"] == math.inf
    assert group.attrs["c"] == -math.inf
    assert caught == []

    with record_warnings() as caught:
        zarr.create_group(path / "format_2", attributes=attributes, zarr_format=2, overwrite=True)
        group = zarr.open_group(path / "format_2", mode="r")
    stored = (path / "format_2" / ".zattrs").read_text(encoding="utf-8")
    assert '"a": NaN' in stored
    assert '"b": Infinity' in stored
    assert '"c": -Infinity' in stored
    assert math.isnan(group.attrs["a"])
    assert caught == []


# --8<-- [end:nan-infinity-tokens]


# --8<-- [start:chunk-size-zero]
def chunk_size_zero(path: Path) -> None:
    """A regular chunk size of 0 is read as 1; on an axis of positive length, with a warning."""
    for name, shape, size in (
        ("positive_length", 20, 0),
        ("false", 20, False),
        ("zero_length", 0, 0),
    ):
        grid = {"name": "regular", "configuration": {"chunk_shape": [size]}}
        write_json(path / name / "zarr.json", array_v3(shape=[shape], chunk_grid=grid))
        write_json(path / name / "format_2" / ".zarray", array_v2(shape=[shape], chunks=[size]))

        for stored in (path / name, path / name / "format_2"):
            with record_warnings() as caught:
                array = zarr.open_array(stored, mode="r")
            assert array.chunks == (1,)
            if shape == 0:
                assert caught == []
            else:
                assert len(caught) == 1
                assert "The array holds only its fill value" in str(caught[0].message)

    # Writing a chunk first stores the repaired metadata, so the chunk is stored under it.
    grid = {"name": "regular", "configuration": {"chunk_shape": [0]}}
    shutil.rmtree(path / "written_to", ignore_errors=True)
    write_json(path / "written_to" / "zarr.json", array_v3(shape=[20], chunk_grid=grid))
    with record_warnings():
        zarr.open_array(path / "written_to", mode="r+")[:2] = 1
    repaired = {"name": "regular", "configuration": {"chunk_shape": [1]}}
    assert read_json(path / "written_to" / "zarr.json")["chunk_grid"] == repaired
    assert sorted(chunk.name for chunk in (path / "written_to" / "c").iterdir()) == ["0", "1"]
    assert zarr.open_array(path / "written_to", mode="r")[:3].tolist() == [1, 1, 0]

    # Consolidating copies the metadata as it is stored, without the repair.
    entry = consolidated(path / "consolidated", array_v3(shape=[20], chunk_grid=grid))
    assert entry["chunk_grid"] == grid


# --8<-- [end:chunk-size-zero]


# --8<-- [start:chunk-size-true]
def chunk_size_true(path: Path) -> None:
    """A chunk size of JSON `true` is read as 1, without a warning."""
    grid = {"name": "regular", "configuration": {"chunk_shape": [True]}}
    write_json(path / "regular" / "zarr.json", array_v3(chunk_grid=grid))
    write_json(path / "format_2" / ".zarray", array_v2(chunks=[True]))
    inner = [{"name": "bytes", "configuration": {"endian": "little"}}]
    sharding = {
        "chunk_shape": [True],
        "codecs": inner,
        "index_codecs": [*inner, {"name": "crc32c"}],
    }
    codecs = [{"name": "sharding_indexed", "configuration": sharding}]
    write_json(path / "sharding" / "zarr.json", array_v3(codecs=codecs))
    edges = {"kind": "inline", "chunk_shapes": [[True, 19]]}
    grid = {"name": "rectilinear", "configuration": edges}
    write_json(path / "rectilinear" / "zarr.json", array_v3(chunk_grid=grid))

    stored: dict[str, object] = {}
    for name in ("regular", "format_2", "sharding", "rectilinear"):
        with zarr.config.set({"array.rectilinear_chunks": True}), record_warnings() as caught:
            stored[name] = stored_again(zarr.open_array(path / name, mode="r"))
        assert caught == []
    # As JSON text, because `True == 1` in Python.
    assert '"chunk_shape": [1]' in json.dumps(stored["regular"])
    assert '"chunks": [1]' in json.dumps(stored["format_2"])
    assert '"chunk_shape": [1]' in json.dumps(stored["sharding"])
    assert '"chunk_shapes": [[1, 19]]' in json.dumps(stored["rectilinear"])


# --8<-- [end:chunk-size-true]


# --8<-- [start:regular-grid-edge-lists]
def regular_grid_edge_lists(path: Path) -> None:
    """A `regular` grid that lists chunk edge lengths is read as a rectilinear grid."""
    grid = {"name": "regular", "configuration": {"chunk_shape": [2, [5, 10, 5]]}}
    write_json(path / "read" / "zarr.json", array_v3(shape=[4, 20], chunk_grid=grid))

    # Reading needs no flag. Storing the rectilinear grid it was read as does.
    refusal = ""
    with zarr.config.set({"array.rectilinear_chunks": False}):
        with record_warnings() as caught:
            array = zarr.open_array(path / "read", mode="r")
        try:
            stored_again(array)
        except ValueError as error:
            refusal = str(error)
    assert len(caught) == 1
    assert "The stored chunk grid is named 'regular'" in str(caught[0].message)
    assert "Rectilinear chunk grids are experimental and disabled by default" in refusal
    with zarr.config.set({"array.rectilinear_chunks": True}):
        assert stored_again(array)["chunk_grid"] == {
            "name": "rectilinear",
            "configuration": {"kind": "inline", "chunk_shapes": [2, [5, 10, 5]]},
        }

    # Consolidating copies the metadata as it is stored, without the repair.
    entry = consolidated(path / "consolidated", array_v3(shape=[4, 20], chunk_grid=grid))
    assert entry["chunk_grid"] == grid


# --8<-- [end:regular-grid-edge-lists]


# --8<-- [start:rectilinear-float-edges]
def rectilinear_float_edges(path: Path) -> None:
    """An integral float is read as a rectilinear chunk edge length, and nowhere else."""
    grid = {"name": "rectilinear", "configuration": {"kind": "inline", "chunk_shapes": [[4.0, 16]]}}
    write_json(path / "rectilinear" / "zarr.json", array_v3(chunk_grid=grid))
    with zarr.config.set({"array.rectilinear_chunks": True}), record_warnings() as caught:
        stored = stored_again(zarr.open_array(path / "rectilinear", mode="r"))
    # As JSON text, because `4.0 == 4` in Python.
    assert '"chunk_shapes": [[4, 16]]' in json.dumps(stored)
    assert caught == []

    grid = {"name": "regular", "configuration": {"chunk_shape": [5.0]}}
    write_json(path / "regular" / "zarr.json", array_v3(chunk_grid=grid))
    assert "chunk edge length must be an int, got 5.0" in rejection(path / "regular")


# --8<-- [end:rectilinear-float-edges]


# --8<-- [start:v2-empty-filters]
def v2_empty_filters(path: Path) -> None:
    """Zarr format 2 `filters: []` is read as `filters: null`, with a warning."""
    write_json(path / ".zarray", array_v2(filters=[]))

    with record_warnings() as caught:
        array = zarr.open_array(path, mode="r")
    assert stored_again(array)["filters"] is None
    assert len(caught) == 1
    assert "Found an empty list of filters" in str(caught[0].message)


# --8<-- [end:v2-empty-filters]


# --8<-- [start:consolidated-metadata-null]
def consolidated_metadata_null(path: Path) -> None:
    """A group with `"consolidated_metadata": null` is read as one with none."""
    document = {"zarr_format": 3, "node_type": "group", "consolidated_metadata": None}
    write_json(path / "zarr.json", document)

    with record_warnings() as caught:
        group = zarr.open_group(path, mode="r")
    assert group.metadata.consolidated_metadata is None
    assert caught == []


# --8<-- [end:consolidated-metadata-null]


# --8<-- [start:v2-datetime-without-unit]
def v2_datetime_without_unit(path: Path) -> None:
    """A Zarr format 2 `datetime64` or `timedelta64` with no unit is read."""
    for name, typestr in (("datetime64", "<M8"), ("timedelta64", "<m8")):
        write_json(path / name / ".zarray", array_v2(dtype=typestr, fill_value=None))

        with record_warnings() as caught:
            array = zarr.open_array(path / name, mode="r")
        assert array.dtype == np.dtype(typestr)
        assert stored_again(array)["dtype"] == f"{typestr}[generic]"
        assert caught == []

    # Values other than NaT are read too, although NumPy cannot print them.
    write_json(path / "fill_0" / ".zarray", array_v2(dtype="<M8", fill_value=0))
    assert zarr.open_array(path / "fill_0", mode="r")[:].view("int64").tolist() == [0] * 20


# --8<-- [end:v2-datetime-without-unit]


# --8<-- [start:numeric-fill-value-spellings]
def numeric_fill_value_spellings(path: Path) -> None:
    """A numeric fill value spelled as a float or a string is read as the number."""
    # The data type, the stored fill value, and the JSON text of the fill value re-saved.
    spellings: list[tuple[str, object, str]] = [
        ("int32", 0.0, "0"),
        ("int32", "42", "42"),
        ("float64", "3.14", "3.14"),
        ("float64", "1e5", "100000.0"),
        ("float64", "nan", '"NaN"'),
    ]
    typestrs = {"int32": "<i4", "float64": "<f8"}
    for index, (data_type, fill_value, resaved) in enumerate(spellings):
        document = array_v3(data_type=data_type, fill_value=fill_value)
        write_json(path / f"format_3_{index}" / "zarr.json", document)
        document = array_v2(dtype=typestrs[data_type], fill_value=fill_value)
        write_json(path / f"format_2_{index}" / ".zarray", document)

        for name in (f"format_3_{index}", f"format_2_{index}"):
            with record_warnings() as caught:
                array = zarr.open_array(path / name, mode="r")
            assert json.dumps(stored_again(array)["fill_value"]) == resaved
            assert caught == []


# --8<-- [end:numeric-fill-value-spellings]


# --8<-- [start:string-fill-value-number]
def string_fill_value_number(path: Path) -> None:
    """A number as the fill value of a variable-length string array is read as a string."""
    document = array_v2(dtype="|O", filters=[{"id": "vlen-utf8"}], fill_value=0)
    write_json(path / "format_2" / ".zarray", document)
    document = array_v3(data_type="string", fill_value=0, codecs=[{"name": "vlen-utf8"}])
    write_json(path / "format_3" / "zarr.json", document)

    for name in ("format_2", "format_3"):
        with record_warnings() as caught:
            array = zarr.open_array(path / name, mode="r")
        assert array.fill_value == "0"
        assert json.dumps(stored_again(array)["fill_value"]) == '"0"'
        assert caught == []


# --8<-- [end:string-fill-value-number]


REPRODUCERS = (
    structured_data_type,
    bytes_codec_without_endian,
    variable_length_bytes,
    null_terminated_bytes,
    raw_bytes,
    numcodecs_codec_names,
    v2_consolidated_group_entries,
    nan_infinity_tokens,
    chunk_size_zero,
    chunk_size_true,
    regular_grid_edge_lists,
    rectilinear_float_edges,
    v2_empty_filters,
    consolidated_metadata_null,
    v2_datetime_without_unit,
    numeric_fill_value_spellings,
    string_fill_value_number,
)


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp())
    for reproduce in REPRODUCERS:
        name = reproduce.__name__.replace("_", "-")
        path = root / name
        reproduce(path)
        print(f"{name}: as documented ({path})")


if __name__ == "__main__":
    main()
