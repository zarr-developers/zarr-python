# Metadata compatibility

This page lists kinds of stored metadata that `zarr` reads or writes although
the [Zarr specifications](https://zarr-specs.readthedocs.io/) forbid writing
them (non-conformant), or although they use a name that the
[zarr-extensions registry](https://github.com/zarr-developers/zarr-extensions)
does not define (unregistered). Other Zarr implementations may refuse to read
such metadata, or read it differently.

The list covers three sources of such metadata:

- metadata that this version of `zarr` writes;
- metadata that an earlier release of `zarr` wrote, and that this version reads;
- metadata that other software wrote, and that `zarr` reads on purpose.

It does not list every invalid metadata document that `zarr` reads. A document
that `zarr` reads only because it does not check for the problem is not listed.

For each kind of metadata, the list says which software wrote it, how this
version of `zarr` reads it, and whether other implementations read it (the section
[Other implementations tested](#other-implementations-tested) says which versions). Some are read by a repair: `zarr`
reads the metadata as the valid metadata it was meant to be, and stores that
valid metadata the next time it writes the array's metadata. Where a repair
needs you to act, opening the array warns and says what to do.

Each entry has a name, such as [`chunk-size-zero`](#chunk-size-zero), which
is also the link to the entry. The same name labels the entry's reproducer and
the cases that write its metadata with old releases (see
[Reproducing the entries](#reproducing-the-entries)). An entry keeps its name
when its text changes, so that links and references to it keep working.

## Written by this version

### `structured-data-type` {#structured-data-type}

**The `structured` data type: `"name": "structured"`, fields as `[name, data_type]` pairs, and a base64 fill value** (non-conformant)

- Written by: `zarr` 3.1.x for every structured data type; this version of `zarr` writes it only for a `zarr.dtype.Structured` constructed explicitly
- Current behavior: Read as the `struct` data type, which is how the zarr-extensions registry defines it: a legacy alias that implementations must read and must not write. Reading it gives no warning of its own; the `bytes` codec that `zarr` stores with it gives the warning of [`bytes-codec-without-endian`](#bytes-codec-without-endian). Written with an `UnstableSpecificationWarning`.
- Other implementations: tensorstore reads it, field by field. zarrs rejects the `structured` name.

??? example "Reproduce"

    ```python exec="false" reason="pymdownx snippet include directive, not python source"
    --8<-- "examples/metadata_compatibility/metadata_compatibility.py:structured-data-type"
    ```

### `bytes-codec-without-endian` {#bytes-codec-without-endian}

**A `bytes` codec with no `endian` (`{"name": "bytes"}`) on an array whose structured data type has multi-byte fields** (non-conformant)

- Written by: `zarr` 3.1.x, for every structured data type with multi-byte fields; this version of `zarr` writes it only for a `zarr.dtype.Structured` constructed explicitly
- Current behavior: Read as little-endian, with a warning, as the zarr-extensions registry requires for the `structured` data type.
- Other implementations: tensorstore reads it, field by field, as little-endian. zarrs reads no `structured` data type.

??? example "Reproduce"

    ```python exec="false" reason="pymdownx snippet include directive, not python source"
    --8<-- "examples/metadata_compatibility/metadata_compatibility.py:bytes-codec-without-endian"
    ```

### `variable-length-bytes` {#variable-length-bytes}

**The `"variable_length_bytes"` data type** (unregistered)

- Written by: `zarr` 3.1.0 and later, for variable-length bytes, where `zarr` 3.0 wrote the registered name `bytes`
- Current behavior: Read, and so is the registered name `bytes` with a base64 fill value; the other fill value the registry defines for `bytes`, an array of integers such as the `[]` that `zarr` 3.0 wrote, is rejected. Written with an `UnstableSpecificationWarning`; re-saving metadata that names `bytes` stores `variable_length_bytes`.
- Other implementations: zarrs reads it. tensorstore rejects the name.

??? example "Reproduce"

    ```python exec="false" reason="pymdownx snippet include directive, not python source"
    --8<-- "examples/metadata_compatibility/metadata_compatibility.py:variable-length-bytes"
    ```

### `null-terminated-bytes` {#null-terminated-bytes}

**The `"null_terminated_bytes"` data type, for NumPy `S` data types** (unregistered)

- Written by: `zarr` 3.1.0 and later
- Current behavior: Read. Written with an `UnstableSpecificationWarning`.
- Other implementations: zarrs and tensorstore reject the name.

??? example "Reproduce"

    ```python exec="false" reason="pymdownx snippet include directive, not python source"
    --8<-- "examples/metadata_compatibility/metadata_compatibility.py:null-terminated-bytes"
    ```

### `raw-bytes` {#raw-bytes}

**The `"raw_bytes"` data type, for NumPy `V` data types** (unregistered)

- Written by: `zarr` 3.1.0 and later
- Current behavior: Read. Written with an `UnstableSpecificationWarning`.
- Other implementations: tensorstore opens it as an array of bytes with an extra trailing dimension. zarrs rejects the name.

??? example "Reproduce"

    ```python exec="false" reason="pymdownx snippet include directive, not python source"
    --8<-- "examples/metadata_compatibility/metadata_compatibility.py:raw-bytes"
    ```

### `numcodecs-codec-names` {#numcodecs-codec-names}

**Codecs named `numcodecs.<id>` (`numcodecs.delta`, `numcodecs.bz2`, ...), with the numcodecs configuration of the codec** (unregistered)

- Written by: `zarr` 3.1.3 and later, through `zarr.codecs.numcodecs`, which the Zarr format 3 conversion of `zarr migrate` also uses; before that, numcodecs' `numcodecs.zarr3` module wrote the same names
- Current behavior: Read when `zarr.codecs.numcodecs` has a codec of that id, which it has for some of the numcodecs codecs; the `configuration` member is required, and is passed to numcodecs as it is. Written without a warning.
- Other implementations: zarrs reads some of these codecs (`numcodecs.zlib`, `numcodecs.bz2`, `numcodecs.fixedscaleoffset`) and rejects others (`numcodecs.delta`, `numcodecs.lz4`, `numcodecs.crc32`). tensorstore rejects every one tested.

??? example "Reproduce"

    ```python exec="false" reason="pymdownx snippet include directive, not python source"
    --8<-- "examples/metadata_compatibility/metadata_compatibility.py:numcodecs-codec-names"
    ```

### `v2-consolidated-group-entries` {#v2-consolidated-group-entries}

**Zarr format 2 consolidated metadata (`.zmetadata`) whose group entries carry a `consolidated_metadata` member** (non-conformant)

- Written by: `zarr` 3.0.0 and later
- Current behavior: Written for every child group entry, always with no members. Read; the member does not change what is read.
- Other implementations: zarrs opens the group; `zarr` 2.18.7 opens the consolidated group.

??? example "Reproduce"

    ```python exec="false" reason="pymdownx snippet include directive, not python source"
    --8<-- "examples/metadata_compatibility/metadata_compatibility.py:v2-consolidated-group-entries"
    ```

### `nan-infinity-tokens` {#nan-infinity-tokens}

**The tokens `NaN`, `Infinity` and `-Infinity` in a metadata document, which are not JSON, for a non-finite float in user attributes** (non-conformant)

- Written by: `zarr` 2, and `zarr` 3.1.1 and later, in every metadata document; `zarr` 3.0 wrote the tokens in some metadata documents, and in others wrote the strings `"NaN"`, `"Infinity"` and `"-Infinity"` or refused to write them; `zarr` 3.1.0 refused to write them
- Current behavior: Read silently in any metadata document. Written without a warning.
- Other implementations: zarrs rejects the document (`zarr.json`, or `.zattrs` with Zarr format 2), and tensorstore rejects such a `zarr.json`. tensorstore reads a Zarr format 2 array, whose `.zattrs` it does not read; `zarr` 2.18.7 reads it.

??? example "Reproduce"

    ```python exec="false" reason="pymdownx snippet include directive, not python source"
    --8<-- "examples/metadata_compatibility/metadata_compatibility.py:nan-infinity-tokens"
    ```

## Read, but not written, by this version

### `chunk-size-zero` {#chunk-size-zero}

**A regular chunk size of `0` or `false` (Zarr format 2 `chunks`, Zarr format 3 `regular` `chunk_shape`)** (non-conformant)

- Written by: `zarr` 2 and `zarr` 3.0.0 to 3.2.1 for an explicit chunk size of `0` or `False` in a Zarr format 2 array, and `zarr` 3.0.0 to 3.1.6 in a Zarr format 3 array. On a zero-length axis, `zarr.open` also wrote it: by default in `zarr` 3.0.0 to 3.0.8, and with `chunks=-1` in `zarr` 2 and `zarr` 3.0.0 to 3.3.0 for Zarr format 2, and `zarr` 3.0.0 to 3.1.6 for Zarr format 3
- Current behavior: Repaired: read as chunk size 1 (the inner chunk size of a sharded array). Silent on a zero-length axis; on an axis of positive length it warns that the array holds only its fill value. Writing chunks first stores the repaired metadata. `zarr.consolidate_metadata` copies the array's metadata into the consolidated metadata as it is stored, without the repair.
- Other implementations: zarrs and tensorstore reject it. `zarr` 2.18.7 fails to open it on a zero-length axis.

??? example "Reproduce"

    ```python exec="false" reason="pymdownx snippet include directive, not python source"
    --8<-- "examples/metadata_compatibility/metadata_compatibility.py:chunk-size-zero"
    ```

### `chunk-size-true` {#chunk-size-true}

**A chunk size of JSON `true`, in a regular chunk shape, in the inner chunk shape of a sharding codec, or as a rectilinear chunk edge length** (non-conformant)

- Written by: `zarr` 3.0.0 to 3.1.5 for a chunk size of `True`, and `zarr` 3.2 for one in a Zarr format 3 array
- Current behavior: Repaired silently: read as 1.
- Other implementations: zarrs and tensorstore reject it, in every place it was tested (regular chunk shape, sharding inner chunk shape, rectilinear edges; tensorstore reads no rectilinear grid). `zarr` 2.18.7 reads the Zarr format 2 form.

??? example "Reproduce"

    ```python exec="false" reason="pymdownx snippet include directive, not python source"
    --8<-- "examples/metadata_compatibility/metadata_compatibility.py:chunk-size-true"
    ```

### `regular-grid-edge-lists` {#regular-grid-edge-lists}

**A `regular` chunk grid whose `chunk_shape` mixes chunk sizes with lists of chunk edge lengths, such as `[2, [5, 10, 5]]`** (non-conformant)

- Written by: `zarr` 3.2.0 and 3.2.1 for `chunks=(2, (5, 10, 5))`
- Current behavior: Repaired with a warning: read as the rectilinear chunk grid it describes, without the `array.rectilinear_chunks` flag. Re-saving the metadata, or writing chunks, stores that rectilinear grid, which requires the flag. `zarr.consolidate_metadata` copies the array's metadata into the consolidated metadata as it is stored, without the repair.
- Other implementations: zarrs and tensorstore reject it.

??? example "Reproduce"

    ```python exec="false" reason="pymdownx snippet include directive, not python source"
    --8<-- "examples/metadata_compatibility/metadata_compatibility.py:regular-grid-edge-lists"
    ```

### `rectilinear-float-edges` {#rectilinear-float-edges}

**A rectilinear chunk edge length that is an integral JSON float, such as `4.0`** (non-conformant)

- Written by: `zarr` 3.2 for float chunk edges
- Current behavior: Repaired silently: read as the integer it equals. A float anywhere else in a chunk grid is rejected.
- Other implementations: zarrs rejects it (it reads a rectilinear grid with integer edges). tensorstore reads no rectilinear grid.

??? example "Reproduce"

    ```python exec="false" reason="pymdownx snippet include directive, not python source"
    --8<-- "examples/metadata_compatibility/metadata_compatibility.py:rectilinear-float-edges"
    ```

### `v2-empty-filters` {#v2-empty-filters}

**Zarr format 2 `filters: []`** (non-conformant)

- Written by: `zarr` 3.0.0 to 3.0.3 for `filters=[]`
- Current behavior: Read as `filters: null`, with a warning.
- Other implementations: zarrs, tensorstore and `zarr` 2.18.7 read it.

??? example "Reproduce"

    ```python exec="false" reason="pymdownx snippet include directive, not python source"
    --8<-- "examples/metadata_compatibility/metadata_compatibility.py:v2-empty-filters"
    ```

### `consolidated-metadata-null` {#consolidated-metadata-null}

**A Zarr format 3 group with `"consolidated_metadata": null`** (non-conformant)

- Written by: `zarr` 3.0.0 to 3.1.3, for every Zarr format 3 group
- Current behavior: Read silently as a group with no consolidated metadata.
- Other implementations: zarrs opens the group.

??? example "Reproduce"

    ```python exec="false" reason="pymdownx snippet include directive, not python source"
    --8<-- "examples/metadata_compatibility/metadata_compatibility.py:consolidated-metadata-null"
    ```

### `v2-datetime-without-unit` {#v2-datetime-without-unit}

**A Zarr format 2 `datetime64` or `timedelta64` data type with no unit (`"<M8"`, `"<m8"`)** (non-conformant)

- Written by: `zarr` 3.0.0 to 3.4.2, for a NumPy `datetime64` or `timedelta64` data type with no unit
- Current behavior: Read as the NumPy data type with no unit. NumPy cannot print a `datetime64` value of that data type other than NaT, so printing such an array can raise an error although reading it works. Re-saving stores the unit in brackets (`"<M8[generic]"`), which is what this version of `zarr` writes for such a data type.
- Other implementations: `zarr` 2.18.7 reads it, except a `datetime64` array with an integer fill value, which it rejects. zarrs and tensorstore read no Zarr format 2 `datetime64` or `timedelta64` data type, with or without a unit.

??? example "Reproduce"

    ```python exec="false" reason="pymdownx snippet include directive, not python source"
    --8<-- "examples/metadata_compatibility/metadata_compatibility.py:v2-datetime-without-unit"
    ```

### `numeric-fill-value-spellings` {#numeric-fill-value-spellings}

**An integer fill value written as an integral float (`0.0`) or as a string (`"42"`), or a float fill value written as any other string that Python's `float` reads (`"3.14"`, `"1e5"`, `"nan"`)** (non-conformant)

- Written by: Other software; found in public data. No `zarr` release wrote it.
- Current behavior: Read silently as the number it spells; re-saving stores that number.
- Other implementations: zarrs rejects every form. tensorstore reads an integer fill value of `0.0` and rejects the string forms. `zarr` 2.18.7 reads the Zarr format 2 string form.

??? example "Reproduce"

    ```python exec="false" reason="pymdownx snippet include directive, not python source"
    --8<-- "examples/metadata_compatibility/metadata_compatibility.py:numeric-fill-value-spellings"
    ```

### `string-fill-value-number` {#string-fill-value-number}

**A number as the fill value of a variable-length string array** (non-conformant)

- Written by: `zarr` 2, which gave such arrays a fill value of `0` by default; `zarr` 3.0 for a Zarr format 2 array created with a fill value of `0`
- Current behavior: Read silently as the string the number prints as (`0` as `"0"`), in both Zarr formats; re-saving stores that string.
- Other implementations: zarrs and `zarr` 2.18.7 read the Zarr format 2 form; zarrs rejects the Zarr format 3 form. tensorstore reads no variable-length string array.

??? example "Reproduce"

    ```python exec="false" reason="pymdownx snippet include directive, not python source"
    --8<-- "examples/metadata_compatibility/metadata_compatibility.py:string-fill-value-number"
    ```

## Other implementations tested

zarrs 0.23.14 (Rust crate, `Array::open` then reading every element, else `Group::open`), tensorstore 0.1.85 (`zarr` and `zarr3` drivers, which open arrays only), and `zarr` 2.18.7 (Zarr format 2 only), each against a sample store of every entry, on 2026-10-10 (on 2026-11-29 for the data types with no unit).

## Reproducing the entries

The code under each "Reproduce" is a function of
[`examples/metadata_compatibility/metadata_compatibility.py`](https://github.com/zarr-developers/zarr-python/blob/main/examples/metadata_compatibility/metadata_compatibility.py),
which the test suite runs. Each function stores arrays or groups with one kind
of metadata, and asserts that `zarr` reads or writes them as this page says.
Each function is named after its entry, with `_` for `-`. Given a directory,
the script keeps the stores there, one directory per entry, named after it, for
reading with another Zarr implementation.

The reproducers write by hand the metadata that old releases wrote. Two scripts
in
[`examples/metadata_compatibility/releases/`](https://github.com/zarr-developers/zarr-python/tree/main/examples/metadata_compatibility/releases)
get it from the releases themselves. `write_with_release.py` runs with a
release and writes the metadata of one case:

```bash
uv run --no-project --python 3.12 --with "zarr==3.0.0" \
  python examples/metadata_compatibility/releases/write_with_release.py samples chunk-size-true/format-3
```

`check_written_by.py` runs every case with `zarr` 2.18.7, standing for `zarr` 2,
and with every `zarr` 3 release, and reports every case where the releases that
wrote the metadata differ from the "Written by" line. Each case is named
after its entry, followed by the variant it writes, as in
`chunk-size-zero/explicit-0/format-2`. The test suite does not run these scripts, because they need network access and an environment per release.

The functions use these helpers:

```python exec="false" reason="pymdownx snippet include directive, not python source"
--8<-- "examples/metadata_compatibility/metadata_compatibility.py:helpers"
```
