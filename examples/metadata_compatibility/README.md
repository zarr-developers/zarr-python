# Metadata compatibility reproducers

This example reproduces the entries of the
[Metadata compatibility](https://zarr.readthedocs.io/en/latest/metadata-compatibility/)
page: kinds of stored metadata that `zarr` reads or writes although the Zarr
specifications forbid writing them, or although they use a name the
zarr-extensions registry does not define.

Each function in `metadata_compatibility.py` stores a small array or group with
one kind of such metadata, and asserts that `zarr` reads or writes it as the
page says. The page shows each function under the entry it reproduces; the
function is named after the entry (`chunk-size-zero` is `chunk_size_zero`).

## Running the Example

```bash
uv run examples/metadata_compatibility/metadata_compatibility.py
```

Give it a directory to keep the stores, one per entry, named after it, for reading with
another Zarr implementation:

```bash
uv run examples/metadata_compatibility/metadata_compatibility.py samples
```

## Writing the metadata with old releases

The reproducers write by hand, as JSON, the metadata that old releases wrote. The
scripts in `releases/` get it from the releases themselves, so the "Written by"
lines of the page can be checked. The test suite does not run them: they need
network access and an environment per release.

`releases/write_with_release.py` runs with a release of `zarr`. For each case it
names (every case, if it names none) it writes the metadata with the API call the
page names, prints every metadata document it stored, and says whether the
release wrote that metadata:

```bash
uv run --no-project --python 3.12 --with "zarr==3.0.0" \
  python examples/metadata_compatibility/releases/write_with_release.py samples chunk-size-true/format-3
```

The stores it leaves under `samples` can be opened with this checkout, or with
another Zarr implementation.

`releases/check_written_by.py` runs every case with `zarr` 2.18.7 and every
`zarr` 3 release, and reports every case where the releases that wrote the
metadata differ from the page:

```bash
uv run examples/metadata_compatibility/releases/check_written_by.py
```
