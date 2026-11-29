# Metadata compatibility reproducers

This example reproduces the entries of the
[Metadata compatibility](https://zarr.readthedocs.io/en/latest/metadata-compatibility/)
page: kinds of stored metadata that `zarr` reads or writes although the Zarr
specifications forbid writing them, or although they use a name the
zarr-extensions registry does not define.

Each function in `metadata_compatibility.py` stores a small array or group with
one kind of such metadata, and asserts that `zarr` reads or writes it as the
page says. The page shows each function under the entry it reproduces.

## Running the Example

```bash
uv run examples/metadata_compatibility/metadata_compatibility.py
```

Give it a directory to keep the stores, one per function, for reading with
another Zarr implementation:

```bash
uv run examples/metadata_compatibility/metadata_compatibility.py samples
```
