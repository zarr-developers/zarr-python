# zarr-storage

`zarr-storage` is where zarr-python's storage code moves to, and where its next
store API is developed
([zarr-python#4682](https://github.com/zarr-developers/zarr-python/issues/4682)).

`zarr_storage.legacy` holds the store interface of zarr-python 3 and its stores:
memory, local files, zip files, fsspec and obstore. The module `zarr.X` is
`zarr_storage.legacy.X`. The package does not depend on `zarr`.

Use `zarr.storage` with `zarr` for now. Until `zarr` depends on this package,
`zarr_storage.legacy` is a copy with classes of its own, and `zarr` does not
accept its stores. It reads zarr's entry-point groups, so a URL pipeline adapter or
buffer class written for `zarr` doesn't work with it yet either.

```
pip install zarr-storage
```

The `remote` extra adds fsspec and obstore, and the `testing` extra adds what the
store conformance suite needs.

- Documentation: https://zarr-storage.readthedocs.io/
- Changelog: [`CHANGELOG.md`](https://github.com/zarr-developers/zarr-python/blob/main/packages/zarr-storage/CHANGELOG.md)

## Development

`src/zarr_storage/legacy` is generated from zarr's store code in `src/zarr`. Make
changes there, then run `just zarr-storage sync-legacy`; CI fails if the two
differ. Both the copy and this rule go away once `zarr` depends on this package.
