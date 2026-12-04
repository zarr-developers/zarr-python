# zarr-storage

`zarr-storage` is where zarr-python's storage code moves to, and where its next
store API is developed
([zarr-python#4682](https://github.com/zarr-developers/zarr-python/issues/4682)).

`zarr_storage.legacy` holds the store interface of zarr-python 3 and its stores:
memory, local files, zip files, fsspec and obstore. The module `zarr.X` is
`zarr_storage.legacy.X`. The package does not depend on `zarr`.

!!! note

    Use `zarr.storage` with `zarr` for now. Until `zarr` depends on this package,
    `zarr_storage.legacy` is a copy with classes of its own, and `zarr` does not
    accept its stores. It reads zarr's entry-point groups, so a URL pipeline adapter or
    buffer class written for `zarr` doesn't work with it yet either.

## Install

```
pip install zarr-storage
```

The `remote` extra adds fsspec and obstore, for `FsspecStore` and `ObjectStore`.
The `testing` extra adds what the store conformance suite needs.

## Use

```python
import asyncio

from zarr_storage.legacy import MemoryStore
from zarr_storage.legacy.buffer import cpu, default_buffer_prototype


async def main() -> None:
    store = MemoryStore()
    await store.set("c/0/0", cpu.Buffer.from_bytes(b"value"))
    value = await store.get("c/0/0", default_buffer_prototype())
    print(value.to_bytes())  # b'value'


asyncio.run(main())
```

See the [API reference](api/index.md).
