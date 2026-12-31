# Runtime configuration {#config-runtime-configuration}

[`zarr.config`][] is responsible for managing the configuration of zarr and
is based on the [donfig](https://github.com/pytroll/donfig) Python library.

Configuration values can be set using code like the following:

```python exec="true" session="config" source="above" result="ansi"
import zarr

zarr.config.set({'array.order': 'F'})

print(zarr.config.get('array.order'))
```

`zarr.config.set` can also be used as a context manager, which restores the
previous configuration on exit, and `zarr.config.reset` restores the default
configuration:

```python exec="true" session="config" source="above" result="ansi"
zarr.config.reset()

with zarr.config.set({'array.order': 'F'}):
    print(zarr.config.get('array.order'))

print(zarr.config.get('array.order'))
```

Alternatively, configuration values can be set using environment variables, e.g.
`ZARR_ARRAY__ORDER=F`.

The configuration can also be read from a YAML file in standard locations.
For more information, see the
[donfig documentation](https://donfig.readthedocs.io/en/latest/).

Configuration options include the following:

- Default Zarr format `default_zarr_format`
- Default array order in memory `array.order`
- Whether empty chunks are written to storage `array.write_empty_chunks`
- Enable experimental rectilinear chunks `array.rectilinear_chunks`
- Whether missing chunks are filled with the array's fill value on read `array.read_missing_chunks` (default `True`). Set to `False` to raise a [`ChunkNotFoundError`][zarr.errors.ChunkNotFoundError] instead.
- Whether data encoded with the `pickle` codec can be read `array.allow_unsafe_pickle_decode` (default `False`). Unpickling can execute arbitrary code, so only enable this for data from a source you trust, e.g. with `zarr.config.set({'array.allow_unsafe_pickle_decode': True})` or the environment variable `ZARR_ARRAY__ALLOW_UNSAFE_PICKLE_DECODE=True`. While it is disabled, reading such data raises a [`PickleCodecDisabledError`][zarr.errors.PickleCodecDisabledError]. Writing with the `pickle` codec is not affected. numcodecs has a separate opt-in for the same reason (`numcodecs.pickles.ALLOW_UNSAFE_PICKLE_DECODE = True`, or `NUMCODECS_ALLOW_UNSAFE_PICKLE_DECODE=1` before importing numcodecs); both must be enabled to read pickled data.
- Async and threading options, e.g. `async.concurrency` and `threading.max_workers`
- The most bytes that a compressor may decompress a chunk to `codec_pipeline.max_decompressed_nbytes` (default `None`). By default there is only a limit where the metadata of the array says how large a chunk is. Set it to a positive integer, e.g. with `zarr.config.set({'codec_pipeline.max_decompressed_nbytes': 64 * 2**20})` or the environment variable `ZARR_CODEC_PIPELINE__MAX_DECOMPRESSED_NBYTES=67108864`, to raise a `ValueError` for every chunk that decompresses to more than that. It only affects some codecs, see [Limit on the decompressed size](arrays.md#limit-on-the-decompressed-size).
- Selections of implementations of codecs, codec pipelines and buffers
- Enabling GPU support with `zarr.config.enable_gpu()`. See [GPU support](gpu.md) for more.
- Control request merging when reading multiple chunks from the same shard with `array.sharding_coalesce_max_gap_bytes` and `array.sharding_coalesce_max_bytes`. Reads of nearby chunks are coalesced into a single request to the store when separated by at most `sharding_coalesce_max_gap_bytes` and the resulting merged read is no larger than `sharding_coalesce_max_bytes`.

For selecting custom implementations of codecs, pipelines, buffers and ndbuffers,
first register the implementations in the registry and then select them in the config.
For example, an implementation of the bytes codec in a class `'custompackage.NewBytesCodec'`,
requires the value of `codecs.bytes` to be `'custompackage.NewBytesCodec'`.

## Codecs

Zarr and zarr-python split the logical codec definition from the implementation.
The Zarr metadata serialized in the store specifies just the codec name and
configuration. To resolve the specific implementation, a Python class, that's
used at runtime to encode or decode data, zarr-python looks up the codec name
in the codec registry.

For example, after calling `zarr.config.enable_gpu()`, an nvcomp-based
codec will be used:

```python exec="true" session="config" source="above" result="ansi"
with zarr.config.enable_gpu():
    print(zarr.config.get('codecs.zstd'))
```

## Default Configuration

This is the current default configuration:

```python exec="true" session="config" source="above" result="ansi"
from pprint import pprint
import io
output = io.StringIO()
zarr.config.pprint(stream=output, width=60)
print(output.getvalue())
```
