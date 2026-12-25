# Working with arrays

## Creating an array

Zarr has several functions for creating arrays. For example:

```python exec="true" session="arrays"
import numpy as np
```

```python exec="true" session="arrays" source="above" result="ansi"
import zarr
z = zarr.create_array(store="memory://arrays-demo", shape=(10000, 10000), chunks=(1000, 1000), dtype='int32')
print(z)
```

The code above creates a 2-dimensional array of 32-bit integers with 10000 rows
and 10000 columns, divided into chunks where each chunk has 1000 rows and 1000
columns (and so there will be 100 chunks in total). The data is written to an
in-memory store: when `fsspec` is installed, a `memory://` URL resolves to a
[`zarr.storage.FsspecStore`][] backed by fsspec's in-memory filesystem; otherwise a
[`zarr.storage.ManagedMemoryStore`][] is used. See the [Storage guide](storage.md)
for more details on stores, and
[Persistent arrays](#persistent-arrays) for details on storing arrays in other stores.
See [Data types](data_types.md) for an in-depth look at the data types supported
by Zarr, and [Chunk size and shape](performance.md#chunk-size-and-shape) in the
performance guide for guidance on choosing chunk shapes.

See the [`zarr.create_array`][] API documentation for more detailed information about
creating arrays.

## Reading and writing data

Zarr arrays support a similar interface to [NumPy](https://numpy.org/doc/stable/)
arrays for reading and writing data. For example, the entire array can be filled
with a scalar value:

```python exec="true" session="arrays" source="above"
z[:] = 42
```

Regions of the array can also be written to, e.g.:

```python exec="true" session="arrays" source="above"
import numpy as np

z[0, :] = np.arange(10000)
z[:, 0] = np.arange(10000)
```

The contents of the array can be retrieved by slicing, which will load the
requested region into memory as a NumPy array, e.g.:

```python exec="true" session="arrays" source="above" result="ansi"
print(z[0, 0])
```

```python exec="true" session="arrays" source="above" result="ansi"
print(z[-1, -1])
```

```python exec="true" session="arrays" source="above" result="ansi"
print(z[0, :])
```

```python exec="true" session="arrays" source="above" result="ansi"
print(z[:, 0])
```

```python exec="true" session="arrays" source="above" result="ansi"
print(z[:])
```

More information about NumPy-style indexing can be found in the
[NumPy documentation](https://numpy.org/doc/stable/user/basics.indexing.html).

## Persistent arrays

In the examples above, compressed data for each chunk of the array was stored in
main memory. Zarr arrays can also be stored on a file system, enabling
persistence of data between sessions. To do this, we can change the store
argument to point to a filesystem path:

```python exec="true" session="arrays" source="above"
z1 = zarr.create_array(store='data/example-1.zarr', shape=(10000, 10000), chunks=(1000, 1000), dtype='int32', overwrite=True)
```

The array above will store its configuration metadata and all compressed chunk
data in a directory called `'data/example-1.zarr'` relative to the current working
directory. The [`zarr.create_array`][] function provides a convenient way
to create a new persistent array or continue working with an existing
array. Note, there is no need to close an array: data are automatically
flushed to disk, and files are automatically closed whenever an array is modified.

Persistent arrays support the same interface for reading and writing data,
e.g.:

```python exec="true" session="arrays" source="above"
z1[:] = 42
z1[0, :] = np.arange(10000)
z1[:, 0] = np.arange(10000)
```

Check that the data have been written and can be read again:

```python exec="true" session="arrays" source="above" result="ansi"
z2 = zarr.open_array('data/example-1.zarr', mode='r')
print(np.all(z1[:] == z2[:]))
```

If you are just looking for a fast and convenient way to save NumPy arrays to
disk then load back into memory later, the functions
[`zarr.save`][], [`zarr.save_array`][] and [`zarr.load`][] may be
useful. `zarr.save` refuses to replace an array that already exists at the
path; `zarr.save_array` accepts `mode="w"` to do so. E.g.:

```python exec="true" session="arrays" source="above" result="ansi"
a = np.arange(10)
zarr.save_array('data/example-2.zarr', a, mode="w")
print(zarr.load('data/example-2.zarr'))
```

Please note that there are a number of other options for persistent array
storage, see the [Storage Guide](storage.md) for more details.

## Resizing and appending

A Zarr array can be resized, which means that any of its dimensions can be
increased or decreased in length. For example:

```python exec="true" session="arrays" source="above" result="ansi"
z = zarr.create_array(store='data/example-3.zarr', shape=(10000, 10000), dtype='int32', chunks=(1000, 1000), overwrite=True)
z[:] = 42
print(f"Original shape: {z.shape}")
z.resize((20000, 10000))
print(f"New shape: {z.shape}")
```

Note that when an array is resized, the underlying data are not rearranged in
any way. If one or more dimensions are shrunk, any chunks falling outside the
new array shape will be deleted from the underlying store.

[`zarr.Array.append`][] is provided as a convenience function, which can be
used to append data to any axis. E.g.:

```python exec="true" session="arrays" source="above" result="ansi"
a = np.arange(10000000, dtype='int32').reshape(10000, 1000)
z = zarr.create_array(store='data/example-4.zarr', shape=a.shape, dtype=a.dtype, chunks=(1000, 100), overwrite=True)
z[:] = a
print(f"Original shape: {z.shape}")
z.append(a)
print(f"Shape after first append: {z.shape}")
z.append(np.vstack([a, a]), axis=1)
print(f"Shape after second append: {z.shape}")
```

## Runtime configuration

Zarr arrays are parametrized with a configuration that determines certain aspects of array behavior.

We currently support five configuration options for arrays: `order`, `write_empty_chunks`, `read_missing_chunks`, `sharding_coalesce_max_gap_bytes`, and `sharding_coalesce_max_bytes`.

| field | type | default | description |
| - |     - | - | - |
| `order` | `Literal["C", "F"]` | `"C"` | The memory layout of arrays returned when reading data from the store.
| `write_empty_chunks` | `bool` | `False` | Controls whether empty chunks are written to storage. See [Empty chunks](performance.md#empty-chunks).
| `read_missing_chunks` | `bool` | `True` | Controls whether missing chunks are filled with the array's fill value on read. If `False`, reading missing chunks raises a [`ChunkNotFoundError`][zarr.errors.ChunkNotFoundError].
| `sharding_coalesce_max_gap_bytes` | `int` | `1048576` (1 MiB) | When reading multiple chunks from the same shard, nearby byte ranges separated by no more than this many bytes are coalesced into a single request to the store.
| `sharding_coalesce_max_bytes` | `int` | `16777216` (16 MiB) | Requests will not be coalesced if doing so would exceed this byte size.

!!! info
    The Zarr V3 spec states that readers should interpret an uninitialized chunk as containing the
    array's `fill_value`. By default, Zarr-Python follows this behavior: a missing chunk is treated
    as uninitialized and filled with the array's `fill_value`. However, if you know that all chunks
    have been written (i.e., are initialized), you may want to treat a missing chunk as an error. Set
    `read_missing_chunks=False` to raise a [`ChunkNotFoundError`][zarr.errors.ChunkNotFoundError] instead.

!!! note
    `write_empty_chunks=False` skips writing chunks that are entirely the array's fill value.
    If `read_missing_chunks=False`, attempting to read these missing chunks will raise a [`ChunkNotFoundError`][zarr.errors.ChunkNotFoundError].

You can specify the configuration when you create an array with the `config` keyword argument.
`config` can be passed as either a `dict` or an `ArrayConfig` object.

```python exec="true" session="arrays" source="above" result="ansi"
arr = zarr.create_array({}, shape=(10,), dtype='int8', config={"write_empty_chunks": True})
print(arr.config)
```

To get an array view with a different config, use the `with_config` method.

```python exec="true" session="arrays" source="above" result="ansi"
arr_f = arr.with_config({"order": "F"})
print(arr_f.config)
```

## Zarr format 3 codec pipeline

Zarr format 3 stores a single ordered list of codecs in the
[`codecs`](https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html#array-metadata-codecs)
field of array metadata. The
[Zarr format 3 specification](https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html#chunk-encoding)
classifies each codec by the input and output of its encode transform, as
"array -> array", "array -> bytes", or "bytes -> bytes", and requires the list to
contain zero or more array -> array codecs, followed by exactly one
array -> bytes codec, followed by zero or more bytes -> bytes codecs.

Zarr-Python's array creation functions expose that list through three
parameters: `filters`, `serializer`, and `compressors`. These names are not
defined in the Zarr format 3 specification. They are Zarr-Python aliases for
the specification's codec kinds:

- `filters`: the array -> array codecs, given as
  [`zarr.abc.codec.ArrayArrayCodec`][] instances. These transform chunk arrays
  into chunk arrays before serialization.
- `serializer`: the array -> bytes codec, given as one
  [`zarr.abc.codec.ArrayBytesCodec`][] instance. This transforms a chunk array
  into bytes. Every Zarr format 3 array needs exactly one array -> bytes codec,
  either supplied explicitly or chosen by default.
- `compressors`: the bytes -> bytes codecs, given as
  [`zarr.abc.codec.BytesBytesCodec`][] instances. These transform bytes into
  bytes after serialization.

The `compressors` parameter is only for bytes-to-bytes codecs. If a codec is an
`ArrayBytesCodec`, pass it with `serializer`, not `compressors`. For example, the
built-in [`zarr.codecs.BytesCodec`][] can be supplied explicitly as the serializer:

```python exec="true" session="arrays" source="above" result="ansi"
serializer = zarr.codecs.BytesCodec(endian="little")
z_explicit_serializer = zarr.create_array(
    store="data/example-explicit-serializer.zarr",
    shape=(100,),
    chunks=(10,),
    dtype="int32",
    serializer=serializer,
    compressors=None,
    overwrite=True,
)
print(z_explicit_serializer.serializer)
print(f"Compressors: {z_explicit_serializer.compressors}")
```

The same rule applies to third-party Zarr format 3 codecs: if the codec is
documented as an `ArrayBytesCodec`, provide an instance as `serializer=...`.

## Compressors

A number of different compressors can be used with Zarr. Zarr includes Blosc,
Zstandard and Gzip compressors. Additional compressors are available through
a separate package called [NumCodecs](https://numcodecs.readthedocs.io/en/stable/) which provides various
compressor libraries including LZ4, Zlib, BZ2 and LZMA.
Different bytes-to-bytes compressors can be provided via the `compressors` keyword
argument accepted by all array creation functions. For example:

```python exec="true" session="arrays" source="above" result="ansi"
compressors = zarr.codecs.BloscCodec(cname='zstd', clevel=3, shuffle='bitshuffle')
data = np.arange(100000000, dtype='int32').reshape(10000, 10000)
z = zarr.create_array(store='data/example-5.zarr', shape=data.shape, dtype=data.dtype, chunks=(1000, 1000), compressors=compressors, overwrite=True)
z[:] = data
print(z.compressors)
```

This array above will use Blosc as the primary compressor, using the Zstandard
algorithm (compression level 3) internally within Blosc, and with the
bit-shuffle filter applied.

When using a compressor, it can be useful to get some diagnostics on the
compression ratio. Zarr arrays provide the [`zarr.Array.info`][] property
which can be used to print useful diagnostics, e.g.:

```python exec="true" session="arrays" source="above" result="ansi"
print(z.info)
```

The [`zarr.Array.info_complete`][] method inspects the underlying store and
prints additional diagnostics, e.g.:

```python exec="true" session="arrays" source="above" result="ansi"
print(z.info_complete())
```

!!! note
    [`zarr.Array.info_complete`][] will inspect the underlying store and may
    be slow for large arrays. Use [`zarr.Array.info`][] if detailed storage
    statistics are not needed.

If you don't specify a compressor, by default Zarr uses the Zstandard
compressor.

To create an array without any compression, set `compressors=None`:

```python exec="true" session="arrays" source="above" result="ansi"
z_no_compress = zarr.create_array(store='data/example-uncompressed.zarr', shape=(10000, 10000), chunks=(1000, 1000), dtype='int32', compressors=None, overwrite=True)
print(f"Compressors: {z_no_compress.compressors}")
```

In addition to Blosc and Zstandard, other compression libraries can also be used. For example,
here is an array using Gzip compression, level 1:

```python exec="true" session="arrays" source="above" result="ansi"
data = np.arange(100000000, dtype='int32').reshape(10000, 10000)
z = zarr.create_array(store='data/example-6.zarr', shape=data.shape, dtype=data.dtype, chunks=(1000, 1000), compressors=zarr.codecs.GzipCodec(level=1), overwrite=True)
z[:] = data
print(f"Compressors: {z.compressors}")
```

Here is an example using LZMA from [NumCodecs](https://numcodecs.readthedocs.io/en/stable/) with a custom filter pipeline including LZMA's
built-in delta filter:

```python exec="true" session="arrays" source="above" result="ansi"
import lzma
from zarr.codecs.numcodecs import LZMA

lzma_filters = [dict(id=lzma.FILTER_DELTA, dist=4), dict(id=lzma.FILTER_LZMA2, preset=1)]
compressors = LZMA(filters=lzma_filters)
data = np.arange(100000000, dtype='int32').reshape(10000, 10000)
z = zarr.create_array(store='data/example-7.zarr', shape=data.shape, dtype=data.dtype, chunks=(1000, 1000), compressors=compressors, overwrite=True)
print(f"Compressors: {z.compressors}")
```

### Limit on the decompressed size

A few bytes of compressed data can decompress to gigabytes. To keep a damaged or crafted chunk from
exhausting memory, Zarr works out from the metadata of the array how large a chunk may be, and raises
an error instead of decompressing a chunk to more than that.

!!! warning
    This is a mitigation, and does not make it safe to read data that you don't trust. It does not
    cover all arrays, and the metadata that the limit is based on comes from the same store as the
    chunks: whoever can write the metadata can also declare very large chunks, or a filter that
    converts to a very large data type.

The limit applies to the Blosc, gzip, LZ4, Zstandard, zlib, bz2 and LZMA codecs that come with Zarr
and NumCodecs, in both Zarr formats. This includes the chunks inside a shard, and several compressors
one after the other.

By default there is no limit for:

- data types with a variable length, such as variable-length strings,
- Zarr format 2 arrays with a filter whose encoded size is not known. It is known for the numeric
  filters of NumCodecs (`AsType`, `BitRound`, `Categorize`, `Delta`, `FixedScaleOffset`, `PackBits`,
  `Quantize` and `Shuffle`), its checksums and `Base64`, unless they convert to or from a data type
  with a variable length. The compressors above may also be used as filters. It is not known for
  `JSON`, `MsgPack`, `Pickle`, the `VLen` filters, `PCodec`, `ZFPY` and filters from third-party
  packages,
- a compressor that is applied to a whole shard, rather than to the chunks inside it,
- any other codec, including the other codecs of NumCodecs and codecs from third-party packages.

To limit these too, except for other codecs, set `codec_pipeline.max_decompressed_nbytes` in the
[runtime configuration](config.md) to the largest number of bytes that a compressor may decompress a
chunk to:

```python exec="true" session="arrays" source="above"
with zarr.config.set({'codec_pipeline.max_decompressed_nbytes': 64 * 2**20}):
    z[:1000, :1000]
```

This is a limit on the result of each compressor, and not on the memory of the process: Zarr may
decompress several chunks at the same time, and also needs memory for the filters, for variable-length
data and for the array that it returns, none of which this limits. It also applies where the limit from the metadata is larger, so it has to be at least as large
as the largest chunk that you want to read, or the largest shard if there is a compressor around whole
shards. It has no effect on codecs other than the ones listed above, nor on subclasses of the gzip,
Zstandard, zlib, bz2 and LZMA codecs of NumCodecs that an application registers.

If you have to read untrusted data, also check the shape, chunk shape, data type and codecs of an array
before you read from it, and limit the memory of the process that reads it.

## Filters

In some cases, compression can be improved by transforming the data in some
way. For example, if nearby values tend to be correlated, then shuffling the
bytes within each numerical value or storing the difference between adjacent
values may increase compression ratio. Some compressors provide built-in filters
that apply transformations to the data prior to compression. For example, the
Blosc compressor has built-in implementations of byte- and bit-shuffle filters,
and the LZMA compressor has a built-in implementation of a delta
filter. However, to provide additional flexibility for implementing and using
filters in combination with different compressors, Zarr also provides a
mechanism for configuring filters outside of the primary compressor.

Here is an example using a delta filter with the Blosc compressor:

```python exec="true" session="arrays" source="above" result="ansi"
from zarr.codecs.numcodecs import Delta

filters = [Delta(dtype='int32')]
compressors = zarr.codecs.BloscCodec(cname='zstd', clevel=1, shuffle='shuffle')
data = np.arange(100000000, dtype='int32').reshape(10000, 10000)
z = zarr.create_array(store='data/example-9.zarr', shape=data.shape, dtype=data.dtype, chunks=(1000, 1000), filters=filters, compressors=compressors, overwrite=True)
print(z.info_complete())
```

For more information about available filter codecs, see the [Numcodecs](https://numcodecs.readthedocs.io/en/stable/) documentation.

## Advanced indexing

Zarr arrays support several methods for advanced or "fancy"
indexing, which enable a subset of data items to be extracted or updated in an
array without loading the entire array into memory.

Note that although this functionality is similar to some of the advanced
indexing capabilities available on NumPy arrays and on h5py datasets, **the Zarr
API for advanced indexing is different from both NumPy and h5py**, so please
read this section carefully. For a complete description of the indexing API,
see the documentation for the [`zarr.Array`][] class.

### Indexing with coordinate arrays

Items from a Zarr array can be extracted by providing an integer array of
coordinates. E.g.:

```python exec="true" session="arrays" source="above" result="ansi"
data = np.arange(10) ** 2
z = zarr.create_array(store='data/example-10.zarr', shape=data.shape, dtype=data.dtype, overwrite=True)
z[:] = data
print(z[:])
print(z.get_coordinate_selection([2, 5]))
```

Coordinate arrays can also be used to update data, e.g.:

```python exec="true" session="arrays" source="above" result="ansi"
z.set_coordinate_selection([2, 5], [-1, -2])
print(z[:])
```

For multidimensional arrays, coordinates must be provided for each dimension,
e.g.:

```python exec="true" session="arrays" source="above" result="ansi"
data = np.arange(15).reshape(3, 5)
z = zarr.create_array(store='data/example-11.zarr', shape=data.shape, dtype=data.dtype, overwrite=True)
z[:] = data
print(z[:])
```

```python exec="true" session="arrays" source="above" result="ansi"
print(z.get_coordinate_selection(([0, 2], [1, 3])))
```

```python exec="true" session="arrays" source="above" result="ansi"
z.set_coordinate_selection(([0, 2], [1, 3]), [-1, -2])
print(z[:])
```

For convenience, coordinate indexing is also available via the `vindex`
property, as well as the square bracket operator, e.g.:

```python exec="true" session="arrays" source="above" result="ansi"
print(z.vindex[[0, 2], [1, 3]])
z.vindex[[0, 2], [1, 3]] = [-3, -4]
```

```python exec="true" session="arrays" source="above" result="ansi"
print(z[:])
```

```python exec="true" session="arrays" source="above" result="ansi"
print(z[[0, 2], [1, 3]])
```

When the indexing arrays have different shapes, they are broadcast together.
That is, the following two calls are equivalent:

```python exec="true" session="arrays" source="above" result="ansi"
print(z[1, [1, 3]])
print(z[[1, 1], [1, 3]])
```

### Indexing with a mask array

Items can also be extracted by providing a Boolean mask. E.g.:

```python exec="true" session="arrays" source="above" result="ansi"
data = np.arange(10) ** 2
z = zarr.create_array(store='data/example-12.zarr', shape=data.shape, dtype=data.dtype, overwrite=True)
z[:] = data
print(z[:])
```

```python exec="true" session="arrays" source="above" result="ansi"
sel = np.zeros_like(z, dtype=bool)
sel[2] = True
sel[5] = True
print(z.get_mask_selection(sel))
```

```python exec="true" session="arrays" source="above" result="ansi"
z.set_mask_selection(sel, [-1, -2])
print(z[:])
```

Here's a multidimensional example:

```python exec="true" session="arrays" source="above" result="ansi"
data = np.arange(15).reshape(3, 5)
z = zarr.create_array(store='data/example-13.zarr', shape=data.shape, dtype=data.dtype, overwrite=True)
z[:] = data
print(z[:])
```

```python exec="true" session="arrays" source="above" result="ansi"
sel = np.zeros_like(z, dtype=bool)
sel[0, 1] = True
sel[2, 3] = True
print(z.get_mask_selection(sel))
```

```python exec="true" session="arrays" source="above" result="ansi"
z.set_mask_selection(sel, [-1, -2])
print(z[:])
```

For convenience, mask indexing is also available via the `vindex` property,
e.g.:

```python exec="true" session="arrays" source="above" result="ansi"
print(z.vindex[sel])
```

```python exec="true" session="arrays" source="above" result="ansi"

z.vindex[sel] = [-3, -4]
print(z[:])
```

Mask indexing is conceptually the same as coordinate indexing, and is
implemented internally via the same machinery. Both styles of indexing allow
selecting arbitrary items from an array, also known as point selection.

### Orthogonal indexing

Zarr arrays also support methods for orthogonal indexing, which allows
selections to be made along each dimension of an array independently. For
example, this allows selecting a subset of rows and/or columns from a
2-dimensional array. E.g.:

```python exec="true" session="arrays" source="above" result="ansi"
data = np.arange(15).reshape(3, 5)
z = zarr.create_array(store='data/example-14.zarr', shape=data.shape, dtype=data.dtype, overwrite=True)
z[:] = data
print(z[:])
```

```python exec="true" session="arrays" source="above" result="ansi"
print(z.get_orthogonal_selection(([0, 2], slice(None))))  # select first and third rows
```

```python exec="true" session="arrays" source="above" result="ansi"
print(z.get_orthogonal_selection((slice(None), [1, 3])))  # select second and fourth columns
```

```python exec="true" session="arrays" source="above" result="ansi"
print(z.get_orthogonal_selection(([0, 2], [1, 3])))  # select rows [0, 2] and columns [1, 3]
```

Data can also be modified, e.g.:

```python exec="true" session="arrays" source="above"
z.set_orthogonal_selection(([0, 2], [1, 3]), [[-1, -2], [-3, -4]])
```

For convenience, the orthogonal indexing functionality is also available via the
`oindex` property, e.g.:

```python exec="true" session="arrays" source="above" result="ansi"
data = np.arange(15).reshape(3, 5)
z = zarr.create_array(store='data/example-15.zarr', shape=data.shape, dtype=data.dtype, overwrite=True)
z[:] = data
print(z.oindex[[0, 2], :])  # select first and third rows
```

```python exec="true" session="arrays" source="above" result="ansi"
print(z.oindex[:, [1, 3]])  # select second and fourth columns
```

```python exec="true" session="arrays" source="above" result="ansi"
print(z.oindex[[0, 2], [1, 3]])  # select rows [0, 2] and columns [1, 3]
```

```python exec="true" session="arrays" source="above" result="ansi"
z.oindex[[0, 2], [1, 3]] = [[-1, -2], [-3, -4]]
print(z[:])
```

Any combination of integer, slice, 1D integer array and/or 1D Boolean array can
be used for orthogonal indexing.

If the index contains at most one iterable, and otherwise contains only slices and integers,
orthogonal indexing is also available directly on the array:

```python exec="true" session="arrays" source="above" result="ansi"
data = np.arange(15).reshape(3, 5)
z = zarr.create_array(store='data/example-16.zarr', shape=data.shape, dtype=data.dtype, overwrite=True)
z[:] = data
print(np.all(z.oindex[[0, 2], :] == z[[0, 2], :]))
```

### Repeated indices

If an index array used for writing names an element more than once, the element is
set to one of the values given for it, and which one is unspecified, as in NumPy.
This applies to coordinate and orthogonal writes, through `vindex`, `oindex`
or the square bracket operator. Remove repeated indices if the result matters.

### Block indexing

Zarr also supports block indexing, which allows selections of whole chunks based on their
logical indices along each dimension of an array. For example, this allows selecting
a subset of chunk aligned rows and/or columns from a 2-dimensional array. E.g.:

```python exec="true" session="arrays" source="above"
data = np.arange(100).reshape(10, 10)
z = zarr.create_array(store='data/example-17.zarr', shape=data.shape, dtype=data.dtype, chunks=(3, 3), overwrite=True)
z[:] = data
```

Retrieve items by specifying their block coordinates:

```python exec="true" session="arrays" source="above" result="ansi"
print(z.get_block_selection(1))
```

Equivalent slicing:

```python exec="true" session="arrays" source="above" result="ansi"
print(z[3:6])
```

For convenience, the block selection functionality is also available via the
`blocks` property, e.g.:

```python exec="true" session="arrays" source="above" result="ansi"
print(z.blocks[1])
```

Block index arrays may be multidimensional to index multidimensional arrays.
For example:

```python exec="true" session="arrays" source="above" result="ansi"
print(z.blocks[0, 1:3])
```

Data can also be modified. Let's start by a simple 2D array:

```python exec="true" session="arrays" source="above"
z = zarr.create_array(store='data/example-18.zarr', shape=(6, 6), dtype=int, chunks=(2, 2), overwrite=True)
```

Set data for a selection of items:

```python exec="true" session="arrays" source="above" result="ansi"
z.set_block_selection((1, 0), 1)
print(z[...])
```

For convenience, this functionality is also available via the `blocks` property.
E.g.:

```python exec="true" session="arrays" source="above" result="ansi"
z.blocks[:, 2] = 7
print(z[...])
```

Any combination of integer and slice can be used for block indexing:

```python exec="true" session="arrays" source="above" result="ansi"
print(z.blocks[2, 1:3])
```

## Sharding

Using small chunk shapes in very large arrays can lead to a very large number of chunks.
This can become a performance issue for file systems and object storage.
With Zarr format 3, a new sharding feature has been added to address this issue.

With sharding, multiple chunks can be stored in a single storage object (e.g. a file).
Within a shard, chunks are compressed and serialized separately.
This allows individual chunks to be read independently.
However, when writing data, a full shard must be written in one go for optimal
performance and to avoid concurrency issues.
That means that shards are the units of writing and chunks are the units of reading.
Users need to configure the chunk and shard shapes accordingly. For guidance on
choosing chunk and shard shapes, see [Sharding](performance.md#sharding) in the
performance guide.

Sharded arrays can be created by providing the `shards` parameter to [`zarr.create_array`][].

```python exec="true" session="arrays" source="above" result="ansi"
a = zarr.create_array('data/example-20.zarr', shape=(10000, 10000), shards=(1000, 1000), chunks=(100, 100), dtype='uint8', overwrite=True)
a[:] = (np.arange(10000 * 10000) % 256).astype('uint8').reshape(10000, 10000)
print(a.info_complete())
```

In this example a shard shape of (1000, 1000) and a chunk shape of (100, 100) is used.
This means that `10*10` chunks are stored in each shard, and there are `10*10` shards in total.
Without the `shards` argument, there would be 10,000 chunks stored as individual files.

## Rectilinear (variable) chunk grids

!!! warning "Experimental"
    Rectilinear chunk grids are an experimental feature and may change in
    future releases. This feature is expected to stabilize in Zarr version 3.3.

    Because the feature is still stabilizing, it is disabled by default and
    must be explicitly enabled:

    ```python exec="true" session="arrays" source="above"
    import zarr
    zarr.config.set({"array.rectilinear_chunks": True})
    ```

    Or via the environment variable `ZARR_ARRAY__RECTILINEAR_CHUNKS=True`.

    The examples below assume this config has been set.

By default, Zarr arrays use a regular chunk grid where every chunk along a
given dimension has the same size (except possibly the final boundary chunk).
Rectilinear chunk grids allow each chunk along a dimension to have a different
size. This is useful when the natural partitioning of the data is not uniform —
for example, satellite swaths of varying width, time series with irregular
intervals, or spatial tiles of different extents.

### Creating arrays with rectilinear chunks

To create an array with rectilinear chunks, pass a nested list to the `chunks`
parameter where each inner list gives the chunk sizes along one dimension:

```python exec="true" session="arrays" source="above" result="ansi"
z = zarr.create_array(
    store=zarr.storage.MemoryStore(),
    shape=(60, 100),
    chunks=[[10, 20, 30], [50, 50]],
    dtype='int32',
)
print(z.info)
```

In this example the first dimension is split into three chunks of sizes 10, 20,
and 30, while the second dimension is split into two equal chunks of size 50.

### Reading and writing data

Rectilinear arrays support the same indexing interface as regular arrays.
Reads and writes that cross chunk boundaries of different sizes are handled
automatically:

```python exec="true" session="arrays" source="above" result="ansi"
import numpy as np
data = np.arange(60 * 100, dtype='int32').reshape(60, 100)
z[:] = data
# Read a slice that spans the first two chunks (sizes 10 and 20) along axis 0
print(z[5:25, 0:5])
```

### Inspecting chunk sizes

The `.write_chunk_sizes` property returns the actual data size of each storage
chunk along every dimension. It works for both regular and rectilinear arrays
and returns a tuple of tuples (matching the dask `Array.chunks` convention).
When sharding is used, `.read_chunk_sizes` returns the inner chunk sizes instead:

```python exec="true" session="arrays" source="above" result="ansi"
print(z.write_chunk_sizes)
```

For regular arrays, this includes the boundary chunk:

```python exec="true" session="arrays" source="above" result="ansi"
z_regular = zarr.create_array(
    store=zarr.storage.MemoryStore(),
    shape=(100, 80),
    chunks=(30, 40),
    dtype='int32',
)
print(z_regular.write_chunk_sizes)
```

A zero-length dimension has zero chunks, so its tuple is empty (`()`), as
`cdata_shape` reports. A regular grid has ceil(0 / chunk length) = 0 chunks
along such a dimension. For a rectilinear grid, the
[rectilinear chunk grid spec](https://github.com/zarr-developers/zarr-extensions/tree/main/chunk-grids/rectilinear)
says an integer chunk edge length on an axis of length 0 declares zero chunks,
and for listed edge lengths zarr-python counts only the chunks that overlap the
array extent. dask writes such a dimension as
`(0,)` and rejects `()`, so replace `()` with `(0,)` before passing these sizes
to dask:

```python exec="true" session="arrays" source="above" result="ansi"
z_empty = zarr.create_array(
    store=zarr.storage.MemoryStore(),
    shape=(0, 80),
    chunks=(30, 40),
    dtype='int32',
)
print(z_empty.write_chunk_sizes)
dask_chunks = tuple((0,) if sizes == () else sizes for sizes in z_empty.write_chunk_sizes)
print(dask_chunks)
```

Note that the `.chunks` property is not available for non-sharded rectilinear
arrays, since there is no single uniform chunk shape — use `.write_chunk_sizes`
(or `.read_chunk_sizes`) instead. Sharded arrays always have `.chunks`: it
returns the inner chunk shape, which is always regular — the sharding codec
requires a single uniform inner chunk shape, so only the shard boundaries can
be rectilinear (see [Rectilinear shard boundaries](#rectilinear-shard-boundaries)).

### Resizing and appending

Rectilinear arrays can be resized. When growing past the current edge sum, a
new chunk is appended covering the additional extent. When shrinking, the chunk
edges are preserved and the extent is re-bound (chunks beyond the new extent
simply become inactive):

```python exec="true" session="arrays" source="above" result="ansi"
z = zarr.create_array(
    store=zarr.storage.MemoryStore(),
    shape=(30,),
    chunks=[[10, 20]],
    dtype='float64',
)
z[:] = np.arange(30, dtype='float64')
print(f"Before resize: chunk_sizes={z.write_chunk_sizes}")
z.resize((50,))
print(f"After resize:  chunk_sizes={z.write_chunk_sizes}")
```

The `append` method also works with rectilinear arrays:

```python exec="true" session="arrays" source="above" result="ansi"
z.append(np.arange(10, dtype='float64'))
print(f"After append:  shape={z.shape}, chunk_sizes={z.write_chunk_sizes}")
```

A rectilinear array can also be created with a zero-length dimension: because no
non-empty list of positive chunk sizes can sum to 0, the chunk sizes given for such a
dimension are stored as-is and describe the chunks the dimension will grow into
on `append` or `resize` — the same state as resizing an existing rectilinear
dimension down to 0.

### Compressors and filters

Rectilinear arrays work with all codecs — compressors, filters, and checksums.
Since each chunk may have a different size, the codec pipeline processes each
chunk independently:

```python exec="true" session="arrays" source="above" result="ansi"
z = zarr.create_array(
    store=zarr.storage.MemoryStore(),
    shape=(60, 100),
    chunks=[[10, 20, 30], [50, 50]],
    dtype='float64',
    filters=[zarr.codecs.TransposeCodec(order=(1, 0))],
    compressors=[zarr.codecs.BloscCodec(cname='zstd', clevel=3)],
)
z[:] = np.arange(60 * 100, dtype='float64').reshape(60, 100)
np.testing.assert_array_equal(z[:], np.arange(60 * 100, dtype='float64').reshape(60, 100))
print("Roundtrip OK")
```

### Rectilinear shard boundaries

Rectilinear chunk grids can also be used for shard boundaries when combined
with sharding. In this case, the outer grid (shards) is rectilinear while the
inner chunks remain regular. Each shard dimension must be divisible by the
corresponding inner chunk size:

```python exec="true" session="arrays" source="above" result="ansi"
z = zarr.create_array(
    store=zarr.storage.MemoryStore(),
    shape=(120, 100),
    chunks=(10, 10),
    shards=[[60, 40, 20], [50, 50]],
    dtype='int32',
)
z[:] = np.arange(120 * 100, dtype='int32').reshape(120, 100)
print(z[50:70, 40:60])
```

Note that rectilinear inner chunks with sharding are not supported — only the
shard boundaries can be rectilinear.

For such arrays, `.chunks` returns the (regular) inner chunk shape, while
`.shards` raises `NotImplementedError` since there is no single uniform shard
shape — use `.write_chunk_sizes` for the per-dimension shard sizes. `.info`
reports the shard shape as `<variable>`:

```python exec="true" session="arrays" source="above" result="ansi"
print(f"chunks={z.chunks}")
print(f"shard sizes={z.write_chunk_sizes}")
print(z.info)
```

### Metadata format

Rectilinear chunk grid metadata uses run-length encoding (RLE) for compact
serialization. When reading metadata, both bare integers and `[value, count]`
pairs are accepted:

- `[10, 20, 30]` — three chunks with explicit sizes
- `[[10, 3]]` — three chunks of size 10 (RLE shorthand)
- `[[10, 3], 5]` — three chunks of size 10, then one chunk of size 5

When writing, Zarr automatically compresses repeated values into RLE format.

## Locating encoded chunks

`Array.chunk_byte_range(coords)` returns the store-relative key, byte offset, and
encoded length of a logical chunk. Coordinates are chunk indexes, not element
indexes. An absent chunk returns `None`, including an absent inner chunk within
a shard that contains other chunks.

```python test="true"
import zarr

array = zarr.create_array(
    store=zarr.storage.MemoryStore(),
    shape=(8, 8), chunks=(2, 2), shards=(4, 4), dtype="int32",
)
array[:2, :2] = 7
key, offset, length = array.chunk_byte_range((0, 0))
assert key == "c/0/0"
assert offset >= 0 and length > 0
assert array.chunk_byte_range((0, 1)) is None
```

This supports regular unsharded arrays and one-level sharding with no outer
codecs. Nested sharding and rectilinear grids are not supported. For sharded
arrays the method reads and decodes the shard index, not the chunk payload.
For unsharded arrays it uses the store's size lookup, which may read the entire
object if the backend does not implement an efficient lookup.

Each call reads its own index. The returned location describes encoded bytes,
not uncompressed array bytes, and can become stale if the store changes. This
is not a snapshot API or a payload-integrity check.

The asynchronous equivalent is `await async_array.chunk_byte_range(coords)`.

## Features not yet ported to Zarr-Python 3

The following Zarr-Python 2 features are not yet available in Zarr-Python 3.

### Copying and migrating data

See the Zarr-Python 2 documentation on [Copying and migrating data](https://zarr.readthedocs.io/en/support-v2/tutorial.html#copying-migrating-data) for more details.
