# Release notes

<!-- markdownlint-disable MD012 -- towncrier intentionally emits a blank line between releases -->

<!-- towncrier release notes start -->

## 3.5.0 (2026-12-23)

### Features

- Added core support for URL pipelines (https://github.com/jbms/url-pipeline), `|`-chained
  URLs such as `s3://bucket/data.zip|zip:|zarr3:`. Parse one with
  `zarr.storage.URLPipeline.from_url` and pass it to any function that accepts a `StoreLike`;
  plain strings are never read as pipelines. A trailing `zarr:`, `zarr2:` or `zarr3:` segment
  gives the node path and selects (or detects) the format. Packages provide adapters for other
  schemes by subclassing `zarr.abc.url_pipeline.URLPipelineAdapter` and registering it under the
  `zarr.url_adapters` entry-point group or with `zarr.registry.register_url_adapter`. ([#4192](https://github.com/zarr-developers/zarr-python/pull/4192))
- Reading part of an uncompressed chunk now fetches only the bytes it needs. When `BytesCodec` is the only codec, a selection is read with a single byte range request covering the rows along the first axis that it touches, instead of the whole chunk. Chunks with a compressor or any other codec are read whole, as before. ([#4458](https://github.com/zarr-developers/zarr-python/pull/4458))
- Partial reads of uncompressed chunks now narrow past the first axis. When `BytesCodec` is the only codec and a selection takes a single index along the leading axes, the byte range request covers only the rows it touches along the next axis. For example, `arr[t, y0:y1, x0:x1]` fetches rows `y0` to `y1` of frame `t` instead of the whole frame, and a single element is fetched for a point. ([#4611](https://github.com/zarr-developers/zarr-python/pull/4611))
- Added the config key `codec_pipeline.max_decompressed_nbytes`, the most bytes that the Blosc, gzip, LZ4, Zstandard, zlib, bz2 and LZMA codecs may decompress a chunk to. It is `None` by default, which limits the decompressed size only where it is known from the metadata of the array. If it is set, there is also a limit for variable-length data types, compressors around a whole shard and Zarr format 2 arrays with a filter whose encoded size is not known. See the "Limit on the decompressed size" section of the arrays user guide.

### Bugfixes

- Fix `Array.blocks` and `get_block_selection` / `set_block_selection` reading or writing the wrong region when a block index is a small NumPy integer such as `np.uint8(3)`. A block slice that starts or stops before the first block, such as `blocks[-10:]` on an array of 3 blocks, now selects the blocks that exist, as NumPy slicing does. ([#4479](https://github.com/zarr-developers/zarr-python/pull/4479))
- Accept a list of byte values as the `fill_value` of a Zarr format 3 array with the `bytes` or `raw_bytes` data type. The `bytes` specification allows that form as well as a base64 string, and reading it raised `TypeError`. The list is read under `variable_length_bytes` too, the name Zarr-Python writes for `bytes`. For `raw_bytes` the list must hold one value for each byte of the data type; the raw data types of the Zarr V3 specification, `r*`, write their fill value as such a list. ([#4493](https://github.com/zarr-developers/zarr-python/pull/4493))
- Writing one field of a structured array, with `fields=` or a field name in the selection such as `z["a"] = 7`, no longer overwrites the other fields of each selected record. Naming several fields in a write raises `IndexError` whether they come as a list or a tuple, and an empty field name raises `IndexError` for reads and writes. Coordinate writes (`set_coordinate_selection`, `vindex`) now convert Python values to the dtype being written, as other writes already do: a tuple written to a nested structured field is read as a record, and an out-of-range Python number raises instead of wrapping. ([#4503](https://github.com/zarr-developers/zarr-python/pull/4503))
- Array metadata that uses Zarr V3.1 short-hand extension names, such as
  `"codecs": ["bytes", "crc32c"]` or `"chunk_key_encoding": "default"`, can now be
  read. A bare name is read as an object with only a `name` key. Previously, a
  short-hand codec or chunk key encoding raised
  `TypeError: Expected dict, got <class 'str'>`, and a short-hand storage
  transformer was kept as a bare string. Metadata is still written in the object
  form, which Zarr V3.0 readers require. The `chunk_key_encoding` parameter of
  `create_array` and the other array creation functions also accepts a bare name,
  such as `chunk_key_encoding="v2"`. ([#4506](https://github.com/zarr-developers/zarr-python/pull/4506))
- Arrays that apply a Numcodecs `Delta` or `FixedScaleOffset` filter followed by a
  `TransposeCodec` now read back the values that were written. The filter now
  decodes the transposed chunk in logical (C) order rather than memory order. ([#4558](https://github.com/zarr-developers/zarr-python/pull/4558))
- Numcodecs filters such as `Delta` and `FixedScaleOffset` now pass chunks of
  their declared shape to the next codec when writing. Before, the next codec
  received a flattened 1-D chunk, so chaining a filter with `TransposeCodec` or
  a 2-D image codec failed or lost data. ([#4560](https://github.com/zarr-developers/zarr-python/pull/4560))
- The generic time unit of a datetime64 or timedelta64 data type is now written in brackets in Zarr format 2 metadata — `<M8[generic]`, or `<M8[2generic]` with a scale — as the v2 spec requires, instead of NumPy's unitless typestr `<M8`. The unitless spellings stay readable as the generic unit. ([#4581](https://github.com/zarr-developers/zarr-python/pull/4581))
- Fix an issue that prevents the correct parsing of NumPy `longlong` and `ulonglong` dtypes on Linux and macOS. ([#4589](https://github.com/zarr-developers/zarr-python/pull/4589))
- Fix orthogonal selection (`Array.oindex`, `get_orthogonal_selection` and `set_orthogonal_selection`) raising `ValueError` when an integer or boolean array is followed by an `Ellipsis`, e.g. `z.oindex[[1, 2], ...]`. ([#4595](https://github.com/zarr-developers/zarr-python/pull/4595))
- The `ArrayV2Metadata.chunk_grid` and `zarr.storage.default_compressor` deprecation warnings now point at the calling code instead of zarr internals, so Python no longer hides them by default. ([#4612](https://github.com/zarr-developers/zarr-python/pull/4612))
- `zarr migrate v3` now migrates Zarr format 2 arrays whose `fill_value` is
  `null`, such as the integer variables and coordinates xarray writes. The v3
  metadata uses the data type's default fill value, which is what reading an
  unwritten chunk of the v2 array already returned. Before, the migration failed
  with `TypeError: Cannot convert object None ... to a scalar`. ([#4616](https://github.com/zarr-developers/zarr-python/pull/4616))
- `zarr migrate v3` now migrates Zarr format 2 arrays compressed with
  `Blosc(shuffle=Blosc.AUTOSHUFFLE)`. The v3 Blosc codec gets the shuffle that
  numcodecs used for the array's item size: `bitshuffle` for 1-byte items and
  `shuffle` otherwise. Before, the migration failed with
  `ValueError: Value must be between 0 and 2. Got -1.` ([#4630](https://github.com/zarr-developers/zarr-python/pull/4630))
- Fixed `Group` item access with a non-string key (e.g. `group[0]`) failing with a cryptic string-join `TypeError` from the storage layer. `StorePath.__truediv__` now validates the appended path with `normalize_path`, so an invalid key raises a clear `TypeError` naming the offending type. ([#4658](https://github.com/zarr-developers/zarr-python/pull/4658))
- Reading an uncompressed sharded array into GPU memory with `FusedCodecPipeline`
  no longer raises `ValueError: non-scalar numpy.ndarray cannot be used for fill`.
  Under `FusedCodecPipeline`, whole uncompressed shards with structured data types
  now also take the fast path. ([#4669](https://github.com/zarr-developers/zarr-python/pull/4669))
- Invalidate full-key and byte-range caches when clearing a `CacheStore` or deleting a directory, so subsequent reads do not return deleted data. ([#4696](https://github.com/zarr-developers/zarr-python/pull/4696))
- Fixed `FsspecStore.from_url` passing `asynchronous=True` to synchronous fsspec filesystems such as `ssh://` and `sftp://`, which rejected it. With fsspec 2024.12.0 or later, these filesystems are now wrapped for async use instead. ([#4705](https://github.com/zarr-developers/zarr-python/pull/4705))
- `Array.nchunks_initialized` and `Array.info_complete()` now take time and memory proportional to the number of stored chunks instead of the number of chunks in the chunk grid, so they no longer hang or run out of memory on arrays with a very large number of mostly empty chunks. ([#4745](https://github.com/zarr-developers/zarr-python/pull/4745))
- Check the data type of the chunks that a `numcodecs.*` filter or serializer decodes. A chunk that decodes to another data type than the array has was converted before, which with NumPy before 2.4.5 could write outside the array. The output of a filter is now read as the data type of the array if the items have the same size, so a filter that was configured with another data type returns the values that were written instead of converted ones; if the size differs, `ValueError` is raised. For the `numcodecs.pcodec` and `numcodecs.zfpy` serializers, any other data type than the one they use for the data type of the array raises `ValueError`. Filter configurations whose data type contradicts that of the array, such as `Delta(dtype="<i4")` before `PCodec` for a `uint32` array, now raise `ValueError` when a chunk is read, where they happened to round-trip before. For both Zarr formats, a numcodecs codec that is configured with both a datetime64 or timedelta64 and a string data type, such as `AsType(encode_dtype="<m8[s]", decode_dtype="S1")`, is now refused with `ValueError` when an array is created or opened, whichever version of NumPy is installed: numcodecs converts between the two itself, so NumPy before 2.4.5 could write outside the chunk. The `vlen-bytes` codec now converts decoded items only to a fixed-length bytes data type, and raises `ValueError` for an item that is longer than that data type allows or for an array of any other data type. See [GHSA-4mr2-qjmr-phgp](https://github.com/zarr-developers/zarr-python/security/advisories/GHSA-4mr2-qjmr-phgp).
- Reading a chunk that decompresses to more data than the metadata of the array allows now raises a `ValueError` before the memory is allocated. A small crafted chunk could exhaust the memory of the process before. The limit covers the Blosc, gzip, LZ4, Zstandard, zlib, bz2 and LZMA codecs, for data types with a fixed item size. This is a mitigation, and does not make it safe to read untrusted data: there is no limit for variable-length data types, Zarr format 2 arrays with a filter whose encoded size is not known (such as `VLenUTF8`, `JSON`, `MsgPack` or a third-party filter), compressors around a whole shard, or other codecs, including third-party ones. See the "Limit on the decompressed size" section of the arrays user guide, and [GHSA-879f-949f-g974](https://github.com/zarr-developers/zarr-python/security/advisories/GHSA-879f-949f-g974).
- Refuse a structured data type whose fields take more than 2147483647 bytes in total. NumPy before 2.6 lets the item size and the field offsets of such a data type wrap around, so opening or reading an array with crafted metadata could crash the process or read memory outside the array. Refuse a numcodecs codec whose configuration names such a data type, for example the `decode_dtype` of `astype`. The codec passes the data type to NumPy directly, so it could cause the same crash. Zarr raises a `ValueError` when it creates the codec: on opening an array for Zarr format 2, and at the latest on reading or writing a chunk for Zarr format 3. Refuse a chunk that names such a data type. The numcodecs codecs `json2` and `msgpack2` store a data type in each chunk and pass it to NumPy directly, so a crafted chunk could cause the same crash. Zarr raises a `ValueError` when it reads the chunk. The check parses each chunk of these two codecs a second time, which makes decoding slower. See [GHSA-8fw9-fwqh-wx3g](https://github.com/zarr-developers/zarr-python/security/advisories/GHSA-8fw9-fwqh-wx3g).
- The minimum supported numcodecs version is now 0.18.0. That release fixes several memory-safety bugs in decoding chunks, which Zarr cannot prevent from outside the codecs, so earlier versions are no longer accepted.
- `zarr.storage.ObjectStore` now pickles its obstore instance directly, not as nested pickle bytes. An `ObjectStore` pickled by an earlier version of Zarr-Python can't be unpickled by this version, and an `ObjectStore` pickled by this version can't be unpickled by an earlier version. Use the same version wherever a store is sent between processes, e.g. on the client and all workers of a Dask cluster. This change closes a way to bypass unpicklers that restrict what may be loaded. Applications that use such an unpickler must now also allow the obstore store class. Pickling an `ObjectStore` now requires pickle protocol 2 or later, because obstore instances can't be pickled with protocols 0 and 1. See [GHSA-2q52-vcx8-m9c8](https://github.com/zarr-developers/zarr-python/security/advisories/GHSA-2q52-vcx8-m9c8).

### Improved Documentation

- Document how to pass credentials to private S3 buckets and S3-compatible services such as MinIO through `storage_options`, and how to avoid the `ClientSession._request()` error that an `http://` store URL causes. ([#4108](https://github.com/zarr-developers/zarr-python/pull/4108))
- The `custom_dtype` example is a plain script that calls its functions from `main()`, so running it no longer needs pytest. It ran them through `pytest.main` with a `-c` argument that pytest 9.2 rejects. ([#4625](https://github.com/zarr-developers/zarr-python/pull/4625))
- The 3.0 migration guide now records that indexing a single element of an array returns a 0-dimensional `numpy.ndarray`, where Zarr-Python 2 returned a NumPy scalar, and that arrays whose shape is `()` changed in the other direction. `Array.__getitem__` follows the Python array API standard, so the guide shows `item()` and `[()]` as the ways to get a scalar back. ([#4694](https://github.com/zarr-developers/zarr-python/pull/4694))

### Deprecations and Removals

- For arrays with a rectilinear chunk grid (an experimental feature), `Array.metadata.chunk_grid.chunk_shapes` no longer contains one integer per chunk. Use `Array.write_chunk_sizes` to get the size of every stored chunk as a tuple of integers. Its sizes are cut off at the end of the array, where `chunk_shapes` gives the full size of the last chunk. ([#4479](https://github.com/zarr-developers/zarr-python/pull/4479))
- `zarr.tree`, `zarr.api.synchronous.tree` and `zarr.api.asynchronous.tree` have been removed. Use `Group.tree` / `AsyncGroup.tree` instead. The `Array.compressor` and `AsyncArray.compressor` properties have been removed. Use the `compressors` property instead (for Zarr format 2 arrays, `compressors[0]` is the old `compressor`, and an empty tuple means no compressor). All of these had been deprecated since Zarr-Python 3.0.0. ([#4521](https://github.com/zarr-developers/zarr-python/pull/4521))
- The Zarr-Python 2 keyword arguments `synchronizer`, `chunk_store`, `cache_metadata`, `cache_attrs`, `object_codec`, `read_only` and `meta_array` accepted by `zarr.create`, `zarr.empty`, `zarr.zeros`, `zarr.ones`, `zarr.full`, `zarr.empty_like`, `zarr.zeros_like`, `zarr.ones_like` and `zarr.full_like` have never had any effect in Zarr-Python 3. The same is true of `synchronizer`, `chunk_store`, `cache_attrs` and `meta_array`, the four of them that `zarr.group` and `zarr.open_group` accept. Passing a value other than `None` for one of them to these functions now emits a `ZarrDeprecationWarning` instead of a "not yet implemented" `ZarrRuntimeWarning`. They will be removed in a release after February 2027. Calls that do not pass these arguments are unaffected. ([#4522](https://github.com/zarr-developers/zarr-python/pull/4522))
- The minimum supported version of `cast-value-rs`, the optional dependency that the `cast_value` codec requires, is now 0.5.1. Earlier versions give wrong results for some casts at the limits of integer and float ranges. With an earlier version installed, creating or opening an array that uses the codec raises an `ImportError`. ([#4584](https://github.com/zarr-developers/zarr-python/pull/4584))
- The minimum supported packaging version is now 24.0. ([#4626](https://github.com/zarr-developers/zarr-python/pull/4626))

### Misc

- [#4479](https://github.com/zarr-developers/zarr-python/pull/4479), [#4554](https://github.com/zarr-developers/zarr-python/pull/4554), [#4643](https://github.com/zarr-developers/zarr-python/pull/4643), [#4749](https://github.com/zarr-developers/zarr-python/pull/4749), [#4750](https://github.com/zarr-developers/zarr-python/pull/4750)


## 3.4.2 (2026-10-27)

### Features

- Reading data encoded with the `pickle` codec now requires an explicit opt-in, because unpickling data from an untrusted store can execute arbitrary code ([GHSA-jqc8-qjfv-5m6r](https://github.com/zarr-developers/numcodecs/security/advisories/GHSA-jqc8-qjfv-5m6r)). Enable it with `zarr.config.set({"array.allow_unsafe_pickle_decode": True})` or the environment variable `ZARR_ARRAY__ALLOW_UNSAFE_PICKLE_DECODE=True`. Without the opt-in, reading such data raises `zarr.errors.PickleCodecDisabledError`. numcodecs has its own opt-in (`numcodecs.pickles.ALLOW_UNSAFE_PICKLE_DECODE`), which must also be enabled. Writing with the `pickle` codec is unchanged. ([#4465](https://github.com/zarr-developers/zarr-python/pull/4465))

### Bugfixes

- Resizing an array with `delete_outside_chunks=True` now generates only the out-of-bounds chunk coordinates and deletes them with a bounded pool of workers, instead of materializing the entire old and new grids and all deletion tasks. This bounds auxiliary memory during shrinking and mixed growing/shrinking resizes while preserving retained chunks. Growing, or shrinking within the last chunk of each axis, no longer schedules any deletion work. When a deletion fails, the remaining deletions are now canceled before the error is raised; previously they ran to completion. ([#4344](https://github.com/zarr-developers/zarr-python/pull/4344))
- `zarr.open_array` and `zarr.open` (sync and async) now apply the `config` argument when opening an existing array. Previously `config` was only used when a new array was created, so `zarr.open_array(store, config={"read_missing_chunks": False})` silently ran an existing array with the global defaults. `config` is now a named parameter of both functions and of `Array.open`/`AsyncArray.open`. `zarr.open` raises a `TypeError` naming the problem when `config` is given for a group. ([#4408](https://github.com/zarr-developers/zarr-python/pull/4408))
- Fixed several ways `ZipStore` could lose data or fail. A store created with `mode="w"` or `mode="x"` now keeps its entries when it is used again after `close()`, `move()`, or unpickling, instead of truncating the archive. Every method now opens the archive on first use, under a lock, so `get`, `get_partial_values`, `set_if_not_exists`, and `clear` no longer raise `AttributeError` on a store that was never opened, and threads sharing a store no longer open the archive twice. An unpickled store now opens its archive on first use rather than when it is unpickled, so writing a dask array to a `ZipStore` no longer produces an unreadable file. Where reopening an archive would silently drop its entries, the store now raises instead: `RuntimeError` after a failed `close()`, `zipfile.BadZipFile` if the file is not a complete zip archive, and `io.UnsupportedOperation` for a file object that is not readable and seekable. The type of the `mode` parameter now includes `"x"`. Builds on [#3593](https://github.com/zarr-developers/zarr-python/pull/3593) by [@oelhammouchi](https://github.com/oelhammouchi). ([#4450](https://github.com/zarr-developers/zarr-python/pull/4450))
- Reads through `FusedCodecPipeline` no longer hang in a process forked after an earlier read had started the codec thread pool. The pool is now reset in the child process after a fork. Previously the child inherited an executor whose threads did not exist, so small reads were queued on a pool nothing would run. ([#4483](https://github.com/zarr-developers/zarr-python/pull/4483))
- Structured data types now default string (`S`, `U`) and raw-bytes (`V`) fields to zero bytes. Before, an array with a raw-bytes field failed to create without an explicit fill value, and string fields defaulted to `"0"`. ([#4495](https://github.com/zarr-developers/zarr-python/pull/4495))
- The minimum supported numcodecs version is now 0.16.6, and 0.17.0 is excluded. Those versions leave `Pickle.decode` enabled by default, which allows arbitrary code execution when reading an untrusted Zarr v2 array ([GHSA-jqc8-qjfv-5m6r](https://github.com/zarr-developers/numcodecs/security/advisories/GHSA-jqc8-qjfv-5m6r)). ([#4465](https://github.com/zarr-developers/zarr-python/pull/4465))
- The `zarr.storage` module can now be serialized with `pickle` and `cloudpickle`. Previously, code that referenced the module (for example a Dask task that used `zarr.storage.ObjectStore`) failed with `TypeError: cannot pickle 'VerboseModule' object`. ([#4557](https://github.com/zarr-developers/zarr-python/pull/4557))

### Improved Documentation

- Document the removal of `LRUStoreCache` in the v3 migration guide, and point to the experimental `zarr.experimental.cache_store.CacheStore` as its replacement. ([#3850](https://github.com/zarr-developers/zarr-python/pull/3850))
- Added a deprecation policy to the contributing guide. It defines when a deprecation cycle is required for public API changes, a shared framework for deciding whether a removal is worthwhile, the mechanics a deprecation must follow (warning class, message contents, documentation, and changelog entry), and a minimum deprecation period of at least 6 months and at least one minor release before removal. ([#4051](https://github.com/zarr-developers/zarr-python/pull/4051))
- Clarify how Zarr format 3 codec pipeline roles map to `filters`, `serializer`, and `compressors` when creating arrays. ([#4166](https://github.com/zarr-developers/zarr-python/pull/4166))
- Correct the docstrings of `zarr.save`, `zarr.save_array` and `zarr.save_group` to say the functions write to any store. Previously the docstrings stated the functions wrote to only the local file system, which was inaccurate. ([#4520](https://github.com/zarr-developers/zarr-python/pull/4520))

### Misc

- [#4543](https://github.com/zarr-developers/zarr-python/pull/4543), [#4547](https://github.com/zarr-developers/zarr-python/pull/4547)


## 3.4.1 (2026-10-08)

### Bugfixes

- Chunk sizes must now be at least 1, while an array extent may still be 0. On a zero-length axis, `chunks=-1`, `chunks=False`, `chunks="auto"`, `shards=-1` and `shards=False` all give chunk size 1, and a shard spanning an axis is rounded up to a multiple of the inner chunk size, so `shards=-1` works when the axis length is not a multiple of it. A rectilinear chunk grid can be declared on a zero-length dimension; its chunk sizes are kept for later growth.

    `FixedDimension(size=0, ...)` raises `ValueError`. `ArrayV2Metadata(chunks=(0,))` is still accepted and written as given, and is read back the way a stored 0 is read (below). `create_hierarchy` now builds every node before it deletes or stores anything, so a node that cannot be built leaves the store untouched. Regular chunk grid metadata reads a `bool` chunk size as the integer it equals and rejects a string or mapping as a chunk shape. `RectilinearChunkGridMetadata` (experimental) does the same for `bool` edges and rejects NumPy integers and floats such as `4.0` with `TypeError`; it used to store them as given, which produced JSON floats the specification does not allow.

    Stored metadata with a regular chunk size of 0 or JSON `false` (Zarr format 2 `chunks`, Zarr format 3 `regular` `chunk_shape`) is now read as chunk size 1, or the inner chunk size for sharded arrays, which previously could not be opened. The result does not depend on how far the axis has grown since. zarr-python wrote such sizes for arrays created with a zero-length axis until 3.4, and from 2.18.7 to 3.2.1 for an explicit `chunks=(0,)` or `False` on any axis; those arrays hold no data. On a zero-length axis the array opens silently, and appending stores chunks of size 1. On a longer axis it opens with a `ZarrUserWarning` that says the array holds only its fill value, how to recreate it with the wanted chunk shape (`zarr.from_array(array.store, name=array.path, data=array, chunks=..., overwrite=True, write_data=False)` keeps the data type, fill value, attributes and codecs), and how to keep it by storing valid metadata instead (`array.update_attributes({})`, then `zarr.consolidate_metadata` if the metadata is consolidated). JSON `true`, which zarr-python 3.0 and 3.2 wrote for `chunks=True`, is read as 1 without a warning, in regular and rectilinear chunk grids and in the inner chunk shape of any sharding codec. Rectilinear edges stored as integral JSON floats (`[[4.0, 2]]`), as 3.2 wrote them, are read as integers without a warning. A float anywhere else is rejected.

    Writing data to an array whose stored chunk size is 0 or `false` first re-reads the stored metadata and stores its repair, unless another writer has stored valid metadata since, so that other readers find the chunks written; in a `ZipStore` this adds a second entry for the metadata document, as every metadata update does. If the stored metadata now lays out chunks differently, the write raises `ValueError` asking to reopen the array and stores nothing. `update_attributes` and `resize` store the repair as before. No other operation does: a group's consolidated metadata keeps the array's metadata as it was stored until the array itself writes the repair. ([#4334](https://github.com/zarr-developers/zarr-python/pull/4334))

- Nested structured data types now round-trip through Zarr format 2 metadata. Converting a NumPy dtype with field titles or subarray fields raises `ValueError` naming the unsupported field, instead of producing duplicate or raw-byte fields; this is a limitation of the current zarr-python dtype implementation, not of the format. Padded layouts are still converted to packed layouts, now with a `ZarrUserWarning` that field values are preserved but offsets and itemsize may change. These checks apply to nested fields too. New `zdtypes` and `structured_dtypes` hypothesis strategies back property tests for dtype serialization and layout conversion. ([#4340](https://github.com/zarr-developers/zarr-python/pull/4340))
- `DateTime64` and `TimeDelta64` now normalize `μs` to `us` and keep generic-unit scale factors when converting NumPy dtypes and writing V2 and V3 metadata. V2 metadata spells a scaled generic unit explicitly, such as `[2generic]`, because NumPy's `dtype.str` drops the scale. Generic temporal arrays keep their dtype parameters when CPU buffers are allocated and convert byte order correctly, and generic datetime fill values can be read back, including in structured fields. The default NaT fill value carries the scale factor, so missing chunks of an array such as `m8[2us]` read back as NaT on NumPy < 2.2 instead of an arbitrary count. ([#4342](https://github.com/zarr-developers/zarr-python/pull/4342))
- `LocalStore` no longer blocks the event loop on filesystem calls. `open`, `clear`, `delete`, `delete_dir`, `list`, `list_prefix`, `list_dir`, `move` and `getsize` now run their disk I/O in a worker thread, as `get` and `set` already did. The `LocalStore` tests fail if any async store method touches the filesystem from the event loop thread. ([#4353](https://github.com/zarr-developers/zarr-python/pull/4353))
- Coordinate selections, including `vindex` masks, and orthogonal integer-array selections no longer allocate memory proportional to the total number of chunks, so selecting a few points from an array with billions of chunks no longer raises `MemoryError`. The indexers keep only the occupied chunk IDs and run-end offsets (`chunk_run_ends`); unsorted selections may still need a sort. The dense `chunk_nitems` and `chunk_nitems_cumsum` attributes of `CoordinateIndexer` and `IntArrayDimIndexer` are still available: each is computed on first access and cached, so its identity and in-place mutations persist, and `dataclasses.asdict()` still materializes them. `repr` omits them. Accessing one still allocates memory proportional to the full chunk grid. The new `zarr.core.common.ceildiv_int` computes chunk counts and slice bounds in exact integer arithmetic; `ceildiv` keeps its floating-point behaviour. ([#4356](https://github.com/zarr-developers/zarr-python/pull/4356))
- Runtime code no longer uses `assert`, and ruff's `S101` rule keeps it out. Asserts are stripped under `python -O`, and two were load-bearing: `GroupMetadata.from_dict` asserted on `node_type`, which the array-to-group fallback in `zarr.open` relied on, and `make_store` asserted on `mode`. Both now raise proper errors, `NodeTypeValidationError` and `ValueError`. ([#4363](https://github.com/zarr-developers/zarr-python/pull/4363))
- Arrays whose stored `regular` chunk grid mixes integers with lists of edge lengths, such as `"chunk_shape": [2, [5, 10, 5]]` (written by zarr 3.2.0 and 3.2.1 for `chunks=(2, (5, 10, 5))`, with float edges for float input), can be read again without enabling `array.rectilinear_chunks`. The grid is read as the rectilinear grid it describes, with a `ZarrUserWarning`. Re-saving the array's metadata, or writing chunks to it, stores that rectilinear grid and so requires the flag. A group's consolidated metadata keeps the array's metadata as stored.

    The `array.rectilinear_chunks` flag now gates reading and storing array metadata that declares a rectilinear chunk grid, including in consolidated metadata, rather than the construction of `RectilinearChunkGridMetadata`. An operation that would store such metadata with the flag off (creating an array, `Array.resize`, deleting a member of a group with consolidated metadata, `create_hierarchy`) raises before it deletes or writes anything, and the error names the array. ([#4375](https://github.com/zarr-developers/zarr-python/pull/4375))

- Chunk specifications are now judged by the chunk normalizer alone; the separate duck-typed check for rectilinear input is gone.
    - A chunk size is anything Python's integer protocol accepts, so NumPy integer scalars and 0-d integer arrays work wherever a chunk or shard shape is given, including `zarr.create(..., zarr_format=2)`, which no longer tests the truth value of a NumPy array. A non-integer scalar raises `TypeError`.
    - An explicit list of chunk edges always declares a rectilinear dimension, even when the edges are uniform, so the Zarr format 2 and sharding restrictions apply the same whether the grid is given as lists or as metadata, and `zarr.create` stores it as a rectilinear grid, as `create_array` does.
    - A `RectilinearChunkGridMetadata` made only of bare integers describes a regular grid and is accepted for Zarr format 2 and as the chunk shape of a sharded array.
    - The `chunks` and `chunk_shape` parameters of `zarr.create` and the `ShardsLike` type now declare every specification the normalizer accepts.

    ([#4376](https://github.com/zarr-developers/zarr-python/pull/4376))

- Zarr format 2 arrays with a `<u1` or `>u1` data type can now be read as unsigned 8-bit integers. Serialized metadata continues to use the canonical `|u1` spelling. ([#4381](https://github.com/zarr-developers/zarr-python/pull/4381))
- Made the `fill_value` check on the write path substantially cheaper.
    `NDBuffer.all_equal` runs on every chunk write when `write_empty_chunks` is
    false, which is the default, and it dominated the cost of writing chunks.

    Two changes. The bit-pattern comparison used for a zero `fill_value`, which
    keeps `-0.0` distinct from `0.0`, now views the buffer as an unsigned integer
    of the same width instead of as a void dtype; NumPy has vectorised integer
    comparison loops but no void one, so the void form fell back to a generic
    elementwise path. Separately, the scan now walks slices of the leading axis,
    doubling in length, and returns on the first slice that differs, so a buffer
    that is not uniformly `fill_value` no longer has to be read in full. The
    leading axis is used rather than a flattened view because a chunk is normally
    a strided view into a larger array and cannot be flattened without a copy. A
    buffer that really is uniform is still covered in the same number of element
    comparisons.

    Results are unchanged, including for `-0.0`, NaN, and non-contiguous buffers. ([#4382](https://github.com/zarr-developers/zarr-python/pull/4382))

- Zarr format 2 arrays whose data type is a single-byte boolean or integer, or raw bytes, written with a `<` or `>` byte order (`<i1`, `>b1`, `<V4`, as netCDF-C, Zarr.jl and jzarr write them) can be read again, including as fields of structured data types. Metadata is written back with the canonical `|` spelling. `datetime64` and `timedelta64` no longer accept an object codec in Zarr format 2, and a structured data type with an unrecognized field data type is rejected with `DataTypeValidationError`. ([#4385](https://github.com/zarr-developers/zarr-python/pull/4385))
- A structured data type read through a `DataTypeRegistry` now resolves its fields with that registry instead of the default one. When a field's data type matches nothing, the error reports the field's location in the JSON (for example `at /configuration/fields/1/data_type`) instead of saying the whole structured data type matched nothing. Data types registered through the `zarr.data_type` entry point group are now loaded; previously they were collected but never registered. ([#4387](https://github.com/zarr-developers/zarr-python/pull/4387))
- Zarr format 3 group metadata now accepts extra fields that are objects with `"must_understand": false`, as the specification requires, and writes them back unchanged; previously opening such a group raised `TypeError`. Extra fields of any other shape raise `MetadataValidationError`, both when reading a metadata document and when constructing `GroupMetadata` or `ArrayV3Metadata` directly. `GroupMetadata` exposes these fields as `extra_fields`, like `ArrayV3Metadata`. ([#4391](https://github.com/zarr-developers/zarr-python/pull/4391))
- Sharding `index_codecs` containing a variable-size codec, such as a compressor, are now rejected when the `ShardingCodec` is built, with a clear error. Before, writing failed later with an unexplained `NotImplementedError`. ([#4397](https://github.com/zarr-developers/zarr-python/pull/4397))
- Fixed `FsspecStore.list_dir` over HTTP returning entries that are not children
    of the listed directory. A link to the site root on the index page made a group
    list itself as a member named `""`, in-page anchor links such as `#usage` were
    returned as keys, and directory names kept a trailing `/`. `list_dir` now
    returns each direct child once, by its bare name. ([#4402](https://github.com/zarr-developers/zarr-python/pull/4402))

- `from_array` now raises a `ValueError` when `overwrite=True` and the destination overlaps the source array (the same path, a parent of it, or a path inside it). Previously the destination was deleted before the data was copied, which also deleted the source and left an array of fill values. ([#4405](https://github.com/zarr-developers/zarr-python/pull/4405))
- Opening or creating an array or group with `mode="w"` or `overwrite=True` no longer deletes the existing node when the call fails. Previously the existing node was deleted before the new one was validated, so an invalid argument (an unknown `config` key, an invalid `fill_value`, attributes that are not JSON, an array `zarr.save_group` cannot store) destroyed the existing data and created nothing. `StorePath.open(mode="w")` no longer erases the keys under the path; the new node replaces them once its metadata is valid. On a store that cannot delete keys, such as `ZipStore`, `mode="w"` creates the node when the path is empty and otherwise raises `ContainsArrayError` or `ContainsGroupError` instead of `NotImplementedError`. ([#4410](https://github.com/zarr-developers/zarr-python/pull/4410))
- `Group.empty`, `zeros`, `ones`, `full` and their `*_like` versions now create arrays in the group's zarr format, with that format's default codecs. Previously a Zarr format 2 group got format 3 arrays, written under the group without becoming members of it. Creating an array like one of the other format (`zarr.zeros_like(v2_array)`) no longer fails; the top-level `*_like` functions use the source array's format unless `zarr_format` is passed. ([#4412](https://github.com/zarr-developers/zarr-python/pull/4412))
- `Group.require_array` now applies the `config` argument when it returns an existing array. Previously `config` was only used when `require_array` created a new array, so an existing array was returned with the global defaults. An invalid `config` now raises instead of being ignored. ([#4413](https://github.com/zarr-developers/zarr-python/pull/4413))
- An array `config` with a key that is not a runtime configuration option (for example a misspelled `write_empty_chunk`) now raises a `TypeError` naming the unknown and valid keys. Previously `create_array`, `create`, `open_array` and other functions silently ignored such keys. ([#4414](https://github.com/zarr-developers/zarr-python/pull/4414))
- `zarr.save` now takes `storage_options` as an option instead of treating it as one of the arrays to save: saving a single array with `storage_options` set no longer produces a group holding `arr_0`, and the options now reach the store. `zarr.save_group` no longer fails with `'storage_options' was provided but unused` when the arrays are passed positionally. ([#4415](https://github.com/zarr-developers/zarr-python/pull/4415))
- Byte-order fixes found by running the test suite on a big-endian (s390x) host.
    - Zarr V3 data type metadata carries no byte order, so V3 data types without an explicit `endianness` (`Float64()`, or one parsed from `"float64"`) now use the host byte order instead of little-endian. Big-endian hosts get native arrays, and `dtype="float64"` and `dtype=np.float64` agree. Nothing changes on little-endian hosts, and stored chunks stay little-endian by default.
    - `ShardingCodec` defaults its inner and index `bytes` codecs to little-endian, so sharded arrays written with defaults are byte-identical on every host.
    - The `scale_offset` codec works on arrays whose byte order is not the host's, such as `">f8"` on a little-endian host.
    - Base64 fill values of structured data types in V3 metadata are read and written as little-endian bytes regardless of the in-memory byte order of the fields.
    - Tests no longer assume a little-endian host.

    ([#4435](https://github.com/zarr-developers/zarr-python/pull/4435))

- Fixed `FsspecStore.list_dir` and `FsspecStore.list_prefix` returning nothing below the root of a store whose path is `""` or `"/"`, such as a store opened from `"reference://"`. Nested groups in kerchunk-style references now list their members. ([#4452](https://github.com/zarr-developers/zarr-python/pull/4452))
- Fixed slow reads of 0-d arrays with large fixed-length string dtypes (e.g. `|S1000000`) caused by copying the chunk data multiple times. ([#4466](https://github.com/zarr-developers/zarr-python/pull/4466))
- A stored shard too short to hold its index, including an empty value, now raises `ValueError` reporting a truncated or corrupt shard on every read and partial-write path under either codec pipeline. Previously the asynchronous full-shard read and partial write treated an empty shard as missing, reading the fill value or overwriting it, while other paths failed with a checksum or decode error. zarrs and tensorstore reject such shards too. ([#4475](https://github.com/zarr-developers/zarr-python/pull/4475))
- A sharding codec nested inside another sharding codec is now validated like the outer one: its inner chunk shape must divide the chunk it encodes. Such an array used to be created and opened without error and then read back wrong data or the fill value. `ShardingCodec` also rejects an inner chunk size of 0 or `False` at construction with a `ValueError` naming the dimension, as other implementations do; it used to raise `ZeroDivisionError` when the array was created or opened, or on the first write when nested. ([#4480](https://github.com/zarr-developers/zarr-python/pull/4480))

### Misc

- [#4368](https://github.com/zarr-developers/zarr-python/pull/4368), [#4372](https://github.com/zarr-developers/zarr-python/pull/4372), [#4377](https://github.com/zarr-developers/zarr-python/pull/4377), [#4392](https://github.com/zarr-developers/zarr-python/pull/4392), [#4407](https://github.com/zarr-developers/zarr-python/pull/4407), [#4417](https://github.com/zarr-developers/zarr-python/pull/4417), [#4455](https://github.com/zarr-developers/zarr-python/pull/4455), [#4491](https://github.com/zarr-developers/zarr-python/pull/4491)


## 3.4.0 (2026-09-15)

### Features

- JSON metadata validation now delegates to ``msgspec.convert`` for the type
  coercions it supports (``Literal`` membership, ``int`` / ``bool`` strictness,
  list-to-tuple), replacing the per-field hand-written ``parse_*`` logic.
  User-defined attributes retain their existing JSON handling.
  A latent generator-exhaustion bug in
  ``parse_storage_transformers`` is also fixed. See #3285.

    As a result some metadata inputs are now parsed more strictly. The previous
    per-field checks compared values with ``==``, which accepts any numerically
    equal object, so a float such as ``2.0`` was accepted as ``zarr_format``; it is
    now rejected because it is not an ``int``. Booleans are likewise no longer
    accepted where an ``int`` is expected, since ``bool`` is an ``int`` subclass.
    Metadata that conforms to the Zarr specification is unaffected. ([#4063](https://github.com/zarr-developers/zarr-python/pull/4063))

- `zarr.registry.get_codec_class` now raises `zarr.errors.UnknownCodecError` instead of `KeyError`
  when no implementation is registered for a codec, and `zarr.core.config.BadConfigError` instead of
  `KeyError` when the implementation named in `config["codecs"][name]` is not registered.
  `zarr.registry.get_numcodec` raises `UnknownCodecError` instead of the `ValueError` numcodecs
  raises for an unregistered Zarr format 2 codec id (`numcodecs.errors.UnknownCodecError` on
  numcodecs 0.15.1 and later). All of these are subclasses of `ValueError`, so `except ValueError`
  is unaffected, but `except KeyError` and `except numcodecs.errors.UnknownCodecError` are.

    These errors now name Python packages known to provide the codec, so that a user who cannot read
    an array learns what to install:

    ```text
    An implementation for codec 'wavpack' is not available. Register one explicitly using the codec
    registry (see ...), or install a Python package that registers a codec implementation with
    numcodecs. Known packages supporting this codec: wavpack-numcodecs.
    ```

    The tables covering this live in `src/zarr/registry.py`, one per Zarr format, and include the
    codecs `numcodecs` gates behind its own optional dependencies (`zfpy`, `pcodec`, `crc32c`,
    `msgpack2`). Codec authors can add their published package to them.

    A codec whose `from_dict` raises `KeyError` on a malformed configuration now surfaces as
    `zarr.errors.MetadataValidationError` naming the codec and the missing key. Previously it was
    reported as `UnknownCodecError: Unknown codec: '<configuration key>'`, presenting a configuration
    key as though it were a codec name, and on the `zarr.open` path a bare `KeyError` could be
    swallowed by the array-then-group fallback and reported as an unrelated group error.

    `zarr.errors.UnknownCodecError` is now exported from `zarr.errors`. ([#4277](https://github.com/zarr-developers/zarr-python/pull/4277))

- `zarr.create_array`, `Group.create_array`, `zarr.from_array`, and the entry points built on them now accept a numpy array as the `chunks` or `shards` specification, alongside ints, tuples, and numpy integer scalars. This is new for that API: it has never accepted numpy arrays in any 3.x release, because each entry point compared the specification to the `"auto"` or `"keep"` sentinel string before normalizing it, and for a numpy array that comparison raised numpy's ambiguous-truth-value `ValueError`. Those sentinel checks are now guarded so array-like specifications reach the normalizer, bringing this API in line with the legacy `zarr.create` / `zarr.array` / `zarr.open_array` functions, which have accepted numpy arrays since 2.x. ([#4329](https://github.com/zarr-developers/zarr-python/pull/4329))

### Bugfixes

- Array creation is now O(1) in the number of chunks per dimension. Chunk
  normalization returns a `ChunkGrid` whose uniform dimensions are stored as a
  size + extent pair (`FixedDimension`) instead of being expanded to one entry
  per chunk, so creating arrays like
  `zarr.create_array(store, shape=(2**62,), chunks=(1,), dtype='int32')` succeeds
  instantly instead of raising `ValueError` or allocating gigabytes of memory.
  The intermediate `ChunksTuple` representation was removed in the process, and
  `ChunksLike` now admits per-dimension specs that mix a bare int (uniform chunk
  size) with explicit edge-length sequences, matching what the normalizer and
  the rectilinear grid spec already accepted.
  This fixes the array-creation half of #4174; the coordinate-selection
  allocation reported there is still tracked in that issue (#4172 fixed the
  related case of sorted 1-D coordinate selections). ([#4218](https://github.com/zarr-developers/zarr-python/pull/4218))
- Allow `Group.require_array` to accept a `ZDType` for `dtype`, matching the other array creation methods. Previously an existing array could only be required with a string or NumPy dtype. ([#4189](https://github.com/zarr-developers/zarr-python/pull/4189))
- Consolidated metadata is now reconstructed independently of the order the keys appear in on disk. Previously, sibling subtrees whose keys were not adjacent in the persisted mapping lost their children, which made nodes unreachable through consolidated metadata -- most visibly for sibling groups whose names differ only by case. ([#4227](https://github.com/zarr-developers/zarr-python/pull/4227))
- `FsspecStore.from_mapper` and `FsspecStore.from_url` no longer fail when converting a synchronous instance of an async-capable filesystem whose storage options contain objects that cannot be serialized to JSON (e.g. an `azure.identity.DefaultAzureCredential`). The async instance is now constructed from the original filesystem arguments instead of a JSON round-trip. ([#4239](https://github.com/zarr-developers/zarr-python/pull/4239))
- Numpy integers are accepted as chunk sizes again. Since 3.3.0 a per-dimension chunk size that was a numpy integer (e.g. `chunks=(np.int64(2), np.int64(2))`, as produced by any computed chunk shape) raised `TypeError: 'numpy.int64' object is not iterable`, because the scalar chunk path narrowed on `int` while its caller dispatched on `numbers.Integral`. The same regression had broken numpy arrays as chunk specifications through the legacy `zarr.create` / `zarr.array` / `zarr.open_array` functions, which accepted them in 2.x and 3.2.x; those work again. (`zarr.create_array` and the functions built on it gain numpy-array support separately, in #4329.) A chunk specification that is neither an integer nor iterable now reports the offending value instead of failing with an opaque iteration error. ([#4257](https://github.com/zarr-developers/zarr-python/pull/4257))
- The `cast_value` codec now requires `cast-value-rs>=0.4.2`. Earlier versions of that backend silently corrupted data when handed an array that was not row-major — the layout the `transpose` codec produces — so a `cast_value` codec next to a `transpose` codec would either write transposed values with no error or fail with `ValueError: Input array must be contiguous`. The minimum version is enforced at runtime as well as in the package metadata, so an environment that already has an older `cast-value-rs` installed now raises `ImportError` when the codec is used, instead of corrupting data. ([#4260](https://github.com/zarr-developers/zarr-python/pull/4260))
- Accept [universal-pathlib](https://github.com/fsspec/universal_pathlib) `UPath` objects wherever
  zarr accepts a `StoreLike` value. A remote `UPath` now creates an `FsspecStore` using the
  filesystem and storage options the `UPath` already carries, and a local `UPath` creates a
  `LocalStore`, so that `UPath('/data')` and `Path('/data')` behave the same.

    Previously this worked only by accident: in universal-pathlib < 0.3 every `UPath` subclassed
    `pathlib.Path` and implemented `__fspath__`, so remote paths were either converted to a URI string
    by the caller or wrapped in a `LocalStore` that happened to dispatch through fsspec. Since
    universal-pathlib 0.3 remote paths do neither, and passing one raised
    `TypeError: Unsupported type for store_like`.

    `FsspecStore.from_upath` also now converts the `UPath`'s filesystem to async mode, instead of
    raising `TypeError` for synchronous filesystems and warning for sync-mode instances of async ones. ([#4265](https://github.com/zarr-developers/zarr-python/pull/4265))

- Explicit per-chunk size lists now always produce a rectilinear chunk grid,
  even when the sizes happen to describe a regular grid (all equal, or all equal
  with a smaller trailing chunk). Previously such input was silently collapsed to
  a regular grid, which changed resize semantics: a regular grid grows by
  extending the uniform pattern, while a rectilinear grid appends a new edge
  chunk — the behavior an append-oriented layout like `(168,) * 13 + (24,)`
  relies on. The grid kind now follows the input syntax, matching 3.2.x:
  scalar chunk sizes (including numpy integers and the `-1` sentinel) produce a
  regular grid, nested sequences produce a rectilinear grid. Rectilinear grids
  remain gated behind `zarr.config.set({"array.rectilinear_chunks": True})`.
  See #4174 for the accompanying O(1) chunk normalization change.

    One consequence for users who never enable rectilinear chunks: because a
    nested sequence now always requests a rectilinear grid, a per-dimension
    sequence of edge lengths that happens to be uniform — for example the
    `((4,), (4,))` or `[[3, 3, 1]]` form that a dask array's `.chunks` attribute
    produces — is no longer quietly accepted as a regular grid when the
    `array.rectilinear_chunks` option is off. Such input raises
    `ValueError: Rectilinear chunk grids are experimental and disabled by default`,
    exactly as it did in 3.2.x; the silent acceptance existed only in 3.3.0. Pass
    one integer per dimension (e.g. `chunks=(4, 4)`, or a dask array's
    `.chunksize`) to request a regular grid.

    `zarr.from_array` with the default `chunks="keep"` / `shards="keep"` now
    reproduces the source's stored grid exactly: a rectilinear grid is passed
    through in O(number of dimensions), with uniform dimensions keeping their
    bare-int shorthand; sharding under a rectilinear shard grid is preserved
    instead of being silently dropped; and the default `write_data=True` copy
    works for every grid kind. `Array.chunks` is now defined for any sharded array
    (the inner chunks of a shard are always regular), and for sharded arrays with
    a rectilinear shard grid `Array.info` no longer raises — it reports the shard
    shape as `<variable>` — while `Array.nchunks_initialized` counts the chunks of
    each initialized shard individually instead of raising.

    Apart from the nested-sequence input form noted above, everything described
    here concerns rectilinear chunk grids, which remain an experimental feature
    gated behind `zarr.config.set({"array.rectilinear_chunks": True})`; arrays
    with regular chunk grids are unaffected. ([#4218](https://github.com/zarr-developers/zarr-python/pull/4218))

- A `scale_offset` codec configured with a string-valued zero scale is now rejected. `scale` accepts strings, and no string is ever equal to `0`, so `"0"`, `"0.0"` and the hex form `"0x0000000000000000"` skipped the "scale must be non-zero" check that the numeric `0` triggers. On float data types the array was created, every chunk was written as zero and read back as `nan` with no error, and the zero scale was persisted to the metadata so reopening the store reproduced it; on integer data types the codec raised `ZeroDivisionError` instead of `ValueError`. The check now runs on the parsed scalar rather than the value as supplied. ([#4279](https://github.com/zarr-developers/zarr-python/pull/4279))
- Fixed a `ValueError` when setting an orthogonal selection on a sharded array where more than one dimension is indexed by an array. The sharding codec re-derives an indexer from the chunk selection it is handed, which turns such a selection into a coordinate selection addressing the value buffer flat, so the write failed on a shape mismatch. Both partial-encode paths are fixed, so the write works under either codec pipeline. ([#4284](https://github.com/zarr-developers/zarr-python/pull/4284))
- Fixed integer array indexing with unsigned index dtypes. An unsorted index such as
  `np.array([3, 0], dtype="uint8")` spanning more than one chunk raised `IndexError`, because
  the order check used `np.diff`, which wraps on unsigned dtypes and misclassified a
  descending selection as increasing. Separately, a `uint64` index raised `IndexError` on both
  `array[...]` and `array.vindex[...]` — sorted or not — because `uint64` promotes to
  `float64` against a signed chunk offset. Index arrays are now cast to `intp`.

    Unsigned indices are bounds-checked before this conversion, so values such as
    `np.uint64(2**64 - 1)` are rejected rather than wrapping to a negative index and
    reading or overwriting an element at the end of the array.

    Negative-index normalization copies indices before modifying them, preserving
    caller-owned arrays and supporting read-only index arrays. Reusing one index
    array across axes of different lengths now normalizes each axis independently. ([#4286](https://github.com/zarr-developers/zarr-python/pull/4286))

- `zarr.from_array` now defaults to the fill value and the attributes of the source array. Previously both were silently discarded: the array was created with the data type's default scalar and no attributes.

    An explicit `fill_value=None` now selects the data type's default scalar (Zarr format 3) or a null fill value (Zarr format 2), consistently with `create_array`, and an empty `attributes` dict creates the array with no attributes. ([#4288](https://github.com/zarr-developers/zarr-python/pull/4288))

- Fixed an infinite loop when creating a 0-dimensional array with `shards="auto"` while the `array.target_shard_size_bytes` config option is set. Such arrays now resolve to `shards=()`, matching the behavior when no shard size target is configured. ([#4305](https://github.com/zarr-developers/zarr-python/pull/4305))
- Fixed `chunks=-1` on a zero-length axis resolving to an invalid chunk size of 0, which caused a `ValueError`, `ZeroDivisionError`, or infinite loop depending on the sharding configuration. Such axes now get chunk size 1, matching `chunks="auto"`. ([#4307](https://github.com/zarr-developers/zarr-python/pull/4307))
- Fixed a `ValueError` when setting an orthogonal selection on a sharded array that mixes an integer index with two or more array indices, such as `a.oindex[[3, 1, 2], 1, [0, 2]] = value`. The fix for the array-only case in #4284 reshaped the value only when its shape matched the coordinate selection exactly; the sharding codec now also ravels a value that is the selection's shape minus the integer-indexed axes. Values of any other rank are left alone, so a write that is invalid on an unsharded array fails the same way on a sharded one. Both partial-encode paths share one helper for this. ([#4316](https://github.com/zarr-developers/zarr-python/pull/4316))
- Opening a Zarr format 3 array whose codec's ``from_dict`` raised a ``KeyError`` with no arguments used to fail with an unrelated ``IndexError: tuple index out of range`` while formatting the error message. Because that ``IndexError`` is not a ``ValueError``, it also escaped the array-then-group fallback in ``zarr.open`` and broke group operations such as ``Group.members()`` and ``"child" in group`` when any child array used such a codec. The ``KeyError`` is now always reported as a ``MetadataValidationError`` naming the codec, with the offending key included only when the ``KeyError`` carried one. ([#4324](https://github.com/zarr-developers/zarr-python/pull/4324))
- `zarr.from_array` now deep-copies the source array's attributes instead of sharing nested dicts and lists between the source and the new array. Previously, mutating a nested attribute on the new array (for example ``dst.attrs["meta"]["tags"].append(...)``) silently changed the source array's in-memory attributes too. Deeply nested attributes can raise `RecursionError` during the copy even if they can be stored and reopened; the threshold depends on Python's recursion limit and call stack. Pass `attributes={}` to omit inherited attributes. ([#4325](https://github.com/zarr-developers/zarr-python/pull/4325))
- Fixed `chunks=False` on a zero-length axis resolving to a chunk size of 0, which raised a `ValueError` for Zarr format 3, raised a `ZeroDivisionError` with `shards="auto"`, and silently wrote invalid `chunks` metadata for Zarr format 2. `False` now takes the same path as `chunks=-1`, so such axes get chunk size 1, matching `chunks="auto"`. ([#4328](https://github.com/zarr-developers/zarr-python/pull/4328))
- `from_array` preserves a Zarr source's explicit data type instead of trying to infer it from its NumPy dtype, allowing variable-length bytes arrays to be copied. ([#4335](https://github.com/zarr-developers/zarr-python/pull/4335))
- The documentation build and the documentation test suite no longer delete a `data/` directory relative to the current working directory. Two executable docs sessions opened with `shutil.rmtree('data', ignore_errors=True)` to make their examples re-runnable; because executed docs blocks run in the process working directory rather than the docs tree, `mkdocs build -f <repo>/mkdocs.yml` or `pytest tests/test_docs.py` started from any directory containing a `data/` folder — a project checkout, or `/` — silently emptied it. The sdist ships `docs/` and `tests/` and `testpaths` collects `docs/user-guide`, so this reached anyone running the shipped test suite, not only contributors. The deletions are gone; the on-disk examples in the quick start, arrays, groups, storage and performance guides now create with `overwrite=True` (or `zarr.save_array(..., mode="w")`), which is also what a reader re-running an example needs, and a new docs test rejects any executed block that calls a filesystem deletion. ([#4339](https://github.com/zarr-developers/zarr-python/pull/4339))
- Missing Zarr format 3 imagecodecs now name `imagecodecs-zarr` as a known provider, alongside `virtual-tiff` where both packages register the codec. ([#4351](https://github.com/zarr-developers/zarr-python/pull/4351))
- `LocalStore` now retries the rename that publishes a written file when Windows
  reports the destination as transiently busy (`ERROR_ACCESS_DENIED` or
  `ERROR_SHARING_VIOLATION`). Replacing a name that was itself replaced moments
  earlier intermittently fails this way in a single process, which aborted
  otherwise ordinary writes. The retry is bounded to well under a second, is a
  no-op off Windows, and never retries the `FileExistsError` that the `exclusive`
  path uses to report an existing node. This mitigates but does not fully resolve
  #3522: a second process holding the destination open for longer than the retry
  budget will still fail. Zarr v2 had the equivalent retry from #698 and it was
  not carried over when atomic writes arrived in #3412. ([#4358](https://github.com/zarr-developers/zarr-python/pull/4358))

### Improved Documentation

- Added a Roadmap page to the documentation outlining future plans and intended changes to the library. ([#4149](https://github.com/zarr-developers/zarr-python/pull/4149))
- Converted remaining reStructuredText-style double-backtick markup to Markdown
  single backticks in the docstrings of `zarr.api.asynchronous`,
  `zarr.api.synchronous`, `zarr.core.array`, `zarr.registry`, and
  `zarr.storage._common`. No functional changes. ([#4193](https://github.com/zarr-developers/zarr-python/pull/4193))
- Document how to reassign Read the Docs version slugs when publishing a subpackage release. ([#4236](https://github.com/zarr-developers/zarr-python/pull/4236))
- Added a "Related Projects" page to the documentation listing the companion
  packages developed in this repository — `zarr-metadata` and `zarr-indexing` —
  and linked it from the landing page. Links to those packages now use the
  canonical `https://zarr.readthedocs.io/projects/...` URLs, and each companion
  package's documentation links back to the `zarr-python` docs. ([#4247](https://github.com/zarr-developers/zarr-python/pull/4247))

### Misc

- [#4213](https://github.com/zarr-developers/zarr-python/pull/4213), [#4261](https://github.com/zarr-developers/zarr-python/pull/4261), [#4326](https://github.com/zarr-developers/zarr-python/pull/4326), [#4331](https://github.com/zarr-developers/zarr-python/pull/4331)


## 3.3.0 (2026-07-30)

### Features

- Optimizes reading multiple chunks from a shard. Serial calls to `Store.get()`
  in the sharding codec have been replaced with a single call to
  `Store.get_ranges()`, which coalesces nearby byte ranges and fetches them
  concurrently. ([#3004](https://github.com/zarr-developers/zarr-python/pull/3004))
- Added a `subchunk_write_order` option to `ShardingCodec` to control the physical order of subchunks within a shard. Supported values are `morton`, `unordered`, `lexicographic`, and `colexicographic`. `unordered` makes no guarantee about subchunk layout. This setting affects only on-disk layout, not the data read back, and is not persisted in array metadata: it applies per codec instance and is not recovered when reopening a sharded array. ([#3826](https://github.com/zarr-developers/zarr-python/pull/3826))
- Added `SyncByteGetter` and `SyncByteSetter` runtime-checkable protocols and a `get_ranges_sync` method on the `Store` ABC. These let custom byte getters/setters opt into the synchronous codec pipeline's fast path for in-memory IO, which the sharding codec uses for its inner chunks. ([#3885](https://github.com/zarr-developers/zarr-python/pull/3885))
- Added `FusedCodecPipeline`, an opt-in codec pipeline that runs codec compute synchronously and in bulk (avoiding the per-chunk async scheduling overhead of the default `BatchedCodecPipeline`), giving large speedups for sharded arrays. The default `BatchedCodecPipeline` is unchanged for standard configurations, so existing code keeps working unless you opt in; enable the new pipeline with `zarr.config.set({"codec_pipeline.path": "zarr.core.codec_pipeline.FusedCodecPipeline"})`. ([#3885](https://github.com/zarr-developers/zarr-python/pull/3885))
- Add `zarr.abc.store.Store.get_ranges` for concurrent, coalesced multi-range reads from a single key. The method is defined on the `Store` ABC with a default implementation built on `Store.get`, so every store inherits a working version; stores with native multi-range backends (e.g. `FsspecStore`) can override for efficiency. Coalescing knobs (`max_concurrency`, `max_gap_bytes`, `max_coalesced_bytes`) are passed as keyword arguments to `get_ranges`. Failures from underlying fetches surface as a `BaseExceptionGroup` (PEP 654); callers should use `except*` to filter for specific exception types such as `FileNotFoundError`. ([#3925](https://github.com/zarr-developers/zarr-python/pull/3925))
- Two new fields on `ArrayConfig` control how the sharding codec coalesces partial-shard reads: `sharding_coalesce_max_gap_bytes` (default 1 MiB) and `sharding_coalesce_max_bytes` (default 16 MiB). When reading multiple chunks from the same shard, nearby byte ranges are merged into a single request to the store if separated by no more than `sharding_coalesce_max_gap_bytes` and the merged read stays within `sharding_coalesce_max_bytes`. Defaults are seeded from the matching `array.sharding_coalesce_max_gap_bytes` / `array.sharding_coalesce_max_bytes` keys in [`zarr.config`][] at array-creation time, and can be overridden per array by passing `config={...}` to [`zarr.create_array`][]. ([#3987](https://github.com/zarr-developers/zarr-python/pull/3987))

- Added `Group.get_array`, `Group.get_group`, `AsyncGroup.get_array`, and `AsyncGroup.get_group`: type-safe accessors that return the child array or group at a given path, raising `ArrayNotFoundError` / `GroupNotFoundError` if no node exists there, and `ContainsGroupError` / `ContainsArrayError` if the node is not of the requested kind. Unlike `Group.__getitem__`, which returns `Array | Group`, these methods have precise return types. Nested paths like `"subgroup/subarray"` are supported. ([#4128](https://github.com/zarr-developers/zarr-python/pull/4128))
- `ZipStore` now accepts an open binary file-like object in place of a path, enabling
  zip archives on remote storage (e.g. a file opened with `fsspec` or an
  `obstore.ReadableFile`). Operations that require a filesystem location
  (`clear`, `move`) raise `NotImplementedError` for file-object-backed stores. ([#4187](https://github.com/zarr-developers/zarr-python/pull/4187))

### Bugfixes

- Stop emitting an `UnstableSpecificationWarning` when serializing the `struct` data type to Zarr V3 metadata. The `struct` data type now has a stable Zarr V3 specification. The legacy `structured` alias and the unspecified `null_terminated_bytes`, `raw_bytes`, and `variable_length_bytes` data types continue to warn. ([#4100](https://github.com/zarr-developers/zarr-python/pull/4100))
- Fix equality comparison of `ArrayV2Metadata` and `ArrayV3Metadata` objects with a
  `NaN` fill value. Such objects are now compared by their JSON-serialized form, so two
  otherwise-identical metadata objects with a `NaN` (or infinite) fill value compare equal. ([#2929](https://github.com/zarr-developers/zarr-python/issues/2929))
- Fixed `BytesCodec.from_dict` so that `BytesCodec` instances roundtrip to / from
  their dict representation. `BytesCodec.from_dict` now interprets a missing
  `endian` configuration as `endian=None` (matching what `BytesCodec.to_dict`
  emits), instead of falling back to the system's native byte order. ([#3417](https://github.com/zarr-developers/zarr-python/pull/3417))
- Fixed `save_array`, `Group.__setitem__`, and `load` for 0-dimensional arrays. ([#3469](https://github.com/zarr-developers/zarr-python/issues/3469))
- Fixed inner-codec spec evolution for sharded arrays. The sharding codec now threads the array spec through its inner codec chain when evolving codecs, so a codec that changes the dtype upstream of `BytesCodec` no longer leaves the inner chain evolved against the wrong spec (which previously failed at decode time). This runs on the default `BatchedCodecPipeline` as well. Standard inner chains (`[BytesCodec]`, `[BytesCodec, ZstdCodec]`, transpose + bytes) are byte-identical to before. Restores the behavior of #2179. ([#3885](https://github.com/zarr-developers/zarr-python/pull/3885))
- Make chunk normalization properly handle `-1` as a compact representation of the
  length of an entire axis. Reject several previously-accepted but ill-defined
  chunk specifications: `chunks=True` (previously silently produced size-1 chunks),
  chunk tuples shorter than the array's number of dimensions (previously padded to
  the array's shape), and `None` as a per-dimension chunk size. These all now
  raise informative errors. Also fix chunk handling for 0-length array dimensions,
  and add explicit rejection of 0-length chunks. ([#3899](https://github.com/zarr-developers/zarr-python/pull/3899))
- Handle missing consolidated metadata in leaf Group nodes. ([#3954](https://github.com/zarr-developers/zarr-python/issues/3954))
- Corrected the JSON type definitions for the `numpy.datetime64` and
  `numpy.timedelta64` data types in Zarr V3 metadata: the `configuration` object
  (holding `unit` and `scale_factor`) is now required, matching the published
  specifications for these data types. Also updated the specification links in
  the docstrings to point to the zarr-extensions repository. ([#3955](https://github.com/zarr-developers/zarr-python/pull/3955))
- Fixed writing to 0-dimensional arrays that use the sharding codec. Previously
  assigning to a 0-dimensional sharded array raised an error. ([#3966](https://github.com/zarr-developers/zarr-python/pull/3966))
- Fix flaky stateful test bookkeeping when `delete_dir` matches string prefixes instead of true directory descendants. Previously a path such as `6/faNT…` could be incorrectly removed when deleting `6/f`. (See [issue #3977](https://github.com/zarr-developers/zarr-python/issues/3977).) ([#3977](https://github.com/zarr-developers/zarr-python/issues/3977))
- `FsspecStore.close()` no longer closes the underlying fsspec filesystem or its
  network session. fsspec caches and shares filesystem instances across callers,
  so the store cannot know whether it is the only user, and closing a shared
  session would break other stores; the filesystem's lifecycle belongs to
  whoever created it. ([#4165](https://github.com/zarr-developers/zarr-python/pull/4165))

- Fixed an invalid `zarr.create_array` example in the quick-start documentation (it passed an unsupported `mode` argument) and made the cloud-storage example execute against a mock S3 backend in CI. Added a test ensuring every Python code block in the documentation is either executed or explicitly opted out with a documented reason, so an invalid example can no longer go untested. ([#4016](https://github.com/zarr-developers/zarr-python/issues/4016))
- Fixed `ObjectStore.list_dir` for object-store listings that include a directory-marker object matching the requested non-root prefix. ([#4032](https://github.com/zarr-developers/zarr-python/issues/4032))
- Prevents mutation of the attributes dict provided by the user by copying them instead of keeping the reference ([#4059](https://github.com/zarr-developers/zarr-python/issues/4059))
- Fixed several storage and codec bugs:

    - Reading a value with a `SuffixByteRequest` larger than the value now correctly returns the whole value (matching HTTP `bytes=-N` suffix-range semantics), instead of silently returning incorrect data for `MemoryStore`.
    - `LoggingStore.get_partial_values` and `FsspecStore.get_partial_values` no longer return empty results when `key_ranges` is passed as a one-shot iterable (e.g. a generator).
    - `Store.getsize_prefix` no longer over-counts sibling keys that merely share a string prefix (e.g. `getsize_prefix("foo")` no longer includes keys under `foobar/`).
    - `ZipStore.close()` no longer raises `AttributeError` when the store was created but never opened (including when used as a context manager without any I/O).
    - `codecs_from_list` now raises a descriptive `TypeError` when a `BytesBytesCodec` immediately follows an `ArrayArrayCodec`, instead of a misleading "Required ArrayBytesCodec was not found" `ValueError`.

    ([#4074](https://github.com/zarr-developers/zarr-python/pull/4074))

- Fixed writing Fortran-ordered (F-contiguous) arrays through the variable-length string and bytes codecs and through numcodecs array-array filters such as `Delta`, `FixedScaleOffset` and `PackBits`. Chunks are now passed to numcodecs as C-contiguous arrays, so elements are no longer stored in transposed order. ([#4116](https://github.com/zarr-developers/zarr-python/pull/4116))
- Fix silent byte-order corruption for structured dtypes with the `bytes` codec: multi-byte fields are now byte-swapped to the codec's configured `endian` on write and decoded honoring it on read, so non-native-endian structured data (e.g. big-endian fields, as produced by virtual references to external data) round-trips correctly. ([#4141](https://github.com/zarr-developers/zarr-python/issues/4141))

- Fix `zarr.api.asynchronous.open_like` so it can create a new array by default when the
  target path does not already exist. It now defaults to `mode="a"`; when using a read-only
  store to open an existing array, pass `mode="r"` explicitly. ([#3352](https://github.com/zarr-developers/zarr-python/pull/3352))
- `MemoryStore` now copies buffers as they are written, so it never retains the
  caller's memory. Previously an uncompressed write handed the store a zero-copy
  view of the user's array, and mutating that array afterwards would silently
  rewrite chunks already committed to the store.

    Only `MemoryStore` is affected: stores that serialize on write, such as
    `LocalStore` and `ZipStore`, never aliased the caller's memory. Uncompressed
    writes to a `MemoryStore` are correspondingly slower, since the copy that makes
    the stored data independent is now actually performed; compressed writes are
    unchanged. Buffers supplied through the `store_dict` argument remain the
    caller's responsibility and are stored as-is. ([#4157](https://github.com/zarr-developers/zarr-python/pull/4157))

- Fixed the opt-in `FusedCodecPipeline` for sharded arrays whose inner or index codec chain contains a codec implementing only the async codec interface (no `SupportsSyncCodec`). Such arrays previously raised `TypeError: All codecs must implement SupportsSyncCodec` on both read and write; the pipeline now declines its synchronous fast path for them and falls back to the async path, matching the behavior of the default `BatchedCodecPipeline`. Fully sync-capable codec chains keep the fast path unchanged. ([#4179](https://github.com/zarr-developers/zarr-python/pull/4179))
- Fixed `TypeError: unhashable type: 'writeable void-scalar'` when writing to sharded arrays whose fill value is a `np.void` scalar, e.g. arrays with a structured dtype.

    `ArraySpec` equality and hashing now compare the fill value by its byte representation rather than numeric equality. As a result, two specs with a `NaN` (or `NaT`) fill value now compare equal, while fill values of `-0.0` and `0.0` now compare unequal. This also restores the sharding codec's per-chunk spec cache, which had been disabled because of this bug. ([#4183](https://github.com/zarr-developers/zarr-python/pull/4183))

- `FusedCodecPipeline` no longer runs chunk IO and codec compute on the thread
  driving zarr's internal event loop. Previously each read/write executed its
  synchronous fast path inline on that loop thread, and because every sync-API
  call from every user thread is serviced by the same loop, concurrent
  operations serialized behind each other's codec work — reported as the fused
  pipeline being slower than `BatchedCodecPipeline` for zstd-compressed data
  under multi-threaded (e.g. dask) access. The synchronous batch now runs on a
  worker thread (one hop per batch, not per chunk), keeping the loop free.
  Multi-threaded single-chunk reads of compressed data now scale with reader
  threads; single-threaded performance is unchanged. ([#4194](https://github.com/zarr-developers/zarr-python/pull/4194))
- The end-to-end benchmarks no longer invoke `sudo` to drop the OS page cache during a regular `pytest` run. Cache clearing is now opt-in via the `ZARR_BENCHMARK_CLEAR_CACHE` environment variable, which the benchmark CI jobs set. ([#4199](https://github.com/zarr-developers/zarr-python/pull/4199))
- Fixed the opt-in `FusedCodecPipeline` for serializers that advertise the partial-decode/encode mixins with only the documented async partial methods: the partial dispatch previously asserted on the private `_decode_partial_sync`/`_encode_partial_sync` hooks (an `AssertionError`, or an `AttributeError` mid-IO under `python -O`); such codecs now take the full-chunk sync path. ([#4201](https://github.com/zarr-developers/zarr-python/pull/4201))
- Fixed `FusedCodecPipeline` (the opt-in synchronous pipeline) silently skipping
  array-array/bytes-bytes codecs placed outside a sharding serializer on its
  partial-decode/partial-encode fast paths. With an outer compressor (e.g.
  `compressors=[GzipCodec()]` around a `ShardingCodec` serializer), the fused
  pipeline wrote non-conforming stored bytes that `BatchedCodecPipeline` (and any
  other conforming reader) could not read, and could fail to read data that
  `BatchedCodecPipeline` had written. With an outer array-array codec (e.g.
  `TransposeCodec`), it silently returned wrong data in both directions with no
  error. Only the opt-in `FusedCodecPipeline` was affected; the default
  `BatchedCodecPipeline` was never impacted. ([#4202](https://github.com/zarr-developers/zarr-python/pull/4202))
- Fixed silent data corruption in the experimental `FusedCodecPipeline`: reordering or duplicating fancy-index reads (e.g. `arr[perm, :]`, `arr.oindex[[0, 0, 1], :]`) on uncompressed, crc-free sharded arrays could return the shard in natural order because the vectorized whole-shard decode accepted any selection whose output shape matched the shard shape. The bulk decode now fires only for identity full-shard reads, declines structured dtypes (whose byte-order handling it lacks), and requires shard-index offsets to exactly tile the data section, so corrupt indexes with overlapping or out-of-range offsets can no longer be served as array data. ([#4203](https://github.com/zarr-developers/zarr-python/pull/4203))
- `ManagedMemoryStore.get_sync`/`set_sync`/`delete_sync` now apply the store's
  `path` prefix, matching the async `get`/`set`/`delete` methods. Previously the
  sync methods were inherited unchanged from `MemoryStore` and used the raw key,
  so code that takes the sync fast path (e.g. `FusedCodecPipeline`) would read
  and write chunks outside the store's `path` prefix, silently returning fill
  values when the data was re-read through a fresh handle. `GpuMemoryStore.set_sync`
  now converts its value to a `gpu.Buffer`, matching `set`, so writes through the
  sync API keep the store's all-values-are-GPU invariant. Also fixed
  `ManagedMemoryStore.get_partial_values` applying its `path` prefix twice
  whenever `path` is non-empty, which made it always return `None` for every
  requested key.

    The shared store test suite (`zarr.testing.store.StoreTests`) gained
    sync/async parity checks — comparing sync and async observations of the same
    key on the same store instance, including with a `byte_range` — so every
    store subclass now exercises this invariant. The suite's former
    `test_get_bytes`/`test_get_json` methods (and their `_sync` variants) were
    folded into these parity tests and no longer exist as separate methods. ([#4204](https://github.com/zarr-developers/zarr-python/pull/4204))

- Fixed several small correctness issues from the codec-pipeline performance work: construction-time
  codec warnings (e.g. sharding's "disables partial reads" warning) no longer fire twice per array
  open — including for `FusedCodecPipeline`, which previously re-warned via its own codec-chain
  reconstruction and, on the async fallback path, on every decode/encode call; `concurrent_iter` now
  schedules its tasks eagerly, matching its documented contract; an invalid
  `codec_pipeline.max_workers` config/environment value now warns and falls back to the default
  instead of raising mid-read; and `FusedCodecPipeline`'s async fallback helpers now cancel
  already-spawned fetch/decode/write tasks instead of abandoning them in the background when one
  fails. ([#4205](https://github.com/zarr-developers/zarr-python/pull/4205))
- Fixed `FusedCodecPipeline`'s gating of its synchronous fast paths: stores exposing only part of the sync surface (e.g. `set_sync` without `get_sync`) now fall back cleanly to the async path instead of failing mid-write, and `WrapperStore` now forwards `get_sync`/`set_sync`/`delete_sync` to the wrapped store so wrapped sync-capable stores keep the fast path. The capability decision uses a private, interim convention (`zarr.abc.store._store_supports_sync_io`) rather than new public API, pending a formal sync/async store architecture. Also fixed `LatencyStore`: synchronous reads and writes now pay the configured latency, `get_ranges`/`get_partial_values` no longer bypass latency injection, and derived stores (e.g. from `with_read_only`) keep a stochastic `(loc, scale)` latency configuration instead of freezing a single sample. ([#4206](https://github.com/zarr-developers/zarr-python/pull/4206))
- `DefaultChunkKeyEncoding.decode_chunk_key` now validates that a chunk key
  starts with the configured `c<separator>` prefix and raises `ValueError` for
  malformed keys, instead of silently decoding them incorrectly. ([#4219](https://github.com/zarr-developers/zarr-python/pull/4219))

### Improved Documentation

- Document the changes to `zarr.errors` in the 3.0 migration guide, including the removal of v2 exception classes and the introduction of `NodeNotFoundError`. ([#3009](https://github.com/zarr-developers/zarr-python/issues/3009))
- Clarify the difference between `zarr.load` and `zarr.open` in their docstrings.
  `load` eagerly reads data into an in-memory array, while `open` returns a
  lazy `Array` or `Group` backed by the store, with `See Also` cross-references
  linking the two. ([31817c68](https://github.com/zarr-developers/zarr-python/commit/31817c68))
- Updated the custom dtype example in `examples/custom_dtype/custom_dtype.py` to
  use only the public API, eliminating all non-public imports, illustrating what
  users should do.

    To better support this, the following types and functions were made available
    from public modules:

    | Type/Function             | Non-public module        | Public module |
    | ------------------------- | ------------------------ | ------------- |
    | `DataTypeValidationError` | `zarr.core.dtype.common` | `zarr.errors` |
    | `JSON`                    | `zarr.core.common`       | `zarr.types`  |
    | `ZarrFormat`              | `zarr.core.common`       | `zarr.types`  |
    | `DTypeConfig_V2`          | `zarr.core.dtype.common` | `zarr.types`  |
    | `DTypeJSON`               | `zarr.core.dtype.common` | `zarr.types`  |
    | `DTypeSpec_V2`            | `zarr.core.dtype.common` | `zarr.dtype`  |
    | `check_dtype_spec_v2`     | `zarr.core.dtype.common` | `zarr.dtype`  |

    `DataTypeValidationError` was *moved* to `zarr.errors`. Importing it from
    `zarr.core.dtype.common` (its original location), `zarr.core.dtype`, or
    `zarr.dtype` still works but now raises a `ZarrDeprecationWarning`. The remaining
    types and functions are simply re-exported from the listed public module. ([#4052](https://github.com/zarr-developers/zarr-python/pull/4052))

- Document a self-merge policy in the contributor guide, describing when a core developer may merge their own pull request without a second reviewer and which changes warrant more caution. ([#4053](https://github.com/zarr-developers/zarr-python/pull/4053))
- Fixed many documentation errors found in a full review of the user guide, including
  prose contradicted by rendered example output on the performance page, invisible
  code blocks, an incorrect S3 example, stale "not yet implemented" claims in the
  v3 migration guide, and undocumented optional dependency groups. Also improved
  navigation order, cross-linking between pages, and coverage of group member
  enumeration, bulk attribute updates, and the `use_consolidated` keyword. ([#4132](https://github.com/zarr-developers/zarr-python/pull/4132))
- Fixed the documented default of ``max_age_seconds`` in the ``CacheStore`` docstring: the default is ``"infinity"`` (no expiration), not ``None``, which is rejected. Also noted that ``cache_store`` must support deletes. ([#4133](https://github.com/zarr-developers/zarr-python/pull/4133))

- Added a blog section to the documentation, with a post covering two performance
  highlights of the 3.3.0 release: the opt-in `FusedCodecPipeline` and byte-range
  coalescing for partial reads of sharded arrays.

    Added two runnable examples that accompany the post:
    `examples/codec_pipeline_performance` compares the `BatchedCodecPipeline` and
    `FusedCodecPipeline` on a sharded array across two stores and two codec
    regimes, showing when the fused pipeline's thread pool helps and when it does
    not, and `examples/sharding_coalescing` demonstrates how read coalescing
    reduces the number of store requests when reading subregions of a sharded
    array.

    Also removed the hardware-specific speedup figures from the `FusedCodecPipeline`
    release note, since they depend on the array layout, codec, and machine. ([#4191](https://github.com/zarr-developers/zarr-python/pull/4191))

### Deprecations and Removals

- The ``BloscShuffle`` and ``BloscCname`` enums (``zarr.codecs.BloscShuffle``,
  ``zarr.codecs.BloscCname``) are now deprecated. Pass the equivalent literal
  string (e.g. ``"zstd"``, ``"bitshuffle"``) when constructing a ``BloscCodec``.
  The enum classes remain importable but emit ``DeprecationWarning`` on member
  access, and will be removed in a future release. They are no longer ``Enum``
  subclasses: constructor calls (e.g. ``BloscCname("zstd")``), iteration, and
  ``.value`` access no longer work. ``BloscCodec.cname`` and
  ``BloscCodec.shuffle`` are now plain strings rather than enum members.

    Additional renames in ``zarr.codecs.blosc`` from the same change: the type
    aliases ``Shuffle`` and ``CName`` are now ``BloscShuffleLiteral`` and
    ``BloscCnameLiteral``, the constant ``SHUFFLE`` is now ``BLOSC_SHUFFLE``
    (with a new ``BLOSC_CNAME`` alongside it), and ``BloscShuffle.from_int``
    now returns a literal string rather than an enum member. ([#3963](https://github.com/zarr-developers/zarr-python/pull/3963))

- The ``Endian`` (``zarr.codecs.bytes.Endian``) and ``ShardingCodecIndexLocation``
  (``zarr.codecs.ShardingCodecIndexLocation``) enums are now deprecated. Pass the
  equivalent literal string instead (e.g. ``"little"`` / ``"big"``, ``"start"`` /
  ``"end"``). The enum classes remain importable but emit ``DeprecationWarning``
  on member access, and will be removed in a future release. ``BytesCodec.endian``
  and ``ShardingCodec.index_location`` are now plain strings rather than enum
  members.

    Two follow-on changes from this deprecation:

    - ``NDBuffer.byteorder`` now returns a literal string (``"little"`` or
      ``"big"``) rather than an ``Endian`` member. Subclasses overriding this
      property should update their return type.
    - The module-level binding ``zarr.codecs.bytes.default_system_endian`` was
      removed. ``BytesCodec()`` continues to default to ``sys.byteorder``;
      external callers that imported ``default_system_endian`` should use
      ``sys.byteorder`` directly.

    Additionally, the module-level function ``zarr.codecs.sharding.parse_index_location``
    was made private as part of this change.

    ([#3968](https://github.com/zarr-developers/zarr-python/pull/3968))

- Removed the NumPy 1.x implementation of the `VariableLengthUTF8` data type because NumPy 1.x is no longer supported under [SPEC0](https://scientific-python.org/specs/spec-0000/). ([#3973](https://github.com/zarr-developers/zarr-python/pull/3973))

### Misc

- [#4139](https://github.com/zarr-developers/zarr-python/pull/4139), [#4140](https://github.com/zarr-developers/zarr-python/pull/4140), [#3908](https://github.com/zarr-developers/zarr-python/pull/3908), [#3972](https://github.com/zarr-developers/zarr-python/pull/3972), [#3975](https://github.com/zarr-developers/zarr-python/pull/3975), [#3979](https://github.com/zarr-developers/zarr-python/pull/3979), [#3990](https://github.com/zarr-developers/zarr-python/pull/3990), [#3998](https://github.com/zarr-developers/zarr-python/pull/3998), [#4000](https://github.com/zarr-developers/zarr-python/pull/4000), [#4001](https://github.com/zarr-developers/zarr-python/pull/4001), [#4012](https://github.com/zarr-developers/zarr-python/pull/4012), [#4046](https://github.com/zarr-developers/zarr-python/pull/4046), [#4054](https://github.com/zarr-developers/zarr-python/pull/4054), [#4073](https://github.com/zarr-developers/zarr-python/issues/4073), [#4086](https://github.com/zarr-developers/zarr-python/issues/4086), [#4138](https://github.com/zarr-developers/zarr-python/pull/4138)

- [#4172](https://github.com/zarr-developers/zarr-python/pull/4172)

## 3.2.1 (2026-05-05)

### Bugfixes

- Fixed a `CastValue` validation bug where the "can we use an out-of-range mode" check
  inspected the source dtype instead of the target dtype. This meant arrays with a
  float source dtype and an integer target dtype incorrectly raised a `ValueError`
  when configured with a `wrap` out-of-range mode. ([#3938](https://github.com/zarr-developers/zarr-python/pull/3938))
- Fixed a bug where the codec pipeline evolved each codec against the original
  array spec instead of the spec produced by upstream array-to-array codecs. This
  caused failures whenever an upstream codec changed the dtype between codec
  boundaries — e.g. arrays using `CastValue` to convert a single-byte source dtype
  (`int8`) to a multi-byte target dtype (`int16`) raised a `ValueError` from
  `BytesCodec` about a missing `endian` configuration. ([#3941](https://github.com/zarr-developers/zarr-python/pull/3941))
- Fixed breakage in existing fsspec-dependent workflows caused by associating the "memory" URL scheme with
instances of `ManagedMemoryStore` instead of fsspec's memory-backed store. After this change, store URLs with a "memory" scheme are handled differently when `fsspec` is installed:
with `fsspec`, a `FsspecStore` backed by a `MemoryFileSystem` is used. Without `fsspec`,
a `ManagedMemoryStore` is used. ([#3944](https://github.com/zarr-developers/zarr-python/pull/3944))

## 3.2.0 (2026-04-30)

### Features

- Adds a new in-memory storage backend called `ManagedMemoryStore`. Instances of `ManagedMemoryStore`
  function similarly to `MemoryStore`, but instances of `ManagedMemoryStore` can be constructed from
  a URL like `memory://store`. ([#3679](https://github.com/zarr-developers/zarr-python/pull/3679))
- Added `array.read_missing_chunks` configuration option. When set to `False`, reading missing chunks raises a `ChunkNotFoundError` instead of filling them with the array's fill value. ([#3748](https://github.com/zarr-developers/zarr-python/pull/3748))
- Added `Struct` class (subclass of `Structured`) implementing the zarr-extensions `struct` dtype spec. Uses object-style field format and dict fill values. Legacy `Structured` remains available for backward compatibility. ([#3781](https://github.com/zarr-developers/zarr-python/pull/3781))
- Add support for rectilinear (variable-sized) chunk grids. This feature is experimental and
  must be explicitly enabled via `zarr.config.set({'array.rectilinear_chunks': True})`.

    Rectilinear chunks can be used through:

    - **Creating arrays**: Pass nested sequences (e.g., `[[10, 20, 30], [50, 50]]`) to `chunks`
      in `zarr.create_array`, `zarr.from_array`, `zarr.zeros`, `zarr.ones`, `zarr.full`,
      `zarr.open`, and related functions, or to `chunk_shape` in `zarr.create`.
    - **Opening existing arrays**: Arrays stored with the `rectilinear` chunk grid are read
      transparently via `zarr.open` and `zarr.open_array`.
    - **Rectilinear sharding**: Shard boundaries can be rectilinear while inner chunks remain regular.

    **Breaking change**: The `validate` method on `BaseCodec` and `CodecPipeline` now receives
    a `ChunkGridMetadata` instance instead of a `ChunkGrid` instance for the `chunk_grid`
    parameter. Third-party codecs that override `validate` and inspect the chunk grid will need to
    update their type annotations. No known downstream packages were using this parameter. ([#3802](https://github.com/zarr-developers/zarr-python/pull/3802))

- Add `cast_value` and `scale_offset` codecs. ([#3874](https://github.com/zarr-developers/zarr-python/pull/3874))

### Bugfixes

- Fix `SyncError` raised when assigning a `zarr.Array` as the value in a `__setitem__` call (e.g. `dst[:] = src` where `src` is a zarr array). The source array is now converted to a NumPy array before entering the async codec pipeline. ([#3611](https://github.com/zarr-developers/zarr-python/issues/3611))
- Fix an issue that prevents the correct parsing of special NumPy `uint32` dtypes resulting e.g.
  from bit wise operations on `uint32` arrays on Windows. ([#3797](https://github.com/zarr-developers/zarr-python/pull/3797))
- Fix `ZipStore.list()`, `list_dir()`, and `exists()` to auto-open the zip file when called before `open()`, consistent with the existing behavior of `get()` and `set()`. ([#3846](https://github.com/zarr-developers/zarr-python/issues/3846))
- Fix handling of `NaT` default fill values for `datetime64` and `timedelta64` data types. Equality checks now use `numpy.isnat` so that the default fill value compares correctly against `NaT`. ([#3863](https://github.com/zarr-developers/zarr-python/pull/3863))
- Use the unit associated with the `Datetime64` data type when creating the default `Nat` scalar value. ([#3920](https://github.com/zarr-developers/zarr-python/pull/3920))

### Improved Documentation

- Document removal of `zarr.storage.init_group` in v3 migration guide, with replacement using `zarr.open_group`/`zarr.create_group`. ([#2720](https://github.com/zarr-developers/zarr-python/issues/2720))
- Document the `threading.max_workers` configuration option in the performance guide. ([#3492](https://github.com/zarr-developers/zarr-python/issues/3492))
- Corrects the type annotation reported for the `batch_info` parameter in the `CodecPipeline.write`
  method docstring. ([#3836](https://github.com/zarr-developers/zarr-python/pull/3836))
- Remove result="ansi" from code blocks in the user guide that were causing empty output cells in the rendered documentation. ([#3845](https://github.com/zarr-developers/zarr-python/pull/3845))

### Deprecations and Removals

- Remove deprecated `zarr.convenience` and `zarr.creation` modules. ([#3900](https://github.com/zarr-developers/zarr-python/pull/3900))
- Remove the deprecated `zarr_version` parameter from several functions and methods. That parameter is replaced with `zarr_format`. ([#3901](https://github.com/zarr-developers/zarr-python/pull/3901))
- Remove deprecated `Group` methods `array`, `require_dataset`, and `create_dataset`. ([#3902](https://github.com/zarr-developers/zarr-python/pull/3902))
- Remove deprecated `AsyncArray.create` and `Array.create` methods. ([#3903](https://github.com/zarr-developers/zarr-python/pull/3903))

### Misc

- [#3546](https://github.com/zarr-developers/zarr-python/issues/3546), [#3793](https://github.com/zarr-developers/zarr-python/pull/3793), [#3800](https://github.com/zarr-developers/zarr-python/pull/3800), [#3828](https://github.com/zarr-developers/zarr-python/pull/3828), [#3830](https://github.com/zarr-developers/zarr-python/pull/3830), [#3833](https://github.com/zarr-developers/zarr-python/pull/3833), [#3837](https://github.com/zarr-developers/zarr-python/pull/3837), [#3897](https://github.com/zarr-developers/zarr-python/pull/3897)


## 3.1.6 (2026-03-19)

### Features

- Exposes the array runtime configuration as an attribute called `config` on the `Array` and
  `AsyncArray` classes. The previous `AsyncArray._config` attribute is now a deprecated alias for `AsyncArray.config`. ([#3668](https://github.com/zarr-developers/zarr-python/pull/3668))
- Adds a method for creating a new `Array` / `AsyncArray` instance with a new runtime configuration, and fixes inaccurate documentation about the `write_empty_chunks` configuration parameter. ([#3668](https://github.com/zarr-developers/zarr-python/pull/3668))
- Adds synchronous methods to stores that do not benefit from an async event loop. The shape of these methods is defined by protocol classes to support structural subtyping. ([#3725](https://github.com/zarr-developers/zarr-python/pull/3725))
- Fix near-miss penalty in `_morton_order` with hybrid ceiling+argsort strategy. ([#3718](https://github.com/zarr-developers/zarr-python/pull/3718))

### Bugfixes

- Correct the target bytes number for auto-chunking when auto-sharding. ([#3603](https://github.com/zarr-developers/zarr-python/pull/3603))
- Fixed a bug in the sharding codec that prevented nested shard reads in certain cases. ([#3655](https://github.com/zarr-developers/zarr-python/pull/3655))
- Fix obstore `_transform_list_dir` implementation to correctly relativize paths (removing `lstrip` usage). ([#3657](https://github.com/zarr-developers/zarr-python/pull/3657))
- Raise error when trying to encode `numpy.dtypes.StringDType` with `na_object` set. ([#3695](https://github.com/zarr-developers/zarr-python/pull/3695))
- `CacheStore`, `LoggingStore` and `LatencyStore` now support with_read_only. ([#3700](https://github.com/zarr-developers/zarr-python/pull/3700))
- Skip chunk coordinate enumeration in resize when the array is only growing, avoiding unbounded memory usage for large arrays. ([#3702](https://github.com/zarr-developers/zarr-python/pull/3702))
- Fix a performance bug in morton curve generation. ([#3705](https://github.com/zarr-developers/zarr-python/pull/3705))
- Add a dedicated in-memory cache for byte-range requests to the experimental `CacheStore`. ([#3710](https://github.com/zarr-developers/zarr-python/pull/3710))
- `BaseFloat._check_scalar` rejects invalid string values. ([#3586](https://github.com/zarr-developers/zarr-python/issues/3586))
- Apply drop_axes squeeze in partial decode path for sharding. ([#3763](https://github.com/zarr-developers/zarr-python/pull/3763))
- Set `copy=False` in reshape operation. ([#3649](https://github.com/zarr-developers/zarr-python/pull/3649))
- Validate that dask-style chunks have regular shapes. ([#3779](https://github.com/zarr-developers/zarr-python/pull/3779))

### Improved Documentation

- Add documentation example for creating uncompressed arrays in the Compression section of the user guide. ([#3464](https://github.com/zarr-developers/zarr-python/issues/3464))
- Add AI-assisted code policy to the contributing guide. ([#3769](https://github.com/zarr-developers/zarr-python/pull/3769))
- Added a glossary. ([#3767](https://github.com/zarr-developers/zarr-python/pull/3767))

### Misc

- [#3562](https://github.com/zarr-developers/zarr-python/pull/3562), [#3605](https://github.com/zarr-developers/zarr-python/pull/3605), [#3619](https://github.com/zarr-developers/zarr-python/pull/3619), [#3623](https://github.com/zarr-developers/zarr-python/pull/3623), [#3636](https://github.com/zarr-developers/zarr-python/pull/3636), [#3648](https://github.com/zarr-developers/zarr-python/pull/3648), [#3656](https://github.com/zarr-developers/zarr-python/pull/3656), [#3658](https://github.com/zarr-developers/zarr-python/pull/3658), [#3673](https://github.com/zarr-developers/zarr-python/pull/3673), [#3704](https://github.com/zarr-developers/zarr-python/pull/3704), [#3706](https://github.com/zarr-developers/zarr-python/pull/3706), [#3708](https://github.com/zarr-developers/zarr-python/pull/3708), [#3712](https://github.com/zarr-developers/zarr-python/pull/3712), [#3713](https://github.com/zarr-developers/zarr-python/pull/3713), [#3717](https://github.com/zarr-developers/zarr-python/pull/3717), [#3721](https://github.com/zarr-developers/zarr-python/pull/3721), [#3728](https://github.com/zarr-developers/zarr-python/pull/3728), [#3778](https://github.com/zarr-developers/zarr-python/pull/3778)


## 3.1.5 (2025-11-21)

### Bugfixes

- Fix formatting errors in the release notes section of the docs. ([#3594](https://github.com/zarr-developers/zarr-python/pull/3594))


## 3.1.4 (2025-11-20)

### Features

- The `Array` class can now also be parametrized in the same manner as the `AsyncArray` class, allowing Zarr format v2 and v3 `Array`s to be distinguished.
  New types have been added to `zarr.types` to help with this. ([#3304](https://github.com/zarr-developers/zarr-python/pull/3304))
- Adds `zarr.experimental.cache_store.CacheStore`, a `Store` that implements caching by combining two other `Store` instances. See the [docs page](https://zarr.readthedocs.io/en/latest/user-guide/experimental#cachestore) for more information about this feature. ([#3366](https://github.com/zarr-developers/zarr-python/pull/3366))
- Adds a `zarr.experimental` module for unstable user-facing features. ([#3490](https://github.com/zarr-developers/zarr-python/pull/3490))
- Add a `array.target_shard_size_bytes` to [`zarr.config`][] to allow users to set a maximum number of bytes per-shard when `shards="auto"` in, for example, [`zarr.create_array`][]. ([#3547](https://github.com/zarr-developers/zarr-python/pull/3547))
- Make `async_array` on the [`zarr.Array`][] class public (`_async_array` will remain untouched, but its stability is not guaranteed). ([#3556](https://github.com/zarr-developers/zarr-python/pull/3556))

### Bugfixes

- Fix a bug that prevented `PCodec` from being properly resolved when loading arrays using that compressor. ([#3483](https://github.com/zarr-developers/zarr-python/pull/3483))
- Fixed a bug that prevented Zarr Python from opening Zarr V3 array metadata documents that contained
   extra keys with permissible values (dicts with a `"must_understand"` key set to `"false"`). ([#3530](https://github.com/zarr-developers/zarr-python/pull/3530))
- Fixed a bug where the `"consolidated_metadata"` key was written to metadata documents even when
  consolidated metadata was not used, resulting in invalid metadata documents. ([#3535](https://github.com/zarr-developers/zarr-python/pull/3535))
- Improve write performance to large shards by up to 10x. ([#3560](https://github.com/zarr-developers/zarr-python/issues/3560))

### Improved Documentation

- Use mkdocs-material for Zarr-Python documentation ([#3118](https://github.com/zarr-developers/zarr-python/pull/3118))
- Document different values of StoreLike with examples in the user guide. ([#3303](https://github.com/zarr-developers/zarr-python/issues/3303))
- Reorganize the top-level `examples` directory to give each example its own sub-directory. Adds content to the docs for each example. ([#3502](https://github.com/zarr-developers/zarr-python/pull/3502))
- Updated 3.0 Migration Guide to include function signature change to zarr.Array.resize function. ([#3536](https://github.com/zarr-developers/zarr-python/issues/3536))

### Misc

- [#3515](https://github.com/zarr-developers/zarr-python/pull/3515), [#3532](https://github.com/zarr-developers/zarr-python/pull/3532), [#3533](https://github.com/zarr-developers/zarr-python/pull/3533), [#3553](https://github.com/zarr-developers/zarr-python/pull/3553)


## 3.1.3 (2025-09-18)

### Features

- Add a command-line interface to migrate v2 Zarr metadata to v3. Corresponding functions are also provided under zarr.metadata. ([#1798](https://github.com/zarr-developers/zarr-python/issues/1798))
- Add obstore implementation of delete_dir. ([#3310](https://github.com/zarr-developers/zarr-python/pull/3310))
- Adds a registry for chunk key encodings for extensibility. This allows users to implement a custom `ChunkKeyEncoding`, which can be registered via `register_chunk_key_encoding` or as an entry point under `zarr.chunk_key_encoding`. ([#3436](https://github.com/zarr-developers/zarr-python/pull/3436))
- Trying to open a group at a path where an array already exists now raises a helpful error. ([#3444](https://github.com/zarr-developers/zarr-python/pull/3444))

### Bugfixes

- Prevents creation of groups (.create_group) or arrays (.create_array) as children of an existing array. ([#2582](https://github.com/zarr-developers/zarr-python/issues/2582))
- Fix a bug preventing `ones_like`, `full_like`, `empty_like`, `zeros_like` and `open_like` functions from accepting an explicit specification of array attributes like shape, dtype, chunks etc. The functions `full_like`, `empty_like`, and `open_like` now also more consistently infer a `fill_value` parameter from the provided array. ([#2992](https://github.com/zarr-developers/zarr-python/pull/2992))
- LocalStore now uses atomic writes, which should prevent some cases of corrupted data. ([#3411](https://github.com/zarr-developers/zarr-python/issues/3411))
- Fix a potential race condition when using `zarr.create_array` with the `data` parameter set to a NumPy array. Previously Zarr was iterating over the newly created array with a granularity that was too low. Now Zarr chooses a granularity that matches the size of the stored objects for that array. ([#3422](https://github.com/zarr-developers/zarr-python/pull/3422))
- Fix ChunkGrid definition (broken in 3.1.2) ([#3425](https://github.com/zarr-developers/zarr-python/pull/3425))
- Ensure syntax like `root['/subgroup']` works equivalently to `root['subgroup']` when using consolidated metadata. ([#3428](https://github.com/zarr-developers/zarr-python/pull/3428))
- Creating a new group with `zarr.group` no longer errors. This fixes a regression introduced in version 3.1.2. ([#3431](https://github.com/zarr-developers/zarr-python/pull/3431))
- Setting `fill_value` to a float like `0.0` when the data type of the array is an integer is a common mistake. This change lets Zarr Python read arrays with this erroneous metadata, although Zarr Python will not create such arrays. ([#3448](https://github.com/zarr-developers/zarr-python/pull/3448))

### Deprecations and Removals

- The `Store.set_partial_writes` method, which was not used by Zarr-Python, has been removed. `store.supports_partial_writes` is now always `False`. ([#2859](https://github.com/zarr-developers/zarr-python/issues/2859))

### Misc

- [#3376](https://github.com/zarr-developers/zarr-python/pull/3376), [#3390](https://github.com/zarr-developers/zarr-python/pull/3390), [#3403](https://github.com/zarr-developers/zarr-python/pull/3403), [#3449](https://github.com/zarr-developers/zarr-python/pull/3449)

## 3.1.2 (2025-08-25)

### Features

- Added support for async vectorized and orthogonal indexing. ([#3083](https://github.com/zarr-developers/zarr-python/pull/3083))
- Make config param optional in init_array ([#3391](https://github.com/zarr-developers/zarr-python/pull/3391))

### Bugfixes

- Ensure that -0.0 is not considered equal to 0.0 when checking if all the values in a chunk are equal to an array's fill value. ([#3144](https://github.com/zarr-developers/zarr-python/issues/3144))
- Fix a bug in `create_array` caused by iterating over chunk-aligned regions instead of shard-aligned regions when writing data. Additionally, the behavior of `nchunks_initialized` has been adjusted. This function consistently reports the number of chunks present in stored objects, even when the array uses the sharding codec. ([#3299](https://github.com/zarr-developers/zarr-python/pull/3299))
- Opening an array or group with `mode="r+"` will no longer create new arrays or groups. ([#3307](https://github.com/zarr-developers/zarr-python/pull/3307))
- Added `zarr.errors.ArrayNotFoundError`, which is raised when attempting to open a zarr array that does not exist, and `zarr.errors.NodeNotFoundError`, which is raised when failing to open an array or a group in a context where either an array or a group was expected. ([#3367](https://github.com/zarr-developers/zarr-python/pull/3367))
- Ensure passing `config` is handled properly when `open`ing an existing array. ([#3378](https://github.com/zarr-developers/zarr-python/pull/3378))
- Raise a Zarr-specific error class when a codec can't be found by name when deserializing the given codecs. This avoids hiding this error behind a "not part of a zarr hierarchy" warning. ([#3395](https://github.com/zarr-developers/zarr-python/pull/3395))

### Misc

- [#3098](https://github.com/zarr-developers/zarr-python/pull/3098), [#3288](https://github.com/zarr-developers/zarr-python/pull/3288), [#3318](https://github.com/zarr-developers/zarr-python/pull/3318), [#3368](https://github.com/zarr-developers/zarr-python/issues/3368), [#3371](https://github.com/zarr-developers/zarr-python/pull/3371), [#3372](https://github.com/zarr-developers/zarr-python/pull/3372), [#3374](https://github.com/zarr-developers/zarr-python/pull/3374)

## 3.1.1 (2025-07-28)

### Features

- Add lightweight implementations of `.getsize()` and `.getsize_prefix()` for ObjectStore. ([#3227](https://github.com/zarr-developers/zarr-python/pull/3227))

### Bugfixes

- Creating a Zarr format 2 array with the `order` keyword argument no longer raises a warning. ([#3112](https://github.com/zarr-developers/zarr-python/pull/3112))
- Fixed the error message when passing both `config` and `write_empty_chunks` arguments to reflect the current behaviour (`write_empty_chunks` takes precedence). ([#3112](https://github.com/zarr-developers/zarr-python/pull/3112))
- Creating a Zarr format 3 array with the `order` argument now consistently ignores this argument and raises a warning. ([#3112](https://github.com/zarr-developers/zarr-python/pull/3112))
- When using [`from_array`][zarr.api.asynchronous.from_array] to copy a Zarr format 2 array to a Zarr format 3 array, if the memory order of the input array is `"F"` a warning is raised and the order ignored. This is because Zarr format 3 arrays are always stored in "C" order. ([#3112](https://github.com/zarr-developers/zarr-python/pull/3112))
- The `config` argument to [`zarr.create`][zarr.create] (and functions that create arrays) is now used - previously it had no effect. ([#3112](https://github.com/zarr-developers/zarr-python/pull/3112))
- Ensure that all abstract methods of [`ZDType`][zarr.core.dtype.ZDType] raise a `NotImplementedError` when invoked. ([#3251](https://github.com/zarr-developers/zarr-python/pull/3251))
- Register 'gpu' marker with pytest for downstream StoreTests. ([#3258](https://github.com/zarr-developers/zarr-python/pull/3258))
- Expand the range of types accepted by `parse_data_type` to include strings and Sequences.
- Move the functionality of `zarr.core.dtype.parse_data_type` to a new function called `zarr.dtype.parse_dtype`. This change ensures that nomenclature is consistent across the codebase. `zarr.core.dtype.parse_data_type` remains, so this change is not breaking. ([#3264](https://github.com/zarr-developers/zarr-python/pull/3264))
- Fix a regression introduced in 3.1.0 that prevented `inf`, `-inf`, and `nan` values from being stored in `attributes`. ([#3280](https://github.com/zarr-developers/zarr-python/pull/3280))
- Fixes [`Group.nmembers()`][zarr.Group.nmembers] ignoring depth when using consolidated metadata. ([#3287](https://github.com/zarr-developers/zarr-python/pull/3287))

### Improved Documentation

- Expand the data type docs to include a demonstration of the `parse_data_type` function. Expand the docstring for the `parse_data_type` function. ([#3249](https://github.com/zarr-developers/zarr-python/pull/3249))
- Add a section on codecs to the migration guide. ([#3273](https://github.com/zarr-developers/zarr-python/pull/3273))

### Misc

- Remove warnings about vlen-utf8 and vlen-bytes codecs ([#3268](https://github.com/zarr-developers/zarr-python/pull/3268))

## 3.1.0 (2025-07-14)

### Features

- Ensure that invocations of `create_array` use consistent keyword arguments, with consistent defaults.

    [`zarr.api.synchronous.create_array`][] now takes a `write_data` keyword argument
    The `Group.create_array` method takes `data` and `write_data` keyword arguments.
    The functions [`zarr.api.asynchronous.create`][], [`zarr.api.asynchronous.create_array`]
    and the methods `Group.create_array`, `Group.array`, had the default
    `fill_value` changed from `0` to the `DEFAULT_FILL_VALUE` value, which instructs Zarr to
    use the default scalar value associated with the array's data type as the fill value. These are
    all functions or methods for array creation that mirror, wrap or are wrapped by, another function
    that already has a default `fill_value` set to `DEFAULT_FILL_VALUE`. This change is necessary
    to make these functions consistent across the entire codebase, but as this changes default values,
    new data might have a different fill value than expected after this change.

    For data types where 0 is meaningful, like integers or floats, the default scalar is 0, so this
    change should not be noticeable. For data types where 0 is ambiguous, like fixed-length unicode
    strings, the default fill value might be different after this change. Users who were relying on how
    Zarr interpreted `0` as a non-numeric scalar value should set their desired fill value explicitly
    after this change.

- Added public API for Buffer ABCs and implementations.

    Use `zarr.buffer` to access buffer implementations, and
    `zarr.abc.buffer` for the interface to implement new buffer types.

    Users previously importing buffer from `zarr.core.buffer` should update their
    imports to use `zarr.buffer`. As a reminder, all of `zarr.core` is
    considered a private API that's not covered by zarr-python's versioning policy. ([#2871](https://github.com/zarr-developers/zarr-python/issues/2871))

- Adds zarr-specific data type classes.

    This change adds a `ZDType` base class for Zarr V2 and Zarr V3 data types. Child classes are
    defined for each NumPy data type. Each child class defines routines for `JSON` serialization.
    New data types can be created and registered dynamically.

    Prior to this change, Zarr Python had two streams for handling data types. For Zarr V2 arrays,
    we used NumPy data type identifiers. For Zarr V3 arrays, we used a fixed set of string enums. Both
    of these systems proved hard to extend.

    This change is largely internal, but it does change the type of the `dtype` and `data_type`
    fields on the `ArrayV2Metadata` and `ArrayV3Metadata` classes. Previously, `ArrayV2Metadata.dtype`
    was a NumPy `dtype` object, and `ArrayV3Metadata.data_type` was an internally-defined `enum`.
    After this change, both `ArrayV2Metadata.dtype` and `ArrayV3Metadata.data_type` are instances of
    `ZDType`. A NumPy data type can be generated from a `ZDType` via the `ZDType.to_native_dtype()`
    method. The internally-defined Zarr V3 `enum` class is gone entirely, but the `ZDType.to_json(zarr_format=3)`
    method can be used to generate either a string, or dictionary that has a string `name` field, that
    represents the string value previously associated with that `enum`.

    For more on this new feature, see the [documentation](user-guide/data_types.md) ([#2874](https://github.com/zarr-developers/zarr-python/pull/2874))

- Added `NDBuffer.empty` method for faster ndbuffer initialization. ([#3191](https://github.com/zarr-developers/zarr-python/pull/3191))

- The minimum version of NumPy has increased to 1.26. ([#3226](https://github.com/zarr-developers/zarr-python/pull/3226))

- Add an alternate `from_array_metadata_and_store` constructor to `CodecPipeline`. ([#3233](https://github.com/zarr-developers/zarr-python/pull/3233))

### Bugfixes

- Fixes a variety of issues related to string data types.

    - Brings the `VariableLengthUTF8` data type Zarr V3 identifier in alignment with Zarr Python 3.0.8
    - Disallows creation of 0-length fixed-length data types
    - Adds a regression test for the `VariableLengthUTF8` data type that checks against version 3.0.8
    - Allows users to request the `VariableLengthUTF8` data type with `str`, `"str"`, or `"string"`. ([#3170](https://github.com/zarr-developers/zarr-python/pull/3170))

- Add human readable size for No. bytes stored to `info_complete` ([#3190](https://github.com/zarr-developers/zarr-python/pull/3190))

- Restores the ability to create a Zarr V2 array with a `null` fill value by introducing a new
  class `DefaultFillValue`, and setting the default value of the `fill_value` parameter in array
  creation routines to an instance of `DefaultFillValue`. For Zarr V3 arrays, `None` will act as an
  alias for a `DefaultFillValue` instance, thus preserving compatibility with existing code. ([#3198](https://github.com/zarr-developers/zarr-python/pull/3198))

- Fix the type of `ArrayV2Metadata.codec` to constrain it to `numcodecs.abc.Codec | None`.
  Previously the type was more permissive, allowing objects that can be parsed into Codecs (e.g., the codec name).
  The constructor of `ArrayV2Metadata` still allows the permissive input when creating new objects. ([#3232](https://github.com/zarr-developers/zarr-python/pull/3232))

### Improved Documentation

- Add a self-contained example of data type extension to the `examples` directory, and expanded
  the documentation for data types. ([#3157](https://github.com/zarr-developers/zarr-python/pull/3157))

- Add a description on how to create a RemoteStore of a specific filesystem to the `Remote Store` section in `docs/user-guide/storage.md`.
  State in the docstring of `FsspecStore.from_url` that the filesystem type is inferred from the URL scheme.

    It should help a user handling the case when the type of FsspecStore doesn't match the URL scheme. ([#3212](https://github.com/zarr-developers/zarr-python/pull/3212))

### Deprecations and Removals

- Removes default chunk encoding settings (filters, serializer, compressors) from the global
  configuration object.

    This removal is justified on the basis that storing chunk encoding settings in the config required
    a brittle, confusing, and inaccurate categorization of array data types, which was particularly
    unsuitable after the recent addition of new data types that didn't fit naturally into the
    pre-existing categories.

    The default chunk encoding is the same (Zstandard compression, and the required object codecs for
    variable length data types), but the chunk encoding is now generated by functions that cannot be
    reconfigured at runtime. Users who relied on setting the default chunk encoding via the global configuration object should
    instead specify the desired chunk encoding explicitly when creating an array.

    This change also adds an extra validation step to the creation of Zarr V2 arrays, which ensures that
    arrays with a `VariableLengthUTF8` or `VariableLengthBytes` data type cannot be created without the
    correct "object codec". ([#3228](https://github.com/zarr-developers/zarr-python/pull/3228))

- Removes support for passing keyword-only arguments positionally to the following functions and methods:
  `save_array`, `open`, `group`, `open_group`, `create`, `get_basic_selection`, `set_basic_selection`,
  `get_orthogonal_selection`,  `set_orthogonal_selection`, `get_mask_selection`, `set_mask_selection`,
  `get_coordinate_selection`, `set_coordinate_selection`, `get_block_selection`, `set_block_selection`,
  `Group.create_array`, `Group.empty`, `Group.zeroes`, `Group.ones`, `Group.empty_like`, `Group.full`,
  `Group.zeros_like`, `Group.ones_like`, `Group.full_like`, `Group.array`. Prior to this change,
  passing a keyword-only argument positionally to one of these functions or methods would raise a
  deprecation warning. That warning is now gone. Passing keyword-only arguments to these functions
  and methods positionally is now an error.

## 3.0.10 (2025-07-03)

### Bugfixes

- Removed an unnecessary check from `_fsspec._make_async` that would raise an exception when
  creating a read-only store backed by a local file system with `auto_mkdir` set  to `False`. ([#3193](https://github.com/zarr-developers/zarr-python/pull/3193))

- Add missing import for AsyncFileSystemWrapper for _make_async in _fsspec.py ([#3195](https://github.com/zarr-developers/zarr-python/pull/3195))

## 3.0.9 (2025-06-30)

### Features

- Add `zarr.storage.FsspecStore.from_mapper()` so that `zarr.open()` supports stores of type `fsspec.mapping.FSMap`. ([#2774](https://github.com/zarr-developers/zarr-python/pull/2774))

- Implemented `move` for `LocalStore` and `ZipStore`. This allows users to move the store to a different root path. ([#3021](https://github.com/zarr-developers/zarr-python/pull/3021))

- Added `zarr.errors.GroupNotFoundError`, which is raised when attempting to open a group that does not exist. ([#3066](https://github.com/zarr-developers/zarr-python/pull/3066))

- Adds `fill_value` to the list of attributes displayed in the output of the `AsyncArray.info()` method. ([#3081](https://github.com/zarr-developers/zarr-python/pull/3081))

- Use `numpy.zeros` instead of `np.full` for a performance speedup when creating a `zarr.core.buffer.NDBuffer` with `fill_value=0`. ([#3082](https://github.com/zarr-developers/zarr-python/pull/3082))

- Port more stateful testing actions from [Icechunk](https://icechunk.io/en/stable/). ([#3130](https://github.com/zarr-developers/zarr-python/pull/3130))

- Adds a `with_read_only` convenience method to the `Store` abstract base class (raises `NotImplementedError`) and implementations to the `MemoryStore`, `ObjectStore`, `LocalStore`, and `FsspecStore` classes. ([#3138](https://github.com/zarr-developers/zarr-python/pull/3138))

### Bugfixes

- Ignore stale child metadata when reconsolidating metadata. ([#2921](https://github.com/zarr-developers/zarr-python/issues/2921))

- For Zarr format 2, allow fixed-length string arrays to be created without automatically inserting a
  `Vlen-UT8` codec in the array of filters. Fixed-length string arrays do not need this codec. This
  change fixes a regression where fixed-length string arrays created with Zarr Python 3 could not be read with Zarr Python 2.18. ([#3100](https://github.com/zarr-developers/zarr-python/pull/3100))

- When creating arrays without explicitly specifying a chunk size using `zarr.create` and other
  array creation routines, the chunk size will now set automatically instead of defaulting to the data shape.
  For large arrays this will result in smaller default chunk sizes.
  To retain previous behaviour, explicitly set the chunk shape to the data shape.

    This fix matches the existing chunking behaviour of
    `zarr.save_array` and `zarr.api.asynchronous.AsyncArray.create`. ([#3103](https://github.com/zarr-developers/zarr-python/pull/3103))

- When `zarr.save` has an argument `path=some/path/` and multiple arrays in `args`, the path resulted in `some/path/some/path` due to using the `path`
  argument twice while building the array path. This is now fixed. ([#3127](https://github.com/zarr-developers/zarr-python/pull/3127))

- Fix `zarr.open` default for argument `mode` when `store` is `read_only` ([#3128](https://github.com/zarr-developers/zarr-python/pull/3128))

- Suppress `FileNotFoundError` when deleting non-existent keys in the `obstore` adapter.

    When writing empty chunks (i.e. chunks where all values are equal to the array's fill value) to a zarr array, zarr
    will delete those chunks from the underlying store. For zarr arrays backed by the `obstore` adapter, this will potentially
    raise a `FileNotFoundError` if the chunk doesn't already exist.
    Since whether or not a delete of a non-existing object raises an error depends on the behavior of the underlying store,
    suppressing the error in all cases results in consistent behavior across stores, and is also what `zarr` seems to expect
    from the store. ([#3140](https://github.com/zarr-developers/zarr-python/pull/3140))

- Trying to open a StorePath/Array with `mode='r'` when the store is not read-only creates a read-only copy of the store. ([#3156](https://github.com/zarr-developers/zarr-python/pull/3156))

## 3.0.8 (2025-05-19)

!!! warning

    In versions 3.0.0 to 3.0.7 opening arrays or groups with `mode='a'` (the default for many builtin functions) would cause any existing paths in the store to be deleted. This is fixed in 3.0.8, and we recommend all users upgrade to avoid this bug that could cause unintentional data loss.

### Features

- Added a `print_debug_info` function for bug reports. ([#2913](https://github.com/zarr-developers/zarr-python/pull/2913))

### Bugfixes

- Fix a bug that prevented the number of initialized chunks being counted properly. ([#2862](https://github.com/zarr-developers/zarr-python/pull/2862))
- Fixed sharding with GPU buffers. ([#2978](https://github.com/zarr-developers/zarr-python/pull/2978))
- Fix structured `dtype` fill value serialization for consolidated metadata ([#2998](https://github.com/zarr-developers/zarr-python/issues/2998))
- It is now possible to specify no compressor when creating a zarr format 2 array.
  This can be done by passing `compressor=None` to the various array creation routines.

    The default behaviour of automatically choosing a suitable default compressor remains if the compressor argument is not given.
    To reproduce the behaviour in previous zarr-python versions when `compressor=None` was passed, pass `compressor='auto'` instead. ([#3039](https://github.com/zarr-developers/zarr-python/pull/3039))

- Fixed the typing of `dimension_names` arguments throughout so that it now accepts iterables that contain `None` alongside `str`. ([#3045](https://github.com/zarr-developers/zarr-python/pull/3045))
- Using various functions to open data with `mode='a'` no longer deletes existing data in the store. ([#3062](https://github.com/zarr-developers/zarr-python/pull/3062))
- Internally use `typesize` constructor parameter for `numcodecs.blosc.Blosc` to improve compression ratios back to the v2-package levels. ([#2962](https://github.com/zarr-developers/zarr-python/pull/2962))
- Specifying the memory order of Zarr format 2 arrays using the `order` keyword argument has been fixed. ([#2950](https://github.com/zarr-developers/zarr-python/issues/2950))

### Misc

- [#2972](https://github.com/zarr-developers/zarr-python/pull/2972), [#3027](https://github.com/zarr-developers/zarr-python/pull/3027), [#3049](https://github.com/zarr-developers/zarr-python/pull/3049)

## 3.0.7 (2025-04-22)

### Features

- Add experimental ObjectStore storage class based on obstore. ([#1661](https://github.com/zarr-developers/zarr-python/pull/1661))
- Add `zarr.from_array` using concurrent streaming of source data ([#2622](https://github.com/zarr-developers/zarr-python/pull/2622))

### Bugfixes

- 0-dimensional arrays are now returning a scalar. Therefore, the return type of `__getitem__` changed
  to NDArrayLikeOrScalar. This change is to make the behavior of 0-dimensional arrays consistent with
  `numpy` scalars. ([#2718](https://github.com/zarr-developers/zarr-python/pull/2718))
- Fix `fill_value` serialization for `NaN` in `ArrayV2Metadata` and add property-based testing of round-trip serialization ([#2802](https://github.com/zarr-developers/zarr-python/pull/2802))
- Fixes `ConsolidatedMetadata` serialization of `nan`, `inf`, and `-inf` to be
  consistent with the behavior of `ArrayMetadata`. ([#2996](https://github.com/zarr-developers/zarr-python/pull/2996))

### Improved Documentation

- Updated the 3.0 migration guide to include the removal of "." syntax for getting group members. ([#2991](https://github.com/zarr-developers/zarr-python/issues/2991), [#2997](https://github.com/zarr-developers/zarr-python/pull/2997))

### Misc

- Define a new versioning policy based on Effective Effort Versioning. This replaces the old Semantic
  Versioning-based policy. ([#2924](https://github.com/zarr-developers/zarr-python/issues/2924), [#2910](https://github.com/zarr-developers/zarr-python/pull/2910))
- Make warning filters in the tests more specific, so warnings emitted by tests added in the future
  are more likely to be caught instead of ignored. ([#2714](https://github.com/zarr-developers/zarr-python/pull/2714))
- Avoid an unnecessary memory copy when writing Zarr to a local file ([#2944](https://github.com/zarr-developers/zarr-python/pull/2944))

## 3.0.6 (2025-03-20)

### Bugfixes

- Restore functionality of `del z.attrs['key']` to actually delete the key. ([#2908](https://github.com/zarr-developers/zarr-python/pull/2908))

## 3.0.5 (2025-03-07)

### Bugfixes

- Fixed a bug where `StorePath` creation would not apply standard path normalization to the `path` parameter,
  which led to the creation of arrays and groups with invalid keys. ([#2850](https://github.com/zarr-developers/zarr-python/pull/2850))
- Prevent update_attributes calls from deleting old attributes ([#2870](https://github.com/zarr-developers/zarr-python/pull/2870))

### Misc

- [#2796](https://github.com/zarr-developers/zarr-python/pull/2796)

## 3.0.4 (2025-02-23)

### Features

- Adds functions for concurrently creating multiple arrays and groups. ([#2665](https://github.com/zarr-developers/zarr-python/pull/2665))

### Bugfixes

- Fixed a bug where `ArrayV2Metadata` could save `filters` as an empty array. ([#2847](https://github.com/zarr-developers/zarr-python/pull/2847))
- Fix a bug when setting values of a smaller last chunk. ([#2851](https://github.com/zarr-developers/zarr-python/pull/2851))

### Misc

- [#2828](https://github.com/zarr-developers/zarr-python/pull/2828)

## 3.0.3 (2025-02-14)

### Features

- Improves performance of FsspecStore.delete_dir for remote filesystems supporting concurrent/batched deletes, e.g., s3fs. ([#2661](https://github.com/zarr-developers/zarr-python/pull/2661))
- Added `zarr.config.enable_gpu` to update Zarr's configuration to use GPUs. ([#2751](https://github.com/zarr-developers/zarr-python/pull/2751))
- Avoid reading chunks during writes where possible. [#757](https://github.com/zarr-developers/zarr-python/issues/757) ([#2784](https://github.com/zarr-developers/zarr-python/pull/2784))
- `LocalStore` learned to `delete_dir`. This makes array and group deletes more efficient. ([#2804](https://github.com/zarr-developers/zarr-python/pull/2804))
- Add `zarr.testing.strategies.array_metadata` to generate ArrayV2Metadata and ArrayV3Metadata instances. ([#2813](https://github.com/zarr-developers/zarr-python/pull/2813))
- Add arbitrary `shards` to Hypothesis strategy for generating arrays. ([#2822](https://github.com/zarr-developers/zarr-python/pull/2822))

### Bugfixes

- Fixed bug with Zarr using device memory, instead of host memory, for storing metadata when using GPUs. ([#2751](https://github.com/zarr-developers/zarr-python/pull/2751))
- The array returned by `zarr.empty` and an empty `zarr.core.buffer.cpu.NDBuffer` will now be filled with the
  specified fill value, or with zeros if no fill value is provided.
  This fixes a bug where Zarr format 2 data with no fill value was written with un-predictable chunk sizes. ([#2755](https://github.com/zarr-developers/zarr-python/pull/2755))
- Fix zip-store path checking for stores with directories listed as files. ([#2758](https://github.com/zarr-developers/zarr-python/pull/2758))
- Use removeprefix rather than replace when removing filename prefixes in `FsspecStore.list` ([#2778](https://github.com/zarr-developers/zarr-python/pull/2778))
- Enable automatic removal of `needs release notes` with labeler action ([#2781](https://github.com/zarr-developers/zarr-python/pull/2781))
- Use the proper label config ([#2785](https://github.com/zarr-developers/zarr-python/pull/2785))
- Alters the behavior of `create_array` to ensure that any groups implied by the array's name are created if they do not already exist. Also simplifies the type signature for any function that takes an ArrayConfig-like object. ([#2795](https://github.com/zarr-developers/zarr-python/pull/2795))
- Enitialise empty chunks to the default fill value during writing and add default fill values for datetime, timedelta, structured, and other (void* fixed size) data types ([#2799](https://github.com/zarr-developers/zarr-python/pull/2799))
- Ensure utf8 compliant strings are used to construct numpy arrays in property-based tests ([#2801](https://github.com/zarr-developers/zarr-python/pull/2801))
- Fix pickling for ZipStore ([#2807](https://github.com/zarr-developers/zarr-python/pull/2807))
- Update numcodecs to not overwrite codec configuration ever. Closes [#2800](https://github.com/zarr-developers/zarr-python/issues/2800). ([#2811](https://github.com/zarr-developers/zarr-python/pull/2811))
- Fix fancy indexing (e.g. arr[5, [0, 1]]) with the sharding codec ([#2817](https://github.com/zarr-developers/zarr-python/pull/2817))

### Improved Documentation

- Added new user guide on GPU. ([#2751](https://github.com/zarr-developers/zarr-python/pull/2751))

## 3.0.2 (2025-01-31)

### Features

- Test `getsize()` and `getsize_prefix()` in `StoreTests`. ([#2693](https://github.com/zarr-developers/zarr-python/pull/2693))
- Test that a `ValueError` is raised for invalid byte range syntax in `StoreTests`. ([#2693](https://github.com/zarr-developers/zarr-python/pull/2693))
- Separate instantiating and opening a store in `StoreTests`. ([#2693](https://github.com/zarr-developers/zarr-python/pull/2693))
- Add a test for using Stores as context managers in `StoreTests`. ([#2693](https://github.com/zarr-developers/zarr-python/pull/2693))
- Implemented `LoggingStore.open()`. ([#2693](https://github.com/zarr-developers/zarr-python/pull/2693))
- `LoggingStore` is now a generic class. ([#2693](https://github.com/zarr-developers/zarr-python/pull/2693))
- Change StoreTest's `test_store_repr`, `test_store_supports_writes`,
  `test_store_supports_partial_writes`, and `test_store_supports_listing`
  to be implemented using `@abstractmethod`, rather than raising `NotImplementedError`. ([#2693](https://github.com/zarr-developers/zarr-python/pull/2693))
- Test the error raised for invalid buffer arguments in `StoreTests`. ([#2693](https://github.com/zarr-developers/zarr-python/pull/2693))
- Test that data can be written to a store that's not yet open using the store.set method in `StoreTests`. ([#2693](https://github.com/zarr-developers/zarr-python/pull/2693))
- Adds a new function `init_array` for initializing an array in storage, and refactors `create_array`
  to use `init_array`. `create_array` takes two new parameters: `data`, an optional array-like object, and `write_data`, a bool which defaults to `True`.
  If `data` is given to `create_array`, then the `dtype` and `shape` attributes of `data` are used to define the
  corresponding attributes of the resulting Zarr array. Additionally, if `data` is given and `write_data` is `True`,
  then the values in `data` will be written to the newly created array. ([#2761](https://github.com/zarr-developers/zarr-python/pull/2761))

### Bugfixes

- Wrap sync fsspec filesystems with `AsyncFileSystemWrapper`. ([#2533](https://github.com/zarr-developers/zarr-python/pull/2533))
- Added backwards compatibility for Zarr format 2 structured arrays. ([#2681](https://github.com/zarr-developers/zarr-python/pull/2681))
- Update equality for `LoggingStore` and `WrapperStore` such that 'other' must also be a `LoggingStore` or `WrapperStore` respectively, rather than only checking the types of the stores they wrap. ([#2693](https://github.com/zarr-developers/zarr-python/pull/2693))
- Ensure that `ZipStore` is open before getting or setting any values. ([#2693](https://github.com/zarr-developers/zarr-python/pull/2693))
- Use stdout rather than stderr as the default stream for `LoggingStore`. ([#2693](https://github.com/zarr-developers/zarr-python/pull/2693))
- Match the errors raised by read only stores in `StoreTests`. ([#2693](https://github.com/zarr-developers/zarr-python/pull/2693))
- Fixed `ZipStore` to make sure the correct attributes are saved when instances are pickled.
  This fixes a previous bug that prevented using `ZipStore` with a `ProcessPoolExecutor`. ([#2762](https://github.com/zarr-developers/zarr-python/pull/2762))
- Updated the optional test dependencies to include `botocore` and `fsspec`. ([#2768](https://github.com/zarr-developers/zarr-python/pull/2768))
- Fixed the fsspec tests to skip if `botocore` is not installed.
  Previously they would have failed with an import error. ([#2768](https://github.com/zarr-developers/zarr-python/pull/2768))
- Optimize full chunk writes. ([#2782](https://github.com/zarr-developers/zarr-python/pull/2782))

### Improved Documentation

- Changed the machinery for creating changelog entries.
  Now individual entries should be added as files to the `changes` directory in the `zarr-python` repository, instead of directly to the changelog file. ([#2736](https://github.com/zarr-developers/zarr-python/pull/2736))

### Other

- Created a type alias `ChunkKeyEncodingLike` to model the union of `ChunkKeyEncoding` instances and the dict form of the
  parameters of those instances. `ChunkKeyEncodingLike` should be used by high-level functions to provide a convenient
  way for creating `ChunkKeyEncoding` objects. ([#2763](https://github.com/zarr-developers/zarr-python/pull/2763))

## 3.0.1 (2025-01-17)

* Implement `zarr.from_array` using concurrent streaming ([#2622](https://github.com/zarr-developers/zarr-python/pull/2622)).

### Bug fixes

* Fixes `order` argument for Zarr format 2 arrays ([#2679](https://github.com/zarr-developers/zarr-python/pull/2679)).
* Fixes a bug that prevented reading Zarr format 2 data with consolidated
  metadata written using `zarr-python` version 2 ([#2694](https://github.com/zarr-developers/zarr-python/issues/2694)).
* Ensure that compressor=None results in no compression when writing Zarr
  format 2 data ([#2708](https://github.com/zarr-developers/zarr-python/issues/2708)).
* Fix for empty consolidated metadata dataset: backwards compatibility with
  Zarr-Python 2 ([#2695](https://github.com/zarr-developers/zarr-python/pull/2695)).

### Documentation

* Add v3.0.0 release announcement banner ([#2677](https://github.com/zarr-developers/zarr-python/pull/2677)).
* Quickstart guide alignment with V3 API ([#2697](https://github.com/zarr-developers/zarr-python/pull/2697)).
* Fix doctest failures related to numcodecs 0.15 ([#2727](https://github.com/zarr-developers/zarr-python/pull/2727)).

### Other

* Removed some unnecessary files from the source distribution
  to reduce its size. ([#2686](https://github.com/zarr-developers/zarr-python/pull/2686)).
* Enable codecov in GitHub actions ([#2682](https://github.com/zarr-developers/zarr-python/pull/2682)).
* Speed up hypothesis tests ([#2650](https://github.com/zarr-developers/zarr-python/pull/2650)).
* Remove multiple imports for an import name ([#2723](https://github.com/zarr-developers/zarr-python/pull/2723)).

## 3.0.0 (2025-01-09)

3.0.0 is a new major release of Zarr-Python, with many breaking changes.
See the [v3 migration guide](user-guide/v3_migration.md) for a listing of what's changed.

Normal release note service will resume with further releases in the 3.0.0
series.

Release notes for the zarr-python 2.x and 1.x releases can be found here:
https://zarr.readthedocs.io/en/support-v2/release.html
