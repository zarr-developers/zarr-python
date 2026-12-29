# Context

A metadata document is read against a context. A context is a `Context`: the set of definitions that apply to the document. This library models read metadata as a `(Document, Context)` pair. This page explains why.

## Why do we need a context

The Zarr v3 spec defines the JSON structure of `zarr.json` for arrays and groups exactly. It defines the members that must be present and the JSON types they must have. It also lists a core set of data types, chunk grids, chunk key encodings and codecs. A document may name others that are defined elsewhere. So the __interpretation__ of a name depends on which definitions a reader knows. Relating a JSON value like `"bytes"` to the `bytes` codec requires a mapping from names to codec types.

`zarr-metadata` makes this explicit by reading JSON documents against a __context object__. The context holds definitions of codecs, data types and the other extension points. Each definition is matched to the declarations in the document by name.

### Context example

This example reads the same document in two contexts and gets two readings.

```python test="true" session="context"
from zarr_metadata import (
    MetadataValidationError,
    ZarrV3ArrayMetadata,
    ZarrV3ArrayMetadataJSON,
    ZarrV3DeclarationJSON,
)
from zarr_metadata.model import read_array_metadata_v3
from zarr_metadata.v3 import (
    BYTES_CODEC,
    GZIP_CODEC,
    DEFAULT_CHUNK_KEY_ENCODING,
    FLOAT64_DATA_TYPE,
    REGULAR_CHUNK_GRID,
    ZarrV3Context,
)

codecs: tuple[ZarrV3DeclarationJSON, ...] = (
    {"name": "bytes", "configuration": {"endian": "little"}},
    {"name": "gzip", "configuration": {"level": 99}},
    {"name": "unknown"},
)

document: ZarrV3ArrayMetadataJSON = {
    "zarr_format": 3,
    "node_type": "array",
    "shape": (100,),
    "data_type": "float64",
    "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": (10,)}},
    "chunk_key_encoding": {"name": "default"},
    "fill_value": 0,
    "codecs": codecs,
}
```

The document above has three codec declarations, named `bytes`, `gzip` and `unknown`. We call them codecs for short.

- The `bytes` codec is configured as the `bytes` codec spec requires.
- The `gzip` codec breaks the `gzip` codec spec. Its `level` is too high.
- The `unknown` codec has no specification and cannot be resolved.

The library reads each of the three differently. The next block shows how.

```python test="true" session="context"
# A context with one data type, one chunk grid, one chunk key encoding
# and one codec. There's no gzip definition, and no unknown codec definition.
context = ZarrV3Context(
    data_types=[FLOAT64_DATA_TYPE],
    chunk_grids=[REGULAR_CHUNK_GRID],
    chunk_key_encodings=[DEFAULT_CHUNK_KEY_ENCODING],
    codecs=[BYTES_CODEC],
)

# The gzip codec is unclaimed, and its configuration is not checked. The
# document is valid in this context.
small = ZarrV3ArrayMetadata(document, context=context)
print(small.codecs[1])
# UnclaimedDeclaration(json=mappingproxy({'name': 'gzip', 'configuration': mappingproxy({'level': 99})}), name='gzip', read_as=<class 'zarr_metadata.v3._definition.CodecDefinition'>, configuration=mappingproxy({'level': 99}))
```

The context holds one codec definition, for `bytes`. The document has three codecs. The `gzip` codec is read as an `UnclaimedDeclaration`.

To check that declaration against a codec definition, add `GZIP_CODEC` to the context:

```python test="true" session="context"
new_context = context.union(ZarrV3Context(codecs=[GZIP_CODEC]))
```

`union` returns a new context that holds every definition of both. The new context claims both `bytes` and `gzip`. The old context is unchanged. To replace a slot instead of adding to it, use `copy(update=...)`.

Now read the same document in the new context. `read_array_metadata_v3` returns a reading instead of raising. The reading shows each codec:

```python test="true" session="context"
reading = read_array_metadata_v3(document, context=new_context)
for loc, declaration in reading.declarations():
    if loc[0] == "codecs":
        print(loc, type(declaration).__name__)
# ('codecs', 0) AcceptedDeclaration
# ('codecs', 1) RefusedDeclaration
# ('codecs', 2) UnclaimedDeclaration

for problem in reading.problems:
    print(problem.loc, problem.kind, problem.message)
# ('codecs', 1, 'configuration', 'level') invalid_value expected an integer in [0, 9], got 99

print(reading.metadata)
# None
```

These are the three scenarios:

- `bytes` is read as an `AcceptedDeclaration`. A definition in the context claims the name `bytes`, and the configuration passes its checks.
- The malformed `gzip` is read as a `RefusedDeclaration`. A definition claims the name `gzip`, but the configuration fails one of its checks: a `level` of 99 is outside the range gzip allows. The reading holds the problem, with its location in the document, and no model: `reading.metadata` is `None`. Building the model directly raises the same problem as a `MetadataValidationError`.
- `unknown` is read as an `UnclaimedDeclaration`. Nothing in the context claims the name. The declaration is kept as written, and its configuration is not checked. This is not a problem. The spec [lets a document name codecs](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/core/index.html#extension-codecs) defined outside it, and a reader may not know them.

So one JSON document can be valid in one context and invalid in another. The context defines the interpretation of the document. This is why a model is a document _and_ the context it was read in.

A model keeps its context. Moving a model to another context reads the document again:

- `refined_in` moves a model to a context that may claim more. That context must read each declaration the model's context claims with the same definition.
- `with_context` reads the document in any context.

The `small` model was valid in its original context. It is not valid in the new one:

```python test="true" session="context"
try:
    small.refined_in(new_context)
except MetadataValidationError as error:
    print([problem.loc for problem in error.problems])
# [('codecs', 1, 'configuration', 'level')]
```

An unclaimed declaration is not a problem with the document. But a reader that does not understand a codec cannot decode the array's chunks, unless the codec says `"must_understand": false`. [Parsing and Validation](parsing-validation.md) covers that case.

- `unclaimed_declarations` lists each declaration that nothing in the context claims and that a reader must understand. It leaves out a codec, a storage transformer or an extra field that says `"must_understand": false`, with every declaration inside it. An empty result does not guarantee that a reader can decode the chunks. A reader that ignores a codec decodes with the remaining codecs, and those may not form a valid pipeline.
- `read_openable_node_metadata_v3` reports each of them as a problem. It also reports each unclaimed declaration at or inside a codec or storage transformer that says `"must_understand": false`. The caller has to supply a definition for it or leave the optional declaration out. Use this function to check a document before opening the array.

With a valid `gzip` level, the document reads in the new context, and only `unknown` is left:

```python test="true" session="context"
fixed_codecs = (codecs[0], {"name": "gzip", "configuration": {"level": 1}}, codecs[2])
fixed = ZarrV3ArrayMetadata({**document, "codecs": fixed_codecs}, context=new_context)
print(list(fixed.unclaimed_declarations))
# [('codecs', 2)]

# In the small context, gzip is unclaimed too.
print(list(small.unclaimed_declarations))
# [('codecs', 1), ('codecs', 2)]
```

A reader that can decode `bytes` and `gzip` but not `unknown` should refuse to open this array, even though its metadata is valid in the reader's context.
