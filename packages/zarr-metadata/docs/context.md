# Context

Resolving metadata documents requires a context, a `Context`, that defines which metadata definitions apply to a JSON metadata document. This library models resolved metadata as a `(Document, Context)` pair, which might be a bit unintuitive. We explain these design decisions here.

## Why do we need a context

The Zarr V3 spec defines the JSON structure of `zarr.json` for arrays and groups exactly. It defines the members that must be present and the JSON types they must have. It also lists a core set of data types, chunk grids, chunk key encodings and codecs, and lets a document name others that are defined elsewhere. So the __interpretation__ of a name depends on which definitions a reader knows. Relating a JSON value like `"bytes"` to the `bytes` codec requires a mapping from names to codec types.

`zarr-metadata` makes this explicit by validating JSON documents with a __context object__. That context object contains definitions of codecs, data types, etc, which can be matched to the declarations in the JSON document.

### Context example

We will walk through an example that shows how `zarr-metadata` uses context to parse the same metadata in different ways.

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

In the above code snippet we define a `zarr.json` document with three codec declarations. (We will just call them codecs for brevity.) They are named `bytes`, `gzip` and `unknown`. The `bytes` codec here is correctly configured according to the `bytes` codec spec. The `gzip` declaration here violates the `gzip` codec spec because the `level` configuration member is too high. And the `unknown` codec is unknown, it has no specification and cannot be resolved.

These three codecs represent three different scenarios that this library handles, two with distinct failure modes. We demonstrate how this works in the next code snippet.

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

In this example, our context object only contained one codec definition, for the `bytes` codec. But the array metadata document contained three codecs, named `"bytes"`, `"gzip"` and `"unknown"`.

After resolution the `gzip` codec was explicitly flagged as unrecognized. But we can actually check that codec declaration against a real codec definition by expanding our context to include the `GZIP_CODEC` definition:

```python test="true" session="context"
new_context = context.union(ZarrV3Context(codecs=[GZIP_CODEC]))
```

`union` returns a new context that files every definition of both, so the new context claims both `bytes` and `gzip`. The old context is unchanged. To replace a slot instead of adding to it, use `copy(update=...)`.

Now read the same document in the new context. `read_array_metadata_v3` returns everything the read found, instead of raising, so we can look at each codec:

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

- `bytes` is parsed to an `AcceptedDeclaration`. A definition in the context claims the name `bytes`, and the configuration passes its checks.
- The malformed `gzip` is parsed to a `RefusedDeclaration`. A definition claims the name `gzip`, but the configuration fails one of its checks: a `level` of 99 is outside the range gzip allows. The read reports the problem, with its location in the document, and builds no model, so `reading.metadata` is `None`. Building the model directly raises the same problem as a `MetadataValidationError`.
- The `unknown` codec is parsed to an `UnclaimedDeclaration`. Nothing in the context claims the name, so it is kept as written and its configuration is not checked. This is not a problem: the spec [lets a document name codecs](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/core/index.html#extension-codecs) defined outside it, which a reader may not know.

So one JSON document can be valid in one context and invalid in another. This is why a model is a document _and_ the context it was read in: the context defines the interpretation of the document. A model keeps its context, and moving it to another context reads the document again. `refined_in` moves a model to a context that reads each declaration the model's context claims with the same definition, and that may claim more. `with_context` reads the document in any context. Our `small` model was valid in its original context, but it is not valid in the new one:

```python test="true" session="context"
try:
    small.refined_in(new_context)
except MetadataValidationError as error:
    print([problem.loc for problem in error.problems])
# [('codecs', 1, 'configuration', 'level')]
```

An unclaimed declaration is not a problem with the document, but a reader that does not understand a codec cannot decode the array's chunks. `unclaimed_declarations` lists each declaration that nothing in the context claims, except a top-level member the spec does not define that says `"must_understand": false`, so a reader can check that it understands everything it must before it opens the array. `read_openable_node_metadata_v3` reports each of them as a problem. With a valid `gzip` level, the document reads in the new context, and only `unknown` is left:

```python test="true" session="context"
fixed_codecs = (codecs[0], {"name": "gzip", "configuration": {"level": 1}}, codecs[2])
fixed = ZarrV3ArrayMetadata({**document, "codecs": fixed_codecs}, context=new_context)
print(list(fixed.unclaimed_declarations))
# [('codecs', 2)]

# In the small context, gzip is unclaimed too.
print(list(small.unclaimed_declarations))
# [('codecs', 1), ('codecs', 2)]
```

A reader that can decode `bytes` and `gzip` but not `unknown` should refuse to open this array, even though its metadata is valid. Or at least, it's not __invalid__ in its context.
