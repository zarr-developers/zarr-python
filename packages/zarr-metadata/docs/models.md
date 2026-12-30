# Models and readers

A model is a metadata document plus the context it was read in. This page
covers:

- how a document becomes a model,
- what a model exposes,
- how to change a model,
- when two models are equal.

The [Context](context.md) page explains why the context is part of the
model. This page is about using it.

## Readers and readings

Every document type has a reader in `zarr_metadata.model`. A reader does
one read and returns a **reading**. A reading holds everything the read
found, as values. Nothing is raised.

`read_array_metadata_v3` returns:

- Each declaration as the context read it, with its location and the kind
  it was read as. The declaration is one of:
    - an `AcceptedDeclaration`, when a definition claims its name,
    - an `UnclaimedDeclaration`, when no definition does,
    - a `RefusedDeclaration`, when a definition claims it but finds problems.
- Each codec, with the chunk it receives once the members are compared.
- Every problem the read found. The members are compared with each other
  only on a document that meets the conditions in
  [Checks across the document](validation-rules.md#checks-across-the-document).
  So fixing a problem can show another.
- The model, when there are no problems.

The model's `from_json` returns that model, or raises
`MetadataValidationError` with the same problems.

A consumer can walk the declarations to apply its own policy. Nothing is
read twice. Two helpers support this:

- `with_problems` pairs each declaration with its problems. These are the
  problems located in the declaration and in the declarations it contains.
- `canonical_of` returns the simplest spelling of a declaration that has no
  problems. It does not read the declaration again. It simplifies the
  declaration on its own, without the chunk a codec receives.
  `codec_for_chunk` simplifies a codec for its chunk.

The code below finds the declarations that go beyond the core spec. (A
declaration with no name is already a problem.) It also finds the simplest
spelling of each declaration, read alone.

```python test="true" session="models"
import json
from zarr_metadata.model import read_array_metadata_v3
from zarr_metadata.definition import canonical_of, with_problems
from zarr_metadata.v3.definition import CORE_CONTEXT

with open("zarr.json", "rb") as f:
    raw = json.load(f)

reading = read_array_metadata_v3(raw)
beyond_core = [
    loc
    for loc, declaration in reading.declarations()
    if declaration.name is not None and CORE_CONTEXT.claimant(declaration.read_as, declaration.name) is None
]
simplest = {
    loc: canonical_of(declaration, problems)
    for loc, declaration, problems in with_problems(reading.declarations(), reading.problems)
}
metadata = reading.metadata  # None when reading.problems is not empty
```

The other v3 readers work the same way:

- `read_group_metadata_v3` reads a group. It checks the envelope of the
  group's `consolidated_metadata`. It does not read the documents that
  member lists. See [Consolidated metadata](consolidated-metadata.md).
- `read_node_metadata_v3` reads a `zarr.json` of either kind. It picks the
  kind from the document's
  [`node_type`](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/core/index.html#node-type).
  If `node_type` names neither kind, the reading is a
  `ZarrV3UnknownNodeMetadataReading` with the problems. Only `zarr_format`
  is read in that case, so a document of another format is reported as
  not v3.
- `node_metadata_from_json_v3` and `node_metadata_from_key_value_v3` build
  the model of either kind. They work like the models' own `from_json` and
  `from_key_value`.

The v2 array and group readers read a document the same way. First each
member is checked against its TypedDict. Then the context reads the
declarations each member holds. Then the members are compared with each
other, on a document that meets the conditions in
[Checks across the document](validation-rules.md#checks-across-the-document).

- `read_array_metadata_v2` reads an array document with its attributes
  under `attributes`. Its declarations are the `dtype`, the `compressor`
  and each entry of `filters`. In the reading, a `compressor` or
  `filters` that the document writes as `null` is `None`. A `compressor`
  is `UNSET` when the document does not have it, or when it is neither an
  object nor `null`. A `filters` is `UNSET` when the document does not
  have it, or when it is neither an array nor `null`.
- `read_group_metadata_v2` reads a group document. A group has no
  declarations, and no member that depends on another.
- `read_node_metadata_v2` reads the files of a node, each as decoded
  JSON: a `.zarray` or a `.zgroup`, and a `.zattrs` when there is one. A
  v2 document has no `node_type`, so the file says which kind the node
  is. Each problem is located in the file that holds it.
- `node_metadata_from_key_value_v2` builds the model of either kind from
  a store's keys and bytes.

Every reader takes an optional `context`. The default context of a v3 reader
is `CORE_AND_EXTENSIONS_CONTEXT`. The default context of a v2 reader is
`CORE_V2_CONTEXT`.

## A model is a document read in a context

`ZarrV3ArrayMetadata(document, context=...)` reads the document in the
context. The default is `CORE_AND_EXTENSIONS_CONTEXT`. If the
read finds problems, it raises `MetadataValidationError` with all of them.
An invalid model is never built.

- `to_json` returns the document as it was written.
- `to_key_value` writes that same document to store bytes.

Every typed attribute is a view of the read:

- Each declaration appears as the context read it: an
  `AcceptedDeclaration` or an `UnclaimedDeclaration`.
- `shape`, `attributes` and the other members that hold no declaration
  appear as written.

These views are read-only at every level. A list in the document appears
as a tuple. An object appears as a read-only mapping. Nothing in a model
can be changed in place.

`to_json` returns a copy that the caller may change. Each object in it is
a new `dict`. Each array is a new tuple, because the package's JSON
types spell a JSON array as a tuple. `json.dumps` writes the copy. But the
copy does not compare equal to what `json.loads` returns for the same
document, where arrays are lists. To ask whether a model holds a
document, compare models read in the same context:
`ZarrV3ArrayMetadata.from_json(document, context=model.context) == model`.
This also treats a default that the document leaves out as equal to the
default written out.

To change a model, use one of these methods:

- `replace` returns a new model with members of the document replaced, and
  reads it in the model's own context. You do not pass the context again.
  The model itself is unchanged. On Python 3.13 and later,
  `copy.replace(model, ...)` calls `replace` too.
    - Give a member the spec defines by its name.
    - Give any other member in `extra_fields`. This is a mapping from the
      member's name to its value, or to `UNSET` to remove it.
    - On a v3 model, the `extra_fields` property holds declarations, not
      values. Passing a declaration to `replace` raises `TypeError`.
      Give the member's value, `declaration.to_json()[name]`. On a v2
      array model the property holds the values, and `replace` takes it.
    - A name `replace` does not take raises `TypeError`. A misspelled
      member is never written.
- `with_context` reads the document in another context.
- `refined_in` also reads the document in another context. The new context
  may claim what this context left unclaimed. It must read each name that the
  document uses, and that this context claimed, with the same definition.
  Otherwise it raises `ContextConflictError`. For a group, this covers the
  group's own document, not the documents in its consolidated metadata.
- `canonicalize` returns the model with its document in its simplest
  equivalent spelling. See [Canonical documents](#canonical-documents).

## Starting from a default document

`create_default` returns the model of a small, valid document: a scalar
array, or a group with no attributes. It takes the members `replace`
takes. For an array, it derives the chunks, the `fill_value` and the v3
`codecs` from the `shape` and data type, unless you give them. A
`data_type` of `"string"` gets a `fill_value` of `""` and the `vlen-utf8`
codec.

`default_array_metadata_v3`, `default_group_metadata_v3`,
`default_array_metadata_v2` and `default_group_metadata_v2` return that
document as JSON, before it is read. Use one to make several changes that
are only valid together, or to build a document with a problem on purpose:

```python test="true" session="models"
from zarr_metadata.model import ZarrV3ArrayMetadata, default_array_metadata_v3

document = default_array_metadata_v3(shape=(4,), data_type="string")
assert document["fill_value"] == ""

document["shape"] = (8,)  # does not change the chunk grid, which was derived from (4,)
document["codecs"] = (*document["codecs"], {"name": "gzip", "configuration": {"level": 5}})
array = ZarrV3ArrayMetadata.from_json(document)
assert [codec.name for codec in array.codecs] == ["vlen-utf8", "gzip"]
```

The members of an array are derived once, when the function is called. Changing
`data_type` in the document afterwards does not change its `fill_value` or
`codecs`, so give the data type to the function.

For an array, the `context` is used to find the data type's definition, which says what
its default fill value is and, in v3, its default codec. Some data types
have no default fill value, and neither does one the context does not
claim. In v2 the `fill_value` is then `null`, which means none. A v3
document needs a fill value, so `default_array_metadata_v3` raises
`MetadataValidationError` unless you give one. The default data type,
`uint8` in v3 and `|u1` in v2, has a fill value of `0` in every context
that does not say otherwise.

A v3 group may be given a `ZarrV3ConsolidatedMetadata`. Its models are read
in the `context`, and the group's document holds their documents.

## Writing store bytes

`to_key_value` writes a model's document as the JSON bytes a store holds.
A `JSONWriter` decides how those bytes are spelled: `indent`, `sort_keys`,
`ensure_ascii`, `allow_nan` and `trailing_newline`. Its defaults are those
of `json.dumps`. `to_key_value` takes a `JSONWriter` or a mapping of its
settings. You do not need to import the class to change one:

```python test="true" session="models"
from zarr_metadata.model import JSONWriter, ZarrV3GroupMetadata

group = ZarrV3GroupMetadata.create_default(attributes={"b": 1, "a": 2})
print(group.to_key_value({"indent": 2, "sort_keys": True})["zarr.json"].decode())
# {
#   "attributes": {
#     "a": 2,
#     "b": 1
#   },
#   "node_type": "group",
#   "zarr_format": 3
# }
assert group.to_key_value({"indent": 2}) == group.to_key_value(JSONWriter(indent=2))
```

A mapping with a key that is not a setting raises `TypeError`. A
misspelled setting is not ignored. `JSONWriter.from_dict` turns a mapping
into a writer, and `to_dict` turns a writer back into a mapping.

The package accepts a float that is NaN or an infinity in some members,
such as an attribute. If a document holds a `NaN` there, the bytes hold
the bare token `NaN`, which is
[not JSON](validation-rules.md#non-finite-numbers). To refuse to write
one, turn `allow_nan` off. `to_key_value` then raises `ValueError` for a
document that holds such a float:

```python test="true" session="models"
nan = ZarrV3GroupMetadata.create_default(attributes={"a": float("nan")})
print(nan.to_key_value()["zarr.json"].decode())
# {"zarr_format": 3, "node_type": "group", "attributes": {"a": NaN}}
try:
    nan.to_key_value({"allow_nan": False})
except ValueError as error:
    print(type(error).__name__)
# ValueError
```

## Extra fields

An extra field is a top-level member that the spec does not define. The
core spec hands such members to its
[extension rules](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/core/index.html#unknown).

A context can hold a definition for an extra field, under the member's
name. The definition goes in the `array_extra_fields` or
`group_extra_fields` slot of `ZarrV3Context`.

- If a definition claims the name, it reads the member. The declaration is
  the member alone, `{name: value}`.
- Otherwise the member is kept as written, as an `UnclaimedDeclaration`.

The latest spec calls these members
[additional fields](https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html#additional-fields).
That heading comes from
[PR 373](https://github.com/zarr-developers/zarr-specs/pull/373). It
renamed the section that v3.1.0 calls
[Unknown](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/core/index.html#unknown).
As of v3.1.0, no tagged release has the new heading, so the link points at
the latest spec.

Elsewhere, this package uses these words:

- *member*: a name/value pair of a JSON object.
- *declaration*: the value at an extension point.
- *field*: a field of a Python class, such as a dataclass or a pydantic
  model. It also means a part of a structured data type (`StructField`).

A model has two lists of what its context does not recognize:

- `must_understand_fields` lists each unclaimed extra field that does not
  say `"must_understand": false`. The spec
  [requires](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/core/index.html#must-understand)
  a reader to fail to open a node with any such member. This list covers
  extra fields only.
- `unclaimed_declarations` lists every declaration that nothing in the
  context claims, by its location. It covers every kind: data type, chunk
  grid, chunk key encoding, codec, storage transformer and extra field. It
  looks at any depth, such as a codec inside a shard. It leaves out a
  codec, a storage transformer or an extra field that says
  `"must_understand": false`, and every declaration inside it. When it is
  empty, every unclaimed declaration has `"must_understand": false` or is
  inside a declaration that has it. To check a document with such a
  declaration left out, pass the revised document to
  `read_openable_node_metadata_v3`.

## Equality

Two models are equal when they represent the same document, even if they
spell it differently. They must also read each name the document uses
with the same definition. A model whose context claims a codec does not
equal a model of the same document whose context leaves it unclaimed.

Values the package interprets are compared by their canonical spelling.
These are each declaration, and the fill value read against its data type.
`canonical_of` and `canonical_fill_value` return that spelling. The
exception is a v3 codec, which is compared as `codec_for_chunk` writes it.
For example:

- `"NaN"` and `"0x7fc00000"` are the
  [same `float32` fill value](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/data-types/index.html#permitted-fill-values).
- `0.0` and `-0.0` are two different fill values.
- A v3 blosc codec with `noshuffle`
  [ignores `typesize`](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/codecs/blosc/index.html#configuration-parameters).
  So it is the same codec with or without one.
- A v3 `bytes` codec's `endian` orders the bytes of each value. The
  encoding of a value that takes one byte
  [does not depend on it](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/codecs/bytes/index.html#configuration-parameters).
  So in a `uint8` array, a `bytes` codec is the same codec with either
  `endian`, or with none. The codec is compared for the chunk it
  receives. After a `cast_value` to `float32`, the two `endian` values
  are two codecs. `codec_for_chunk` writes a codec, as JSON, in the
  spelling that is compared. `canonical_of` cannot give that spelling,
  because it reads the codec alone.
- A `cast_value` codec with a `rounding` of `nearest-even` is the same
  codec without one, because an absent `rounding`
  [means `nearest-even`](https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/codecs/cast_value/README.md?plain=1#L73).
- A `numpy.datetime64` or `numpy.timedelta64` with a unit of `μs` is the
  same data type with a unit of `us`. The spec of
  [`numpy.datetime64`](https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/data-types/numpy.datetime64/README.md?plain=1#L87-L88)
  and the spec of
  [`numpy.timedelta64`](https://github.com/zarr-developers/zarr-extensions/blob/4da7b37a84f76e660902f6d3de3eaef0e0febae6/data-types/numpy.timedelta64/README.md?plain=1#L90-L91)
  both say the two are equivalent.

A v2 document's
[dtype](https://zarr-specs.readthedocs.io/en/latest/v2/v2.0.html#data-type-encoding),
codecs and fill value are compared the same way:

- `<b1` and `|b1` are one dtype. This holds in `dtype` and in a codec's
  dtype parameter.
- A v2 codec that leaves out a parameter equals one that writes the
  numcodecs default. So `{"id": "zstd", "level": 0}` equals
  `{"id": "zstd", "level": 0, "checksum": false}`.
- A v2 blosc `typesize` is always kept, for every `shuffle`. This
  differs from v3. Numcodecs defines the v2 codecs, and it writes
  `typesize` into each chunk's header. So two v2 blosc codecs that differ
  only in `typesize` encode different bytes, though they decode the same
  data. In v3, the
  [blosc spec](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/codecs/blosc/index.html#configuration-parameters)
  says `noshuffle` ignores `typesize`.
- A v2 fill value is compared as the value NumPy stores for the dtype,
  because the v2 spec gives the dtype as a NumPy typestr.
    - For `<f4`, `0.1` equals `0.10000000149011612`.
    - For `|S3`, `"YQ=="` equals `"YQAA"`, which only adds padding.
    - For `<U2`, `"abc"` equals `"ab"`, because an element of a NumPy
      array holds no more than its size. This differs from v3, where
      `fixed_length_utf32` refuses a string that is too long.
- A v2 node with no `.zattrs` equals one with an empty `.zattrs`. The
  [v2 spec](https://zarr-specs.readthedocs.io/en/latest/v2/v2.0.html#attributes)
  says the key "does not have to be present, and if it is absent the
  attributes should be treated as empty".

In the same way, a v3 document with no `attributes` equals one whose
`attributes` is empty.

The package does not treat every such pair as equal. The spec says that
[`dimension_names`](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/core/index.html#dimension-names)
of all nulls and no `dimension_names` both leave every dimension unnamed,
but the two models are not equal. A v2 `filters` of `[]` does not equal a
`filters` of `null`.

Values the package does not interpret are compared as the text that
`json.dumps` writes for them, with the members of each object sorted.
These are:

- attributes,
- extra fields,
- the configuration of a declaration that nothing in the context claims.

That text tells `true` from `1`, `1` from `1.0`, and `-0.0` from `0.0`. It
does not tell `1e2` from `100.0`, or one order of an object's members from
another. A `NaN` is
[not JSON](validation-rules.md#non-finite-numbers), but `json.dumps`
writes it as the bare token `NaN`. So a `NaN` here equals another `NaN`.

Equal models have equal hashes. They may still write different documents,
because `to_json` writes each document as it was given.

## Canonical documents

`canonicalize` returns a model with its document in its simplest
equivalent spelling. The returned model equals the model it came from.
Every model equal to that one, read in the same context, gives the same document.

```python test="true" session="models"
from zarr_metadata.model import ZarrV3ArrayMetadata

written = ZarrV3ArrayMetadata.from_json(
    {
        "zarr_format": 3,
        "node_type": "array",
        "shape": [4],
        "data_type": "uint8",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 0,
        "codecs": [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "zstd", "configuration": {"level": 1, "checksum": False}},
        ],
        "attributes": {},
    }
)
canonical = written.canonicalize()
assert canonical == written
print(canonical.to_json()["chunk_key_encoding"])
#> {'name': 'default'}
print(canonical.to_json()["codecs"])
#> ({'name': 'bytes'}, {'name': 'zstd', 'configuration': {'level': 1}})
print("attributes" in canonical.to_json())
#> False
```

The canonical document is written from the same parts that `==` compares:

- Each declaration that is not a v3 codec is written as `canonical_of`
  writes it.
- Each v3 codec is written as `codec_for_chunk` writes it for the chunk it
  receives. Above, each `uint8` value takes one byte, so the `endian`
  says nothing.
- The fill value is written as `canonical_fill_value` writes it for the
  data type.
- Three members are left out when they say what their absence says: empty
  `attributes`, empty v3 `storage_transformers`, and a v2
  `dimension_separator` of `"."`. A v3 `dimension_names` of all nulls is
  kept.
- Everything else is kept as written. This includes the attributes. It
  also includes the configuration of a declaration that nothing in the
  context claims, because only its own definition could simplify it. Such
  a declaration in `data_type`, `chunk_grid`, `chunk_key_encoding`,
  `codecs` or `storage_transformers` is still written in the shortest
  form every reader accepts, without an empty `configuration` or a
  `must_understand` of `true`. A `must_understand` of `false` on a codec
  or a storage transformer is kept. A Zarr v3.0 reader does not accept
  that member. An extra field keeps its `must_understand` as written.

A canonical v2 document can be longer than the one it came from:

- A v2 codec is written with each numcodecs default it leaves out. Its
  definition's `canonical` writes it that way.
- A v2 float fill value is written as the float64 that equals the value
  the dtype stores. zarr-python 2 writes it the same way. For `<f4`,
  `0.1` becomes `0.10000000149011612`.

The order of the members of an object is not part of the spelling, because
JSON gives it no meaning. Two equal models can give canonical documents
whose members are in different orders. A `JSONWriter` that sorts them
writes the same bytes for both. Those bytes identify what the document
means:

```python test="true" session="models"
import hashlib

stored = canonical.to_key_value({"sort_keys": True})["zarr.json"]
digest = hashlib.sha256(stored).hexdigest()
```

The other models work the same way.

- A v3 group does not read the documents its `consolidated_metadata`
  lists. Its `canonicalize` keeps them as written.
- `ZarrV3ConsolidatedMetadata.canonicalize` and
  `ZarrV2ConsolidatedMetadata.canonicalize` write each node they list in
  its simplest spelling. A group they list is written as its own
  `canonicalize` writes it, so a listing inside that group is kept as
  written too. zarr-python lists every node of a hierarchy in the root
  group's listing, under its path. The listing of a group inside it is
  empty or absent.

Writing a canonical listing back into its group, with
`replace(consolidated_metadata=...)`, gives a group that does not equal
the original, unless the listing was already in its simplest spelling. A
group compares its listing as written.
