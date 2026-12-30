# Parsing and Validation

## The problem statement

Suppose your program opens a Zarr array written by a stranger. You want to decode some of the chunks of the array. For this to work, your program must transform the array metadata document. It starts as UTF-8-encoded bytes. It must end as a schema for an array and its chunks.

We can break this process down into stages. Each stage brings in more **context** for parsing the metadata. So each stage can discover more kinds of problems. This page walks through the stages, using Zarr v3 array metadata as the example. Group metadata and Zarr v2 metadata are not covered here.

!!! note
    These stages are presented in a logical, narrative order. Every Zarr implementation has to validate JSON metadata, but its code need not follow the stages defined here.

### JSON

At this stage we check that the document is valid JSON.

We read the `zarr.json` object from storage as plain bytes. Those bytes must be UTF-8 text that encodes valid JSON.

This procedure yields one of two values:

1. A JSON value
2. A problem with the entire document: the bytes are not UTF-8, or they are not JSON

### JSON document shape

At this stage we check that the document is a JSON object, and that each member has the structure the Zarr v3 spec requires.

We have confirmed that the object named `zarr.json` is valid JSON. Now we check that its structure follows the Zarr v3 spec's rules about the [structure of array metadata](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/core/index.html#array-metadata).

At this stage we need to ensure that:

- every **required** member is present
- every **required** and **optional** member has the correct shape

The correct shape varies per member. The Zarr v3 spec defines a [**generic metadata element type**](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/core/index.html#extension-definition) that is reused for data types, codecs and the other extension points. A value of that type is a **declaration**. A declaration is one of:

- a string
- a JSON object with a `"name"` member and optionally `"configuration"` and `"must_understand"` members

The `data_type` member must have this shape. The `codecs` member must be a non-empty JSON array of values that have this shape.

The spec does not define a shape for **extra** fields. The [relevant section of the spec](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/core/index.html#unknown) says to interpret them by the spec's section on extensions. [That section](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/core/index.html#must-understand) says that a reader must fail to open an array with an extra field it does not recognize. The exception is an extra field that is a JSON object with `"must_understand": false`. An extra field is not a problem with the document. It is a member that some readers can't use. So at this stage we don't check extra fields. We only record which of them a reader must understand.

!!! note
    At this stage we don't need to know **which** data type, chunk grid or codecs the document declares. We are only looking at **how** those members are declared. A later stage resolves the raw JSON to a specific data type, chunk grid and so on.

This procedure yields one of two values:

1. A JSON object that has the required shape
2. A list of localized problems, like "`/data_type`: invalid type", "`/codecs`: missing member" or "`/codecs/0`: invalid type". The last example refers to the first element of the `codecs` array using [JSON pointer syntax](https://www.rfc-editor.org/info/rfc6901/). Each problem is localized to a **position** in the document. That lets a user or a repair routine diagnose and fix it.

For a program that repairs broken `zarr.json` documents, the list of problems is a useful return value. It informs a repair procedure, if one is possible. But a program that decodes chunks of the array must accept only the JSON object that has the required shape. It then passes that object to the next stage of validation.

### Context-free consistency checks

At this stage we check that correlated members in the document are consistent.

Some members of the array metadata document are coupled in a way that can be checked at the structural level. There are two such members:

- `shape`, a JSON array of non-negative integers
- `dimension_names`, an optional JSON array of strings or `null`s

The length of `shape` must match the length of `dimension_names`, if that member is present.

This procedure yields one of two values:

1. A JSON object of the required shape with consistent `shape` and `dimension_names` members
2. A problem localized to the `dimension_names` member. Strictly speaking, we can't say which of the two members is wrong. But we treat `shape` as the reference for the number of axes in the array. So the problem goes on the member that disagrees with it. `shape` is required, and other members like `chunk_grid` depend on it. `dimension_names` is optional, and only names the axes. This metadata has to be repaired. There is no other way to handle it.

### Resolving and validating each declaration

At this stage we use a context: a set of definitions of data types, codecs and the other extension points. We check two things for each declaration:

1. It names a definition in the context.
2. Its configuration is valid for that definition.

We take the JSON given for these members:

- `data_type`
- each element of `codecs`
- `chunk_grid`
- `chunk_key_encoding`
- each element of `storage_transformers`

We attempt to **resolve** that JSON into a concrete data type, chunk grid and so on.

The previous stages had two things to work with:

- the `zarr.json` metadata document
- the rules defined in the Zarr v3 spec

This stage introduces a third: the context. We "resolve" a declaration into a data type or codec by finding the definition in the context that matches it.

The context maps string identifiers to definitions. Almost all[^1] data types, codecs and other declarations present such an identifier. What this stage yields is not context-free. It depends on which definitions are in the context.

For example, the string `"float64"` should resolve to the 64-bit floating point data type with the same name defined in the [Zarr v3 spec](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/data-types/index.html#core-data-types).

We say "should" because the Zarr v3 spec says only that all implementations SHOULD implement its data types. An implementation may lack `"float64"`. The spec does fix what the name means: it defines `float64` as the IEEE 754 double-precision floating point type. Someone could still write a Zarr implementation that gives the name `"float64"` to a boolean data type. It would not conform to the spec, but nothing in the document prevents it. The context holds the mapping from JSON identifier (a string) to definition.

For each declaration, we do two steps:

1. **Resolve** the name. We look up the name of the declaration in the context.
2. **Validate** the configuration. If we found a definition, we check that the configuration of the declaration is valid for it.

What if no definition in the context has the name? This is **not** a problem with the document. The document might be valid, and written by a program with a bigger context than ours. An unknown name tells us something about our context, not about the document. So we don't report it as a problem. We mark the declaration as **unknown** and skip the second step. The program that reads the document decides what to do with it. A program that only lists the arrays in a hierarchy might accept an unknown codec. A program that decodes chunks cannot, unless the codec says `"must_understand": false` (see the last section of this page). It can try again with a bigger context.

There is one exception. The spec has a [naming rule](https://github.com/zarr-developers/zarr-specs/blob/v3.1.0/docs/v3/core/index.rst#L1571-L1607) for registered names. A name that breaks that rule and is not a URI, such as `"MyCodec"`, is reported as a problem in every context.

If a definition has the name, we validate the configuration. Suppose the document had this `chunk_grid` member: `"chunk_grid": {"name": "regular", "configuration": "error"}`. Say we resolved the name `"regular"` to the [regular chunk grid](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/chunk-grids/regular-grid/index.html) defined in the core spec. Before we can interpret this chunk grid, we must check the structure of the `configuration` member. The spec requires `configuration` to be a JSON object with a `chunk_shape` member. `chunk_shape` must be a JSON array of integers. Our `"configuration": "error"` member has the wrong type. This is a problem localized to `/chunk_grid/configuration`.

Validating a configuration might require resolving more declarations. Consider this example:

```json
{
    "codecs": [
        {
            "name": "sharding_indexed",
            "configuration": {
                "chunk_shape": [10, 10],
                "codecs": ["not_a_codec"],
                "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]
            }
        }
    ]
}
```

The name `"sharding_indexed"` should resolve to the [codec with the same name](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/codecs/sharding-indexed/index.html). That codec's definition says its `codecs` member holds more codec declarations. These JSON array elements go through the same two steps, recursively. `"not_a_codec"` is not in the context. It is marked as unknown, not reported as a problem.

Repeating these steps for all declarations, recursively where needed, yields one of two values:

1. A Zarr metadata object where each declaration is either unknown, or resolved to a definition and valid for it
2. A list of localized validation problems

### Consistency checks between members

At this stage we check that the resolved metadata is consistent across the entire document.

Declarations interact in many ways. One invariant that cuts across many members is dimensionality: the number of array axes. The `chunk_grid` and `shape` members must agree on the dimensionality of the array. This snippet of a metadata document is invalid:

```json
{
    "shape": [1, 2, 3],
    "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [10]}}
}
```

The `shape` member describes an array with three axes. The `chunk_grid` member describes an array with one. `shape` is the reference here too, so the problem is localized to `/chunk_grid/configuration/chunk_shape`. Dimensionality shows up in codecs too: the `order` of a [`transpose`](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/codecs/transpose/index.html) codec must name each array axis exactly once.

The `fill_value` member is another example. The spec does not define a single shape for `fill_value`. Each data type defines which JSON values it accepts as a fill value. So `"fill_value": "hello"` might be valid for a string data type, but it is a problem for `"float64"`. We can only check `fill_value` after we have resolved `data_type`.

The `codecs` member has the most interactions of all, because a list of codecs is a **pipeline**. [The spec](https://github.com/zarr-developers/zarr-specs/blob/v3.1.0/docs/v3/core/index.rst#L931-L1024) divides codecs into three kinds:

- array → array codecs, like `transpose`, which take an array and return an array
- array → bytes codecs, like `bytes`, which take an array and return bytes
- bytes → bytes codecs, like `gzip`, which take bytes and return bytes

A valid pipeline has, in order:

1. zero or more array → array codecs,
2. exactly one array → bytes codec,
3. zero or more bytes → bytes codecs.

The reader checks whether the codec kinds it recognizes can fit this order.

Each codec in the pipeline is also handed a value produced by everything that came before it. The first codec is handed a chunk with the data type of the array and the shape of the chunk grid's chunks. An array → array codec may change that shape or data type before handing it on. Some codecs have rules about what they are handed. For example:

- The [`bytes`](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/codecs/bytes/index.html#configuration-parameters) codec requires an `endian` member in its configuration when byte order applies to the data type it is handed. Byte order applies to a number that takes more than one byte. `{"name": "bytes"}` is valid for a `uint8` array, but a problem for a `float64` array.
- The [`sharding_indexed`](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/codecs/sharding-indexed/index.html#configuration-parameters) codec requires that its inner `chunk_shape` evenly divides the shape of the chunk it is handed. That chunk is the outer chunk, or shard.

To check these rules, we walk the pipeline in order, tracking the chunk that each codec is handed. For codecs that hold pipelines of their own, like `sharding_indexed`, we walk those inner pipelines too.

Some checks require a recognized declaration. For example, the array's data type determines which fill values are valid, and the data type passed to the `bytes` codec determines whether it requires an `endian`.

A codec is unknown when the current context has no definition for it. If the pipeline contains no recognized array → bytes codec, the reader checks whether an unknown codec could fill that role. For a valid pipeline, every recognized codec before that candidate must take and return an array, and every recognized codec after it must take and return bytes. An unknown codec followed by `gzip` passes this ordering check. Putting `gzip` first is a problem: `gzip` needs bytes as input, so the array → bytes codec would have to come before it, and an unknown codec after it cannot fill that role. Opening the array still requires a context that recognizes any required codec.

This procedure yields one of two values:

1. A Zarr metadata object where every known declaration is valid on its own and consistent with every other known declaration. If no declaration is unknown, this is the metadata that a program can use to decode chunks. If some declaration is unknown, the program needs a context that knows it before it can decode chunks. The next section describes the exception, a declaration with `"must_understand": false`.
2. A list of localized consistency problems, such as "`/chunk_grid/configuration/chunk_shape`: expected one chunk length per dimension of `shape`".

## How `zarr-metadata` implements these stages

The readers in `zarr-metadata` take a parsed JSON value, not bytes. The JSON stage happens before a reader is called. A model's `from_key_value` does that stage with Python's `json.loads`. `json.loads` accepts more than the JSON stage above describes:

- bytes encoded as UTF-16 or UTF-32,
- the bare tokens `NaN`, `Infinity` and `-Infinity` (see [Non-finite numbers](validation-rules.md#non-finite-numbers)).

`zarr-metadata` does not run each later stage as a separate function. A single read of the parsed document runs them.

- Each member is checked on its own, and each declaration is resolved and validated on its own. A problem in one does not hide a problem in another.
- The checks that compare one member with another run only on a document with the right shape. These are the context-free checks and the checks between members above.
- A document with a missing member, or a member of the wrong type, reports that first. It reports the problems between its members once that is fixed.

[Checks across the document](validation-rules.md#checks-across-the-document) states the rule in full.

For Zarr v3 the context is a [`ZarrV3Context`](api/v3/definition.md) object. It has one slot for each kind of declaration (`data_types`, `codecs`, `chunk_grids`, ...). Every reader takes a `context` argument. The package provides three contexts:

- `CORE_AND_EXTENSIONS_CONTEXT` is the default. It holds the data types, codecs, chunk grids and other definitions of the Zarr v3 spec. It also holds the definitions from [zarr-extensions](https://github.com/zarr-developers/zarr-extensions/) that this package defines. It does not hold every extension registered there.
- `CORE_CONTEXT` holds the definitions from the Zarr v3 spec. It also holds the `consolidated_metadata` extra field of a group, which the v3.1.0 spec does not define. Text merged into the core spec after v3.1.0 defines it (see [Consolidated metadata](consolidated-metadata.md)).
- `ZARR_PYTHON_CONTEXT` adds the data types that zarr-python writes but no specification registers.

`read_array_metadata_v3` reads a JSON document and returns a reading. `reading.problems` is a tuple of the problems. `reading.metadata` is the validated model, or `None` if there are problems. Each problem has:

- a `loc`, its position in the document as a tuple,
- a `kind`, like `missing_key` or `invalid_value`,
- a human-readable `message`.

```python test="true" session="parsing-validation"
from zarr_metadata.model import read_array_metadata_v3

raw = {
    "zarr_format": 3,
    "node_type": "array",
    "shape": [1, 2, 3],
    "data_type": "float64",
    "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [10]}},
    "chunk_key_encoding": {"name": "default"},
    "fill_value": "hello",
    "codecs": [{"name": "bytes"}],
}

reading = read_array_metadata_v3(raw)
for problem in reading.problems:
    print(problem.loc, problem.kind)
# ('chunk_grid', 'configuration', 'chunk_shape') invalid_value
# ('fill_value',) invalid_value
# ('codecs', 0, 'configuration') missing_key
```

If you only want the model, `ZarrV3ArrayMetadata.from_json(raw)` returns it, or raises `MetadataValidationError` with every problem in `.problems`.

To read one declaration on its own, such as a codec, use `resolve` from `zarr_metadata.definition`. It takes the declaration, the kind of declaration, and the context. It returns the declaration as read and its problems:

```python test="true" session="parsing-validation"
from zarr_metadata.definition import resolve
from zarr_metadata.v3.definition import CORE_AND_EXTENSIONS_CONTEXT, CodecDefinition

declaration, problems = resolve(
    {"name": "gzip", "configuration": {"level": 12}}, CodecDefinition, CORE_AND_EXTENSIONS_CONTEXT
)
for problem in problems:
    print(problem.loc, problem.kind)
# ('configuration', 'level') invalid_value
```

A declaration with an unknown name is called **unclaimed**, because no definition in the context claims that name. It is not reported as a problem. It is read as an `UnclaimedDeclaration`, and the checks that depend on it are skipped. So an empty `reading.problems` does not mean that every declaration is known. A program that decodes chunks should also check that no declaration it must understand is unclaimed. A model's `unclaimed_declarations` lists each one, at any depth, by its location. It leaves out a codec, a storage transformer or an extra field that says `"must_understand": false`, with everything in it, because a reader may ignore it. An empty `unclaimed_declarations` does not guarantee that a reader can decode the chunks. A reader that ignores a codec decodes with the remaining codecs, and those may not form a valid pipeline.

`read_openable_node_metadata_v3` checks the metadata a reader plans to use. It reports the problems that `read_node_metadata_v3` reports. It adds an `unclaimed_declaration` problem for each unclaimed declaration that a reader must understand. It adds another for each unclaimed declaration at or inside a codec or storage transformer that says `"must_understand": false`. The `ctx` of that second problem has `optional_at`, the locations of the declarations the caller could leave out. An extra field that says `"must_understand": false` is skipped with everything in it.

A caller that leaves an optional declaration out passes the revised document to the same reader, which checks it in full. For example, a document without its only possible array → bytes codec has an invalid pipeline. The reader checks only the metadata, in the given context. It cannot tell whether a program can decode the stored chunks.

```python test="true" session="parsing-validation"
from zarr_metadata.model import read_openable_node_metadata_v3

openable = read_openable_node_metadata_v3(
    {
        "zarr_format": 3,
        "node_type": "array",
        "shape": [4],
        "data_type": "uint8",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
        "chunk_key_encoding": {"name": "default"},
        "fill_value": 0,
        "codecs": [{"name": "bytes"}, {"name": "my_codec"}],
        "my_member": {"name": "my_member"},
        "ignorable": {"must_understand": False},
    }
)
for problem in openable.problems:
    print(problem.loc, problem.kind)
# ('codecs', 1) unclaimed_declaration
# ('my_member',) unclaimed_declaration
```

To make an unknown data type or codec known, add its definition to the context's slot and read the document again:

```python test="true" session="parsing-validation"
from zarr_metadata.definition import EmptyConfiguration
from zarr_metadata.v3.definition import CORE_AND_EXTENSIONS_CONTEXT, BytesBytesCodecDefinition, ZarrV3Context

# The definition of the codec that was unknown: here, a codec named
# `acme.codec` that takes no configuration.
MY_CODEC = BytesBytesCodecDefinition(
    name="acme.codec", configuration=EmptyConfiguration, size="dynamic"
)
context = CORE_AND_EXTENSIONS_CONTEXT.union(ZarrV3Context(codecs=[MY_CODEC]))
reading = read_array_metadata_v3(raw, context=context)
```

`union` keeps every definition the context has. It raises `ContextConflictError` if `MY_CODEC` has a name the context already holds with another definition.

To replace a definition on purpose, use `copy`. It replaces whole each slot it is given and keeps the others. A slot can be given as a mapping from each definition's name to the definition. So `CORE_AND_EXTENSIONS_CONTEXT.copy(update={"codecs": {**CORE_AND_EXTENSIONS_CONTEXT.codecs, "gzip": MY_GZIP}})` replaces the gzip definition with your own. Passing `copy(update={"codecs": [MY_CODEC]})` instead would leave `MY_CODEC` as the only codec.

A data type's definition also says what its fill value may be:

- `fill_value` is the fill value's JSON shape, as a type annotation.
- `fill_value_rules` is a function of the configuration, the nested declarations and the fill value. It yields each problem the shape cannot express.

For example, `Base64Bytes` is a string, so an annotation accepts any string. The rule `base64_fill_value_rules` rejects one that is not base64. A rule of your own can yield from it, then check what depends on the configuration:

```python test="true" session="parsing-validation"
import base64

from typing_extensions import TypedDict

from zarr_metadata.definition import fill_value_problems
from zarr_metadata.problems import ValidationProblem
from zarr_metadata.v3.data_type.bytes import Base64Bytes, base64_fill_value_rules
from zarr_metadata.v3.definition import DataTypeDefinition


class PackedConfiguration(TypedDict, closed=True):
    length_bytes: int


def packed_fill_value_rules(configuration, nested, value):
    # The fill value is base64, of at most `length_bytes` bytes.
    problems = list(base64_fill_value_rules(configuration, nested, value))
    yield from problems
    if not problems and len(base64.b64decode(value)) > configuration["length_bytes"]:
        yield ValidationProblem((), "expected fewer bytes than the type holds", "invalid_value")


PACKED = DataTypeDefinition(
    name="acme.packed",
    configuration=PackedConfiguration,
    fill_value=Base64Bytes,
    fill_value_rules=packed_fill_value_rules,
)
context = CORE_AND_EXTENSIONS_CONTEXT.union(ZarrV3Context(data_types=[PACKED]))
data_type, _ = resolve(
    {"name": "acme.packed", "configuration": {"length_bytes": 2}}, DataTypeDefinition, context
)
for fill_value in ("YWI=", "not base64!", "YWJj"):
    print(fill_value, [problem.message for problem in fill_value_problems(data_type, fill_value)])
# YWI= []
# not base64! ['expected standard-alphabet base64, got "not base64!"']
# YWJj ['expected fewer bytes than the type holds']
```

A reader of a document in this context checks its fill value with these rules. A pydantic field does too. A JSON Schema written for the context does not contain the rules, so it accepts any string here.

[^1]: The one exception is the [`r*` data type](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/core/index.html#data-types). It is identified by a templated string with no `configuration` object. The identifier and the configuration share one JSON value. This library normalizes `r*` into the same form as every other declaration. The declaration `"r16"` keeps its name. The `r*` definition reads it with the configuration `{"bits": 16}`.
