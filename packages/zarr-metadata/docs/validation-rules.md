# What the readers check

The readers and model constructors enforce the declared document
structure. They also check a small set of consistency rules that need no
context. For example:

- fixed format literals
  ([`zarr_format`](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/core/index.html#zarr-format)
  and
  [`node_type`](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/core/index.html#node-type)),
- non-negative
  [dimensions](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/core/index.html#array-metadata-shape),
- one
  [`dimension_names`](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/core/index.html#dimension-names)
  element per array dimension.

## Extension points

In a v3 document, the readers also check each
[extension point](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/core/index.html#extension-points):

- the data type,
- the chunk grid,
- the chunk key encoding,
- each codec,
- each storage transformer.

The definition that claims a name in the context checks the declaration
at that extension point. The context is `CORE_AND_EXTENSIONS_CONTEXT`
unless you pass a `context`.

- If the definition rejects a configuration, the reader rejects it too.
- A configuration member the definition does not declare is reported as
  `unknown_key`.
- If no definition claims a name, the reader checks only the declaration's
  envelope:
    - its `name`,
    - its `must_understand`,
    - that its `configuration` is an object,
    - that it has no other member.

    Of the configuration it checks only that each value has a JSON type
    and is nested no deeper than the limit below. The consumer decides
    whether to support the extension.

The [Context](context.md) page shows this with an example.

## Checks across the document

Some checks relate one part of a document to another. In a v3 document:

- The
  [chunk grid](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/core/index.html#chunk-grids)
  is checked against the shape. The grid's definition does this check.
- The
  [fill value](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/core/index.html#fill-value)
  is checked against the data type the document names. The data type's
  definition does this check.
- The codecs are checked as a
  [pipeline](https://github.com/zarr-developers/zarr-specs/blob/v3.1.0/docs/v3/core/index.rst#L931-L1024).
  In order, each codec's definition checks the codec against the chunk it
  receives. This includes a
  [shard's](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/codecs/sharding-indexed/index.html#configuration-parameters)
  inner codecs and index codecs.
- `dimension_names` has one name for each dimension of the shape.

In a v2 document:

- `chunks` has one length for each dimension of the
  [`shape`](https://zarr-specs.readthedocs.io/en/latest/v2/v2.0.html#metadata).
- The
  [fill value](https://zarr-specs.readthedocs.io/en/latest/v2/v2.0.html#fill-value-encoding)
  is checked against the `dtype` the document names. The dtype's
  definition does this check.

An array or group document is read in two steps, in v2 and in v3. First
each member is checked against the type the document's TypedDict gives
it. Then the members are read. The context reads each member that holds
a declaration. After that, each member that depends on another member is
checked against that member, with the checks listed above.

The checks between members run only on a document in which:

- Each key is a string.
- Each member the document's TypedDict requires is present.
- Each member the TypedDict declares has the type the TypedDict gives it.
  A v2 array document is read with its attributes under `attributes`, so
  `attributes` is one of these members. A `.zattrs` that is not an object
  of JSON values stops the checks on its `.zarray`.
- Where the TypedDict asks for a declaration, the member holds a
  declaration. Every value in the declaration has a JSON type and is
  nested no deeper than the limit below.
    - In v3, a data type, chunk grid, chunk key encoding, codec or
      storage transformer is a string, or an object with a string `name`.
      If the object writes a `configuration`, that is an object too.
    - In v2, a `dtype` is a string other than `struct`, or an array. A
      `compressor` or an entry of `filters` is an object with a string
      `id`.

For any other document the reader reports what is wrong with each member
and each declaration on its own. It does not compare them. The codecs of
a v3 document are not read as a pipeline, and their order is not checked.
Fixing those problems can then show a problem between two members.

A problem inside a declaration does not stop these checks. Four
examples:

- a `level` out of range,
- a member the configuration does not declare,
- a `must_understand` that is not a boolean,
- an entry of a v2 structured `dtype` that is not a field record.

A problem in a member the TypedDict does not declare does not stop them
either. The declaration is compared as the context read it. A declaration
the context refused says nothing about the members it is compared with.

The problems of a document come in one order. Neither spec gives an
order for the problems of a document, so this order is a choice of the
package. The order in which the document writes its keys decides only
the order of the problems at keys the TypedDict does not declare.

1. A key that is not a string. In a document that takes no other members
   (a v2 group), also each key the TypedDict does not declare. The
   problems of this step come in the order the document writes the keys.
2. The type of each member, in the order the TypedDict declares the
   members. A missing member is reported in its place. Where a member
   holds a declaration or a list of declarations, this step checks the
   member up to the declaration: that a list of declarations is a list
   or, in v2, `null`, and that a v2 `compressor` is an object or `null`.
3. In a document that takes other members (an array, a v3 group), each
   member the TypedDict does not declare, in the order the document
   writes them.
4. The declarations each member holds, in the order the TypedDict
   declares the members. These problems include a value that should be a
   declaration and is not one: a `data_type`, a `dtype` or an entry of
   `codecs` that is a number, or a `compressor` with no `id`.
5. Each check between members, in the order the list above gives the
   checks of the format.

A v2 node that is read from its files has one problem that comes before
these: an `attributes` key inside `.zarray` or `.zgroup`.

The readers do no arithmetic on element values. For example, they do not
check whether a fill value survives a `cast_value` round trip.

## Non-finite numbers

The package checks that a float is finite only in a fill value and in a
codec scalar written like one. A bound on a member also excludes `NaN`
and the infinity on the bounded side.
Everywhere else a float may be NaN or an infinity. Neither spec allows
such a number. So the package can accept, and write, a document that a
strict JSON parser rejects.

- **What the specs say.** The v3 spec defines a metadata document with
  [the types of RFC 8259](https://github.com/zarr-developers/zarr-specs/blob/v3.1.0/docs/v3/core/index.rst?plain=1#L450-L457),
  and the v2 spec says the metadata
  [is encoded using JSON](https://zarr-specs.readthedocs.io/en/latest/v2/v2.0.html#metadata).
  RFC 8259
  [does not permit](https://datatracker.ietf.org/doc/html/rfc8259#section-6)
  `NaN` or an infinity as a number. So text that holds the bare token
  `NaN`, `Infinity` or `-Infinity` is not JSON, and a strict JSON parser
  rejects the whole document.
- **Why such documents exist.** Python's `json` module reads and writes
  the three tokens unless it is told not to. zarr-python writes metadata
  with it. Of the zarr-python 3 releases, only 3.1.0 turns the tokens
  off for every document. The others store an attribute that is NaN as
  the bare token, in some documents or in all.
- **What the package accepts.** The readers take values that a JSON
  parser has already produced. They see a float, not text. They accept a
  float that is not finite in:
    - `attributes`,
    - a member the document's type does not declare,
    - the configuration and the fill value of a declaration that nothing
      in the context claims,
    - a member typed `float` or `JSONValue`.

    A bound on a `float` member excludes `NaN`, and the infinity on the
    bounded side. `check` from `zarr_metadata.typed_json` does the same.

- **Where the floats come from.** `from_key_value` parses bytes with
  `json.loads` and its defaults. That reads the three tokens. It also
  reads a number too large for a float, such as `1e999`, as an infinity,
  although that text is JSON.
- **What the package writes.** `to_key_value` writes each of those floats
  back as the bare token, unless the writer's `allow_nan` setting is off.
  Then it raises `ValueError` and writes nothing.
- **How to refuse them.** Parse the text yourself and give the value to
  a reader or to `from_json`. With `json.loads`, pass a `parse_constant`
  that raises, to refuse the tokens. Pass a `parse_float` that raises
  for a number such as `1e999`. `from_key_value` has no setting for this.

A fill value is a separate matter. The fill value of a float data type
may be NaN or an infinity. Both specs give that value a spelling
that is JSON: the strings `"NaN"`, `"Infinity"` and `"-Infinity"`
([v2](https://zarr-specs.readthedocs.io/en/latest/v2/v2.0.html#fill-value-encoding),
[v3](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/data-types/index.html#permitted-fill-values)).

- The readers accept those strings.
- They report a float that is NaN or an infinity as a problem. It does
  not matter whether the text held a bare token or a number such as
  `1e999`, which `json.loads` reads as an infinity.
- They accept a finite number that is too large for the data type, such
  as `1e39` for `float32`, and an integer of any size. The v3 spec says a
  number is "rounded to the nearest representable value". The v2 spec
  does not say, and there the package accepts the same by its own choice.

These rules cover:

- a float fill value,
- each component of a complex fill value,
- a float field of a struct's fill value,
- a codec scalar written like a fill value, such as `scale_offset`'s
  `scale` and `offset`.

Each data type's definition makes this check, so an extension data type
decides for its own fill value. The [repair readers](repair.md) replace
such a float with the string in a v2 fill value, and in the fill value of
an array in a v3 group's consolidated metadata. They do not change a
codec scalar.

## Rules that stored documents break, and choices the package makes

Some of these rules are the spec's, and writers have broken them. Others
are the package's own choice. Each rule below says which.

**A reader walks at most 256 levels of nesting.**

- This limit is the package's own choice. Neither spec limits nesting.
- A value nested deeper is an `invalid_value` problem at the first
  level past the limit.
- A value that has the wrong type nearer the root is reported for its
  type. A list inside a `shape`, or a list where a v3 declaration
  belongs, is an `invalid_type` problem at the member or its element.
  The depth of the list does not change that problem.
- A v2 `dtype`, a v2 `compressor` object and each entry of v2 `filters`
  are checked as JSON before anything else, so nesting inside one is
  always the `invalid_value`.
- Measured on Python 3.11 and 3.14, reading a document at the limit uses
  up to two stack frames per level, about 515 in all. `copy.deepcopy` of
  a model uses up to three per level on Python 3.11, about 770 in all,
  and two on Python 3.14.
- So reading a document at the limit uses about half of the interpreter's
  default recursion limit, and copying one on Python 3.11 about three
  quarters. The rest is left for the caller.

**`consolidated_metadata: null` is a problem.**

- This rule is the spec's. Text merged into the core spec after v3.1.0
  [requires an object](https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L802-L816)
  on a group: "If present, its value MUST be a JSON object". `CORE_CONTEXT`
  holds the definition that reads the member. It accepts only an object.
- zarr-python 3.0.0 through 3.1.3 wrote it.
- The [repair readers](repair.md) remove the member before reading.

**An extension name must follow the spec's
[naming rule](https://github.com/zarr-developers/zarr-specs/blob/v3.1.0/docs/v3/core/index.rst#L1571-L1607)**,
`^[a-z][a-z0-9-_.]+$`, or be a URI.

- This rule is the spec's. Earlier versions of the spec required URIs,
  and it says URI names "are still permitted".
- Any other name is rejected before any definition is consulted.
- So `""` and `"foo/bar"` are problems, not unknown extensions.
- What counts as a URI is the package's own choice: a scheme, a colon,
  and one or more URI characters. So the package accepts `"foo:bar"`,
  which the spec lists as an invalid name.
- The type of a name, `ZarrV3ExtensionName`, carries the rule as a
  `Pattern`. The readers, `check`, the JSON Schemas and pydantic all
  read the rule from that type.

**A codec or a storage transformer may say `must_understand: false`.
A data type, a chunk grid and a chunk key encoding may not.**

- This rule is the spec's. The
  [core spec](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/core/index.html#must-understand)
  says "An extension object MAY explicitly set `must_understand=False`
  if implementations can ignore its presence". It also says this "is not
  supported for the following extension points: data type, chunk grid,
  and chunk key encoding". The spec does not say how a reader that
  understands the declaration reads it, or how a writer writes it back.
  The remaining points are the package's choices.
- A codec or a storage transformer is read the same way with or without
  `must_understand: false`. If a definition in the context claims its
  name, its configuration is checked and its problems are reported. A
  codec the context claims is read as part of the `codecs` list, and the
  checks across the list apply to it.
- The `must_understand` attribute of such a declaration is `False`.
  `unclaimed_declarations` leaves out an unclaimed declaration with
  `must_understand: false`. It also leaves out every declaration inside
  a declaration with `must_understand: false`.
- Every spelling of the declaration keeps the member, including the one
  `canonicalize` writes. A reader that does not understand the
  declaration may ignore it only when the member is present. Two
  declarations that differ only in this member are not equal. A Zarr v3.0
  reader does not accept the member in `codecs`.
- The package does not check that a reader can safely ignore the
  declaration. The writer of the document is responsible for that.
- `read_openable_node_metadata_v3` checks the document it is given. It
  reports an unclaimed declaration at or inside a codec or storage
  transformer with `must_understand: false`. The caller has to supply a
  definition for it or leave the optional declaration out. To check a
  document with a declaration left out, read the revised document. That
  reading checks its structure, its codec order and its required
  declarations again.
- A reader may also skip an unknown extra field that says
  `must_understand: false`.
- The types say the same. A codec or a storage transformer written as
  an object is a `ZarrV3NamedConfigJSON`, whose `must_understand` is a
  boolean. A data type, a chunk grid or a chunk key encoding is a
  `ZarrV3MandatoryNamedConfigJSON`, whose `must_understand` is only
  `true`. The readers check the envelope of a declaration against the
  type of its kind.

**A v3 `regular` chunk grid's chunk lengths must be at least 1**, even
along a dimension of length 0. A v2 `chunks` length may be 0.

- The package is stricter than the v3.1.0 spec here. The v3.1.0
  [core spec](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/core/index.html#concepts-and-terminology)
  says only: "The chunk shape elements are non-zero when the
  corresponding dimensions of the arrays have non-zero length." It does
  not forbid a chunk length of 0 along a dimension of length 0. So the
  package refuses a document that v3.1.0 does not forbid.
- The latest
  [regular grid spec](https://zarr-specs.readthedocs.io/en/latest/v3/chunk-grids/regular-grid/index.html#description)
  says "Chunk sizes must be greater than zero".
  [zarr-specs#379](https://github.com/zarr-developers/zarr-specs/pull/379)
  added that sentence after v3.1.0. The package follows it.
- zarr-python 3.0 and 3.1 wrote a chunk length of 0 for an empty
  dimension.

**A v2 datetime or timedelta dtype must have a unit**, as in `<M8[ns]`.

- This rule is the spec's. The
  [v2 spec](https://zarr-specs.readthedocs.io/en/latest/v2/v2.0.html#data-type-encoding)
  says these dtypes "MUST also include the units within square brackets".
- zarr-python 3 releases through 3.4.2 write `<M8` or `<m8` for a NumPy
  `datetime64` or `timedelta64` with no unit. The package refuses those
  dtypes. It accepts `<M8[generic]` and `<m8[generic]`.
- A codec's dtype parameter may leave out the unit. An example is the
  `dtype` of a `delta` filter. Numcodecs writes it that way and runs it.

**A v2 codec's dtype parameter is checked against the core v2 data
types**, in every context the array is read in.

- This rule is the package's own choice. The v2 spec requires only an
  `id` in a codec's configuration.
- Numcodecs reads the parameter with NumPy.
- So a context that widens a data type does not widen what a codec's dtype
  parameter may be. For example, a context that reads `<f16` as a dtype
  still refuses it as a codec's dtype parameter.
