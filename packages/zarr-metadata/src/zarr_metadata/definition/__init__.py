"""Definitions, contexts and the reading of declarations, for both Zarr formats.

A declaration is the JSON value at an extension point of a Zarr document. In Zarr v3
the extension points are the codec, data type, chunk grid, chunk key encoding and
storage transformer. In Zarr v2 they are the dtype and the numcodecs codec. A
declaration has a name, and a configuration whose JSON the extension defines.

A definition reads and checks the declarations of one name. It is a value, not a
class to subclass. `Definition` describes its attributes: the `name`, the
`configuration` TypedDict, the `rules` and the `canonical` spelling.

A context files each definition under a kind. The kind is the type of the
definition, except for a v3 codec. The kind of a v3 codec is `CodecDefinition`,
whichever of its three concrete subclasses built the definition. The v3 kinds are in
`zarr_metadata.v3.definition`. The v2 kinds are in `zarr_metadata.v2.definition`.
This module holds what both formats share:

- `Definition` and `WithFillValue`, the classes the kinds derive from.
- `Context`, the protocol of a context.
- `resolve`, which reads one declaration in a context.
- `AcceptedDeclaration`, `UnclaimedDeclaration` and `RefusedDeclaration`, the three
  types a declaration is read as. `ResolvedDeclaration` is their union, for use with
  `match`.
- `configuration_of`, `canonical_of` and `with_problems`, which take a declaration a
  context read.
- `fill_value_problems`, `canonical_fill_value`, `default_fill_value` and
  `named_fill_value`, which take a data type declaration a context read.
- `ContextConflictError`, `Conflict` and `ClaimKey`, which describe a name filed with
  two different definitions.

**Reading JSON.** There are three steps. Each feeds the next, and each can be used
on its own by a caller that has only JSON:

1. `check(value, SomeTypedDict)`, from `zarr_metadata.typed_json`, type-checks JSON
   against a TypedDict and needs nothing else. It returns a value of the TypedDict
   or None, and every problem with its location. The value contains only what the
   TypedDict admits. A member typed with a declaration alias is checked as
   declaration JSON.
2. `definition.read_configuration(configuration)` reads one configuration. It
   type-checks the configuration, checks the envelope of each nested declaration,
   and then runs the rules. For example: `GZIP_CODEC.read_configuration({"level": 12})`.
3. `resolve(declaration, CodecDefinition, CORE_AND_EXTENSIONS_CONTEXT)` reads a whole
   declaration in a context. It checks the envelope, maps the name to a definition,
   checks the configuration, and reads each nested declaration the same way. It
   returns the declaration as read, and every problem.

`resolve` returns one of three types:

- `AcceptedDeclaration`: the definition that claims the name read the declaration.
  It holds the configuration the definition checked and allowed.
- `UnclaimedDeclaration`: nothing in the context claims the name. The envelope is
  checked and the configuration is not. A configuration value that JSON has no type
  for, such as a Python set, or one nested past the depth limit, still refuses the
  declaration.
- `RefusedDeclaration`: the declaration was rejected, and its problems say why.

Each type has the declaration's `json`, its `name`, the kind it was read as
(`read_as`), the `definition` that claims its name (None when nothing claims it) and
its `nested` declarations as the context read them. `AcceptedDeclaration` and
`UnclaimedDeclaration` are the two types a model can hold. They also have a
`configuration` and a `to_json()`, which returns the declaration as a document
writes it. Two of them are equal when they read the same, however each was spelled.

A whole v3 array document is read by `read_array_metadata_v3`, in
`zarr_metadata.model`. Its reading returns each declaration with its location in the
document.

**Problems.** A problem is a value, not an exception: `ValidationProblem(loc,
message, kind)`. `kind` is one of `invalid_type`, `invalid_value`, `missing_key`,
`unknown_key`, `invalid_json` and `unclaimed_declaration`. Only
`read_openable_node_metadata_v3` reports `unclaimed_declaration`. A problem stores
the content of its message as data. `input` is the value found at `loc`. `ctx` is
what was expected, when that is more than a type: the bounds `{"ge": 0, "le": 9}`,
or the values of a closed set. For an `unclaimed_declaration` problem it can hold
`optional_at`, the locations the caller could omit.

A declaration is valid only when it has no problems at all. These problems are
reported and do not refuse the declaration:

- A configuration member its TypedDict does not declare. The configuration is
  checked without that member, whose value must still be JSON. A consumer that
  tolerates such members can filter problems by kind and use the declaration.
- An extra envelope member, or a `must_understand` that is not a boolean. The
  declaration's `json` keeps the envelope as written. `to_json()` and `==` leave
  that member out.
- A `must_understand` of `false` on a v3 data type, chunk grid or chunk key encoding.
  The v3 spec does not support it there. On a codec or a storage transformer it is
  not a problem, and `to_json()` and `==` keep it.

**Writing an extension.** Write a TypedDict that declares the configuration's JSON,
a function for the rules a type cannot express, and a definition. Then build a
context that contains the definition. The second example below does this.

The TypedDict follows these rules:

- It is a `typing_extensions.TypedDict`. `closed` and `extra_items` come from
  PEP 728, and `typing.TypedDict` does not accept them on the Python versions this
  package supports.
- It is interpreted as the typing spec defines a TypedDict. `total`, `Required`,
  `NotRequired`, `closed` and `extra_items` mean what they mean to a type checker,
  whether or not its module postpones annotations.
- It declares how members it does not declare are handled. With `closed=True`, such
  a member is a problem. With `extra_items=`, such a member must hold that type.
  With `closed=False`, anything is allowed. A definition rejects a TypedDict that
  declares none of these, because it would accept a misspelled member silently.
- Its members are JSON shapes: `int`, `float`, `bool`, `str`, `None`, `JSONValue`, a
  `Literal`, `tuple[T, ...]` and `tuple[T1, T2]`, a union, a TypedDict,
  `Mapping[str, V]`, a `NewType` and a type alias.
- A number's type may carry bounds, written with annotated-types: `Gt`, `Ge`, `Lt`,
  `Le` and `Interval`, at most one from each side, at any depth. For example, a gzip
  `level` is `Annotated[int, Interval(ge=0, le=9)]`, and
  `tuple[Annotated[int, Ge(1)], ...]` bounds each element.
- An integer's type may carry one step, `MultipleOf`.
- An array's or a string's type may bound its length with `MinLen`, `MaxLen` and
  `Len`. `Annotated[tuple[int, ...], MinLen(1)]` is never empty.
- A string's type may carry a regular expression that the string must match, written
  with `Pattern` from `zarr_metadata.typed_json`.
- `Annotated` may also carry a note, as a string or a `Doc`. Any other metadata,
  such as a `Predicate`, is rejected when the definition is built. The checker would
  not enforce it.

A value out of bounds is an `invalid_value` problem. Its message says what the type
admits ("expected an integer >= 1, got 0"), and its `ctx` holds the bounds. The
checker does not check that a number is finite. In a member typed `float` it accepts
the Python floats `nan`, `inf` and `-inf`, which are not JSON (RFC 8259, section 6).
A bound excludes `nan` and the infinity on the bounded side, and admits the infinity
on the other. A rule that converts a `float` to an integer must check it first.

The rules function follows these rules:

- It receives the configuration and its nested declarations as the context read
  them. The nested declarations are a `Nested` mapping keyed by location, the same
  one `AcceptedDeclaration.nested` holds. A struct's rules use it to read the types
  of its struct fields. `read_configuration` reads in no context and passes no
  nested declarations.
- It runs only on a configuration within its bounds, and can rely on them. Until
  every value is within its bounds, the problems the rules would find are not
  reported.
- It reports the location of each problem. The value at that location becomes the
  problem's `input`.
- Its messages should show a value as JSON, with `zarr_metadata.problems.shown`:
  `null`, `[1, 2]`, `"C"`.

Define each function at module top level. A model holds its context. The model can
be pickled only if every definition in that context can. It compares equal after
loading only if each definition that reads a name in its document does. A lambda or
a closure cannot be pickled. A `functools.partial` can be pickled but does not
compare equal to its loaded copy.

**Fill values.** A data type definition also declares its fill value, with the
attributes of `WithFillValue`:

- `fill_value` is an annotation the checker reads for the JSON shape of a fill
  value, such as `Int8FillValue`, whose type carries the range. A data type that
  does not declare it accepts any JSON.
- `fill_value_rules` yields the spec violations in a fill value of that shape that
  the type cannot express, such as a hex string of the wrong width. It receives the
  configuration, the nested declarations and the typed fill value. A struct uses
  them to check the fill value of each struct field against the type of that field.
- `fill_value_canonical` returns the canonical spelling of a fill value the rules
  allow. `"NaN"` and `"0x7fc00000"` are the same `float32`. A data type that does
  not declare it keeps each value as written.
- `fill_value_default` returns the fill value of an array whose document is built
  without one, or `UNSET` when the type has none. A data type that does not declare
  it has none. `ConstantFillValue(0)` is a default that does not depend on the
  configuration.
- `fill_value_named` writes each non-finite number in a fill value as the type
  writes it, such as a float's NaN as the string `"NaN"`. It returns `UNSET` when
  the fill value holds no such number. A data type that does not declare it returns
  `UNSET`. A type that gives these numbers a spelling refuses the number itself (a
  Python `nan` or `inf`) in its rules.

`fill_value_problems`, `canonical_fill_value`, `default_fill_value` and
`named_fill_value` call these functions for a data type declaration a context read.
The `non_finite_fill_value` repair uses `named_fill_value` and changes only the
non-finite numbers. A data type in the repair's context decides what the repair
writes.

**The simplest spelling.** A declaration without problems has a simplest equivalent
spelling, and declarations are compared by it. `canonical_of` returns it. Each
nested declaration is written in its own simplest spelling. Then the definition's
`canonical` is applied. For example, blosc drops a `typesize` that `noshuffle`
ignores, and a rectilinear grid run-length encodes its chunk shapes. A v3 codec that
receives an array can declare a simpler spelling still for the chunk it receives,
with `chunk_canonical`. An array model compares its codecs in that spelling (see
`zarr_metadata.v3.definition`). The envelope uses the shortest form every reader
accepts, which `AcceptedDeclaration.to_json` describes. Raw bits write their size
back into the name, in decimal: `r008` becomes `r8`. A declaration with any problem,
including an undeclared member, has no simplest spelling, because a simpler spelling
would erase what its author wrote. The result of `canonical` is checked again. An
invalid result raises `ValueError`, which indicates a bug in the definition.

**Contexts as values.** A context reads documents of one Zarr format.
`ZarrV3Context`, in `zarr_metadata.v3.definition`, and `ZarrV2Context`, in
`zarr_metadata.v2.definition`, are the contexts of each format. They are separate
classes. `Context` is the protocol both implement: the `zarr_format` a context
reads, and `claimant`, which says which definition of a kind claims a name. `resolve`
reads a declaration in any object that provides these two. The document readers and
the models take only a `ZarrV3Context` or a `ZarrV2Context`, and raise `TypeError`
for any other object.

A context has one slot for each kind of declaration its format has. A slot is named
like the document member that holds such declarations.
`ZarrV3Context(codecs=[...], data_types=[...])` builds a context, and
`context.codecs["gzip"]` reads one slot. A type checker rejects a definition in the
wrong slot, and a context of one format given to a reader of the other. The
constructor and the reader also reject them at run time, with `TypeError`. Two
contexts are equal when they are of one format and file the same definitions. Equal
contexts have equal hashes.

- `context.union(*others)` returns the smallest context that contains each of them.
  It adds definitions to a context and keeps the ones it has. It raises a
  `ContextConflictError` that names each name filed with two different definitions.
- `context.copy(update={...})` replaces whole each slot it is given and keeps the
  others. It takes a slot as definitions or as a mapping by name. For example,
  `context.copy(update={"codecs": {**context.codecs, "gzip": MY_GZIP}})` replaces
  one definition on purpose.
- A model's `refined_in` moves it to a context that claims more names and
  contradicts nothing. `refines` orders two models by how much they know. A name
  that was unclaimed and that a definition reads is a gain. The reverse is a loss.
  One name read by two different definitions is a conflict.

**Building a definition.** A definition checks itself when it is built. Each of
these raises a `TypeError` that says what is wrong:

- A `configuration` that is not a TypedDict, that does not declare how undeclared
  members are handled, or that has a member no checker reads. The error names the
  TypedDict that contains the member.
- A `name` that is not a string.
- An attribute declared as a function (`rules`, `canonical`, `fill_value_rules`,
  `storage`, `shape_rules`, `chunk_lengths`, `chunk_rules`, `chunk_canonical`,
  `transition`, `pipelines`) that is not a function.
- A data type's `fill_value` that no checker reads, or that contains a declaration.
  A value of a data type never contains one.
- A codec `size` that is not `"static"` or `"dynamic"`.
- A data type named the way raw bits of one size are written.
- An extra field named after a member the spec defines, or whose configuration does
  not declare `must_understand`.
- `CodecDefinition` itself. A codec is built as one of its three concrete
  subclasses, and each takes only the functions that are called for it.
- Chunk rules or pipelines given to a bytes -> bytes codec, which receives bytes.
- A `transition` given to a codec that outputs bytes.

Building a definition files it nowhere. Only a context built from it does.

Examples
--------
Read two gzip declarations. The first is refused, because its level is out of
bounds:

    from zarr_metadata.definition import resolve
    from zarr_metadata.v3.codec.gzip import GZIP_CODEC
    from zarr_metadata.v3.definition import CORE_AND_EXTENSIONS_CONTEXT, CodecDefinition

    resolved, problems = resolve({"name": "gzip", "configuration": {"level": 12}},
                                 CodecDefinition, CORE_AND_EXTENSIONS_CONTEXT)
    resolved                # RefusedDeclaration(..., definition=BytesBytesCodecDefinition(name='gzip'), ...)
    problems[0].loc         # ('configuration', 'level')
    problems[0].input       # 12
    dict(problems[0].ctx)   # {'ge': 0, 'le': 9}

    resolved, problems = resolve({"name": "gzip", "configuration": {"level": 5}},
                                 CodecDefinition, CORE_AND_EXTENSIONS_CONTEXT)
    resolved.definition is GZIP_CODEC        # True
    resolved.configuration                   # {'level': 5}

Define a codec, and build a context that contains it:

```python
from collections.abc import Iterator
from typing import Annotated, NotRequired

from annotated_types import Ge
from typing_extensions import TypedDict

from zarr_metadata import ValidationProblem
from zarr_metadata.definition import Nested
from zarr_metadata.v3.definition import CORE_AND_EXTENSIONS_CONTEXT, BytesBytesCodecDefinition, ZarrV3Context


class AcmeLz4Configuration(TypedDict, closed=True):
    acceleration: Annotated[int, Ge(1)]
    dictionary: NotRequired[str]
    dictionary_size: NotRequired[Annotated[int, Ge(1)]]


def acme_lz4_rules(
    configuration: AcmeLz4Configuration, nested: Nested
) -> Iterator[ValidationProblem]:
    if "dictionary" in configuration and "dictionary_size" not in configuration:
        yield ValidationProblem(
            ("dictionary_size",), "a dictionary needs its size", "missing_key"
        )


ACME_LZ4 = BytesBytesCodecDefinition(
    name="acme.lz4",
    configuration=AcmeLz4Configuration,
    size="dynamic",
    rules=acme_lz4_rules,
)
CONTEXT = CORE_AND_EXTENSIONS_CONTEXT.union(ZarrV3Context(codecs=[ACME_LZ4]))
```
"""

from zarr_metadata._common import EmptyConfiguration
from zarr_metadata.definition._claims import (
    ClaimKey,
    Conflict,
    ContextConflictError,
)
from zarr_metadata.definition._definition import (
    AcceptedDeclaration,
    ConstantFillValue,
    Context,
    Definition,
    Nested,
    RefusedDeclaration,
    ResolvedDeclaration,
    UnclaimedDeclaration,
    WithFillValue,
    canonical_fill_value,
    canonical_of,
    configuration_of,
    default_fill_value,
    fill_value_problems,
    named_fill_value,
    resolve,
    with_problems,
)

__all__ = [
    "AcceptedDeclaration",
    "ClaimKey",
    "Conflict",
    "ConstantFillValue",
    "Context",
    "ContextConflictError",
    "Definition",
    "EmptyConfiguration",
    "Nested",
    "RefusedDeclaration",
    "ResolvedDeclaration",
    "UnclaimedDeclaration",
    "WithFillValue",
    "canonical_fill_value",
    "canonical_of",
    "configuration_of",
    "default_fill_value",
    "fill_value_problems",
    "named_fill_value",
    "resolve",
    "with_problems",
]
