# Writing an extension

A v3 document may name a codec, data type, chunk grid, chunk key encoding
or storage transformer that this package does not define. Each of these is
an
[extension point](https://zarr-specs.readthedocs.io/en/v3.1.0/v3/core/index.html#extension-points)
of the v3 spec.

The readers leave such a declaration unclaimed. To check it, a program
adds a **definition** to the context it reads in.

The [`zarr_metadata.definition`](api/definition.md) module docstring is the
full reference. This page is the short version.

A definition is a value, not a class to subclass. It has:

- a `name`,
- a `TypedDict` for the configuration's JSON,
- a `rules` function, when the type cannot express every rule. The function
  yields the problems in a configuration.

A v3 codec definition also says:

- what kind of codec it is,
- whether its output size is fixed by its input size.

```python test="true" session="extensions"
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

Pass `context=CONTEXT` to any reader or model constructor. A document that
names `acme.lz4` is then checked against this definition.

## Rules for the pieces

**The `TypedDict`**

- It must be a `typing_extensions.TypedDict`.
- It must say how undeclared members are handled: `closed=True`,
  `extra_items=`, or `closed=False`. An open-by-default `TypedDict` is
  refused, because it would accept a misspelled member silently.

**Its members** must be JSON shapes:

- `int`, `float`, `bool`, `str`, `None` or `JSONValue`,
- a `Literal`,
- `tuple[T, ...]` or `tuple[T1, T2]`,
- a union,
- a `TypedDict` or `Mapping[str, V]`,
- a `NewType` or a type alias.

`Annotated` may add:

- bounds on a number, from annotated-types: `Gt`, `Ge`, `Lt`, `Le` or
  `Interval`,
- a step on an integer: `MultipleOf`,
- bounds on the length of an array or a string: `MinLen`, `MaxLen` or
  `Len`. For example, `Annotated[tuple[int, ...], MinLen(1)]` is never
  empty.
- a regular expression that a string must match: `Pattern`, from
  `zarr_metadata.typed_json`,
- a note, as a string or a `Doc`.

Any other `Annotated` metadata is refused when the definition is built.

**The rules function**

- It runs only on a configuration within its bounds, so it can rely on
  them.
- It reports the location of each problem. The value there becomes the
  problem's `input`.
- Show values in messages with `zarr_metadata.problems.shown`. Then they
  read like the package's own messages.

**Pickling.** Define each function at module top level. A model holds its
context. The model can be pickled only if every definition in that
context can.

## Other kinds of definition

Other kinds declare more.

A data type declares:

- its fill value: `fill_value`, `fill_value_rules` and
  `fill_value_canonical`,
- how it writes a non-finite number in a fill value: `fill_value_named`,
  such as `"NaN"` for a float. The repair readers use it.
- the fill value an array gets when `create_default` is given none:
  `fill_value_default`, such as `ConstantFillValue(0)`,
- how its values are stored: `storage`,
- the array -> bytes codec an array gets when `create_default` is given no
  codecs: `array_bytes_codec_default`, such as `vlen-utf8` for `string`.
  The default, `bytes`, encodes values of a fixed size. A data type whose
  values vary in size declares its own.
- what kind of numbers its values are: `number_class`, one of
  `"integral"`, `"floating_point"`, `"complex"` or `"non_numeric"`. The
  codecs that are defined only for some kinds of numbers read it.
  `cast_value` and `scale_offset` refuse a data type that declares
  complex or non-numeric values. Both accept a data type that does not
  declare it.

A chunk grid declares:

- which shapes it fits: `shape_rules`,
- its chunk lengths: `chunk_lengths`.

A codec is defined by the class of its kind: `ArrayArrayCodecDefinition`,
`ArrayBytesCodecDefinition` or `BytesBytesCodecDefinition`. A codec that
receives an array declares:

- what it checks about the chunk it receives: `chunk_rules`,
- its simplest spelling for that chunk: `chunk_canonical`. For example,
  `bytes` drops an `endian` when each value takes one byte.
- any pipelines it contains: `pipelines`,
- what it hands on, for an array -> array codec: `transition`.

A bytes -> bytes codec receives bytes. It declares none of these.

The [`zarr_metadata.v3.definition`](api/v3/definition.md) docstring
describes each of these.
