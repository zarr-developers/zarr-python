"""Runtime checks of JSON values against a TypedDict. This is the public module.

This package describes every Zarr document and configuration as a TypedDict, such as
`ZarrV3ArrayMetadataJSON` or `GzipCodecConfiguration`. `check` type-checks a JSON value
against any of them. It returns a value of the TypedDict, or None, and every problem,
each located in the value. `zarr_metadata.json_schema.json_schema` writes the rules
`check` applies as a JSON Schema.

`check` reads a TypedDict as the typing spec defines it, however its module writes
annotations:

- A key is required when its `Required` or `NotRequired` qualifier says so. Otherwise
  the `total` setting of the class that declared the key decides. `check` reads the
  evaluated annotations. It therefore sees a qualifier written as a string, which the
  `__required_keys__` of the runtime does not. `from __future__ import annotations`
  makes every annotation a string.
- A member the TypedDict does not declare is handled according to `closed` or
  `extra_items`. When the class sets neither, its bases decide. In a closed TypedDict
  the member is reported as `unknown_key` and left out, and the value is still
  returned. With `extra_items=` the member is checked as that type. In an open
  TypedDict the member is kept.
- Each annotation is evaluated in the module of the class that wrote it, which the
  typing spec requires. `get_type_hints` evaluates inherited annotations in the module
  of the subclass.
- `Required`, `NotRequired` and `ReadOnly` are removed wherever they are written. A
  `NewType` is checked as its supertype. A type alias is checked as the type it stands
  for. A TypedDict or alias that refers to itself is checked as deep as the value
  goes.
- A number type may carry bounds, written with annotated-types: `Gt`, `Ge`, `Lt`, `Le`
  and `Interval`, at any depth. For example, `tuple[Annotated[int, Ge(1)], ...]`
  bounds each element. An integer type may also carry a step, `MultipleOf`.
  `Annotated[int, Gt(0), MultipleOf(4)]` is a positive multiple of 4. An array or
  string type may bound its length with `MinLen`, `MaxLen` and `Len`.
  `Annotated[tuple[int, ...], MinLen(1)]` is a non-empty array. The length of a string
  is its number of code points, the count JSON Schema uses. A value outside the bounds
  is an `invalid_value` problem. Its message states what the type allows. Its `ctx`
  holds the bounds under the names pydantic uses (`ge`, `min_length`).
- A string type may carry a regular expression that it must match, written with
  `Pattern`: `Annotated[str, Pattern("^[a-z]+$")]`. annotated-types has no such
  constraint, so this module exports one. A string that does not match is an
  `invalid_value` problem. Its `ctx` holds the expression under `pattern`.
- `Annotated` may also carry a note: a string or a `Doc`. Any other metadata raises
  `TypeError`, because `check` would not enforce a constraint it does not support.
- A union of TypedDicts may have a key that each branch requires as a `Literal` of
  values unique to that branch. The value of that key then selects the branch, and
  the problems are the problems of that branch. Otherwise the value is checked by the
  first branch that reports no problem. Among TypedDicts, that is the one that
  declares the most of the members of the value. If every branch reports problems,
  the returned value and problems are from the branch with the fewest problems.

The returned value is a value of the TypedDict. Arrays are tuples, and each object is
a new dict of the members its type allows.

Problems are values, not exceptions: `ValidationProblem(loc, message, kind)`. `kind`
is one of `missing_key`, `invalid_type`, `invalid_value` and `unknown_key`. A caller
that tolerates undeclared members can therefore tell them from wrong values. Each
problem also carries the data its message is about. `input` is the JSON in the value
at `loc`. `ctx` is what was expected there: the bounds of a type, or the values of a
`Literal`.

`check` supports only annotations that describe JSON shapes:

- `int`, `float` (any number), `bool`, `str`, `None` and `JSONValue`
- a `Literal`
- `tuple[T, ...]` and `tuple[T1, T2]`
- a union
- a TypedDict and `Mapping[str, V]`
- a `NewType` and a type alias

`check` does not check that a number is finite. A member typed `float` or `JSONValue`
accepts a Python float that is NaN or an infinity. Neither is JSON: RFC 8259 has no
such number.

A TypedDict that contains any other annotation raises `TypeError`. The message names
the member and the TypedDict that contains it. `TypeError` is also raised for:

- a TypedDict the typing spec forbids, such as one with a key that is both `Required`
  and `NotRequired`
- a generic TypedDict, because no runtime records how its type arguments bind in the
  keys of its bases

A string annotation resolves only in its module. A TypedDict written inside a function
therefore cannot refer to a class defined in that function. On Python 3.11,
`typing.TypedDict` does not record the bases of a class. A string nested inside the
annotation of a base, such as `tuple["Local", ...]`, is then evaluated in the module
of the subclass. `typing_extensions.TypedDict` records the bases on every version.

Examples
--------
```python
import json

from zarr_metadata import ZarrV3ArrayMetadataJSON
from zarr_metadata.typed_json import check

document, problems = check(json.loads(raw), ZarrV3ArrayMetadataJSON)
for problem in problems:
    print(problem.loc, problem.kind, problem.message)
```
"""

from zarr_metadata._common import JSONValue
from zarr_metadata._typed_json import (
    Loc,
    Pattern,
    check,
)

__all__ = [
    "JSONValue",
    "Loc",
    "Pattern",
    "check",
]
