"""`Pattern`, a constraint on a string.

The module imports nothing from the package at import time. A module of types
(`zarr_metadata._common`) and the checker (`zarr_metadata._typed_json`) can both import
it. The public home of `Pattern` is `zarr_metadata.typed_json`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Protocol, cast

if TYPE_CHECKING:
    from pydantic_core import CoreSchema


class _WritesJSONSchema(Protocol):
    def __call__(self, core_schema: object, /) -> dict[str, object]: ...


class _BuildsCoreSchema(Protocol):
    def __call__(self, source: object, /) -> CoreSchema: ...


def _matching(compiled: re.Pattern[str], value: str) -> str:
    from pydantic_core import PydanticCustomError

    if compiled.search(value) is None:
        # The type and message of pydantic's own error for a pattern.
        raise PydanticCustomError(
            "string_pattern_mismatch",
            "String should match pattern '{pattern}'",
            {"pattern": compiled.pattern},
        )
    return value


@dataclass(frozen=True, slots=True)
class Pattern:
    """A regular expression that a string must match.

    `Annotated[str, Pattern("^[a-z]+$")]` is a string that the expression matches.
    annotated-types has no such constraint, and pydantic's `Field` and
    `StringConstraints` need pydantic.

    The expression is searched for anywhere in the string. `pattern` means the same in
    JSON Schema. An expression for the whole string starts with `^` and ends with `$`.

    `check` matches the expression with Python's `re`. A JSON Schema carries it
    unchanged, and a validator of that schema reads it as ECMA-262. Write an expression
    that both read the same way. The two differ in these ways, among others:

    - `$` also matches before a final newline in `re`. To match only the end of the
      string, write `(?![\\s\\S])`.
    - `\\s`, `\\d`, `\\w`, `\\b` and `.` cover different characters in the two. List
      the characters instead.
    - An inline flag such as `(?i)`, a named group `(?P<name>...)`, and `\\A` and
      `\\Z`, are Python's only.

    A string type carries one pattern. A second one raises `TypeError` when `check` or
    one of the package's JSON Schema functions reads the type. That includes a pattern on
    a `NewType` or a type alias the type is built from. Write one expression for both
    conditions. Pydantic's JSON Schema of a type with two patterns raises too, except
    when one of them is on a type alias.

    A string that does not match is an `invalid_value` problem. The `ctx` of the problem
    holds the expression as `pattern`, the name pydantic uses. With
    `Pattern("^[a-z]+$", "lower-case letters")` the message is 'expected lower-case
    letters, got "A"'. With no `expected` it is 'expected a string that matches the
    pattern ^[a-z]+$, got "A"'.

    Pydantic reads the constraint from the `Annotated` metadata of a type. A pydantic
    `TypeAdapter` over the type matches a string with Python's `re`, and the JSON Schema
    that pydantic writes for the type has the expression as `pattern`. Pydantic's own
    `Field(pattern=...)` matches with another engine, which reads `$` and `\\s`
    differently.

    Raises
    ------
    TypeError
        If `pattern` is not a string, or `re` does not compile it. If `expected` is
        neither a string nor None.
    """

    pattern: str
    """The regular expression, searched for anywhere in the string."""
    expected: str | None = None
    """What a message says it expected, such as `"an extension name"`.

    None means the message shows the expression.
    """

    def __post_init__(self) -> None:
        pattern = cast("object", self.pattern)
        if not isinstance(pattern, str):
            msg = f"a pattern is a regular expression as a string, got {pattern!r}"
            raise TypeError(msg)
        try:
            re.compile(pattern)
        except (re.error, OverflowError, RecursionError) as error:
            msg = f"a pattern is a regular expression, and {pattern!r} is not one: {error}"
            raise TypeError(msg) from error
        expected = cast("object", self.expected)
        if expected is not None and not isinstance(expected, str):
            msg = f"what a pattern's message expected is a string, got {expected!r}"
            raise TypeError(msg)

    def __get_pydantic_core_schema__(
        self, source: object, handler: _BuildsCoreSchema
    ) -> CoreSchema:
        # pydantic calls this method, and `__get_pydantic_json_schema__`, by
        # name on each item of a type's `Annotated` metadata. `pydantic_core`
        # is imported here, when pydantic calls, so the package does not need
        # pydantic to define the type. The string is matched with `re` after
        # pydantic has read it. pydantic's own regex engine does not take every
        # expression `re` does, such as a look-ahead.
        from pydantic_core import core_schema

        from zarr_metadata._typed_json import describe, shape_of

        if shape_of(source) != "str":
            msg = f"{self!r}: a pattern is on a string, and {describe(source)} is not one"
            raise TypeError(msg)
        matching = partial(_matching, re.compile(self.pattern))
        return core_schema.no_info_after_validator_function(matching, handler(source))

    def __get_pydantic_json_schema__(
        self, core_schema: object, handler: _WritesJSONSchema
    ) -> dict[str, object]:
        schema = handler(core_schema)
        if "pattern" in schema:
            msg = (
                f"a string type carries one pattern, and this one carries {schema['pattern']!r} and "
                f"{self.pattern!r}; write one expression for both"
            )
            raise TypeError(msg)
        return {**schema, "pattern": self.pattern}


__all__ = ["Pattern"]
