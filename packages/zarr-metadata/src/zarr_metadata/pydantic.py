"""Optional pydantic v2 field types for the core model classes.

Importing this module requires pydantic. The core package does not depend on pydantic,
and `zarr_metadata` never imports this module.

Each exported name that ends in `Field` is an `Annotated` field type for one core model
class. A validated value is an instance of that core class. It works with code that does
not use pydantic (equality, `isinstance`, nesting). Static type checkers see each field
type as its core model class. Annotate a field with one of these types, or with a core
class and `InContext`. Pydantic cannot build a schema for a bare core class.

A raw document is read with the model's `from_json`, before any coercion by pydantic.
Serialization writes the document as it was written, with `to_json`.

A field type reads the declarations of its document in a context, an instance of
`Context`. Pydantic passes its validation context to every validator. The context is
chosen from the validation context:

- If the validation context is a `Context`, every field type of that format reads in it.
  A field type of the other format raises `TypeError`.
- If the validation context is a mapping, the v3 field types read in the value under
  `"zarr_metadata_context"` (`CONTEXT_KEY`). The v2 field types read in the value under
  `"zarr_metadata_context_v2"` (`CONTEXT_KEY_V2`). A model with fields of both formats
  gives a context for each format this way. A value that is not a context of the key's
  format raises `TypeError`. Any other key that starts with `zarr_metadata` raises
  `TypeError`, to catch a misspelled key.
- If no context is given for a format, its field types read in the default context of
  that format. The default is `CORE_AND_EXTENSIONS_CONTEXT` for v3 and `CORE_V2_CONTEXT`
  for v2.

`InContext` fixes the context of one field and ignores the validation context.

A model instance passes through unchanged when the validation context gives no context
for its format. When it gives one, the instance is read again in that context with
`refined_in`. The instance is refused when its own context read a name with a definition
and the new context reads that name with a different definition, or with none. A new
context that claims more names is accepted, unless a definition it adds finds a problem
in the document.

A document with problems raises a pydantic `ValidationError` with one line error per
problem. Each line error has the problem's `kind` as its `type`, the problem's `loc`
under the field's `loc`, the `input` found there, and the problem's `ctx`. If the
message contains a ctx placeholder, the message is passed in the ctx as `message`. A
refused instance raises a `ValidationError` with one `context_conflict` line error per
conflict.

Notes
-----
The models do not check that a number is finite. They accept a float that is NaN or an
infinity, for example in `attributes`. They write it as the bare token `NaN`, `Infinity`
or `-Infinity`, unless the `JSONWriter` is told to refuse it. A float fill value that is
NaN or an infinity is written as a string, such as `"NaN"`, and is not affected.

Pydantic writes JSON by its own rules. By default it writes such a number as `null`.
That changes the document, and a member typed as a number refuses `null` when the
document is read back. To keep these numbers, set `ser_json_inf_nan="constants"` in the
`model_config` of a `BaseModel` with one of these fields. A `TypeAdapter` over a field
type takes the same setting in its `config`.

Pydantic's JSON code paths limit nesting to less than the 256 levels the readers
support. `validate_json` rejects a document nested about 200 levels deep. `dump_json`
rejects one nested about 255 levels deep. Each raises its own error. For a document that
deep, call `validate_python` on the parsed JSON, and write it with the model's
`to_key_value`.

Examples
--------
Annotate a field of a pydantic model with a field type. A type checker sees
`manifest.metadata` as a `zarr_metadata.model.ZarrV3ArrayMetadata`.

```python
import zarr_metadata.pydantic as zmp

class ArrayManifest(BaseModel):
    path: str
    metadata: zmp.ZarrV3ArrayMetadataField
```

Give a context as the validation context, or under its key in a mapping:

```python
TypeAdapter(zmp.ZarrV3ArrayMetadataField).validate_python(document, context=CONTEXT)
ArrayManifest.model_validate(data, context={"zarr_metadata_context": CONTEXT})
Mixed.model_validate(data, context={"zarr_metadata_context": V3, "zarr_metadata_context_v2": V2})
```
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Final,
    LiteralString,
    Protocol,
    TypeGuard,
    TypeVar,
    cast,
)

from pydantic import (
    BeforeValidator,
    GetCoreSchemaHandler,
    InstanceOf,
    PlainSerializer,
    ValidationInfo,
)
from pydantic_core import (
    CoreSchema,
    InitErrorDetails,
    PydanticCustomError,
    ValidationError,
    core_schema,
)

from zarr_metadata import model as _model
from zarr_metadata._json import MetadataValidationError, ValidationProblem, is_object, value_at
from zarr_metadata._pydantic_schema import (
    ZarrV2ArrayMetadataJSON as _ZarrV2ArrayMetadataSchema,
)
from zarr_metadata._pydantic_schema import (
    ZarrV2ConsolidatedMetadataJSON as _ZarrV2ConsolidatedMetadataSchema,
)
from zarr_metadata._pydantic_schema import (
    ZarrV2GroupMetadataJSON as _ZarrV2GroupMetadataSchema,
)
from zarr_metadata._pydantic_schema import (
    ZarrV2WrittenArrayMetadataJSON as _ZarrV2WrittenArrayMetadataSchema,
)
from zarr_metadata._pydantic_schema import (
    ZarrV3ArrayMetadataJSON as _ZarrV3ArrayMetadataSchema,
)
from zarr_metadata._pydantic_schema import (
    ZarrV3ConsolidatedMetadataJSON as _ZarrV3ConsolidatedMetadataSchema,
)
from zarr_metadata._pydantic_schema import (
    ZarrV3GroupMetadataJSON as _ZarrV3GroupMetadataSchema,
)
from zarr_metadata._pydantic_schema import (
    ZarrV3WrittenConsolidatedMetadataJSON as _ZarrV3WrittenConsolidatedMetadataSchema,
)
from zarr_metadata._pydantic_schema import (
    ZarrV3WrittenGroupMetadataJSON as _ZarrV3WrittenGroupMetadataSchema,
)
from zarr_metadata._sentinel import UNSET
from zarr_metadata.definition._claims import ContextConflictError
from zarr_metadata.definition._context import require_context
from zarr_metadata.definition._definition import Context
from zarr_metadata.v2.definition import CORE_V2_CONTEXT, ZarrV2Context
from zarr_metadata.v3.definition import CORE_AND_EXTENSIONS_CONTEXT, ZarrV3Context

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping


class _Written(Protocol):
    """A model that writes its document with `to_json`."""

    def to_json(self) -> object: ...


_M = TypeVar("_M", bound=_Written)


def _as_pydantic_raises(cls: type[_M], value: object, read: Callable[[], _M]) -> _M:
    """Return what `read` returns, raising its problems as a pydantic `ValidationError`.

    Parameters
    ----------
    cls : type
        The model class that `read` reads. The error carries its name.
    value : object
        The value that `read` reads. Line errors take their input from it. See
        `_input_of`.
    read : callable
        A function of no arguments that reads `value` as `cls`.

    Returns
    -------
    _M
        The model that `read` returns.

    Raises
    ------
    pydantic_core.ValidationError
        If `read` raises `MetadataValidationError`. It has one line error per problem,
        built by `_line_error`.
    """
    try:
        return read()
    except MetadataValidationError as error:
        raise _validation_error(cls, error, value) from error


def _validation_error(
    cls: type[object], error: MetadataValidationError, value: object
) -> ValidationError:
    """Return the pydantic `ValidationError` for the problems of `error`.

    `error` was raised while reading `value` as `cls`. The `ValidationError` has one
    line error per problem, built by `_line_error` and located in `value`.
    """
    line_errors = [_line_error(problem, value) for problem in error.problems]
    return ValidationError.from_exception_data(cls.__name__, line_errors)


def _line_error(problem: ValidationProblem, value: object) -> InitErrorDetails:
    """Convert `problem` to a line error of a pydantic `ValidationError`.

    The line error has the problem's kind as its type, the problem's loc and ctx, and
    the input that `_input_of` finds in `value`. Its `msg` is always the problem's
    message.

    Pydantic treats a message as a template over its ctx. It replaces each `{key}` that
    the ctx holds, one key at a time in ctx order, and has no way to escape a
    placeholder. A problem message can contain such a placeholder, for example when it
    shows a document value written as `{expected}`. In that case the template becomes
    `{message}`, and the whole message is put in the ctx under `message` as the last
    key. No later key is then substituted into it. An existing `message` key of the ctx
    is replaced.
    """
    template, ctx = problem.message, dict(problem.ctx)
    if any(f"{{{key}}}" in template for key in ctx):
        ctx.pop("message", None)
        template, ctx = "{message}", {**ctx, "message": problem.message}
    return InitErrorDetails(
        type=PydanticCustomError(problem.kind, cast("LiteralString", template), ctx),
        loc=problem.loc,
        input=_input_of(problem, value),
    )


def _input_of(problem: ValidationProblem, value: object) -> object:
    """Return the input that a line error reports for `problem`.

    Parameters
    ----------
    problem : ValidationProblem
        The problem.
    value : object
        The value that was read.

    Returns
    -------
    object
        The first of these that applies:

        - The problem's `input`, when it is set.
        - For a `missing_key` problem, the value in `value` at the parent of the
          problem's loc. Pydantic's own `missing` error also reports the containing
          object.
        - The value in `value` at the problem's loc. This is the case when the value was
          not JSON a reader can walk, and the problem could not hold it.
        - `value` itself, when nothing is found at that location.
    """
    if problem.input is not UNSET:
        return problem.input
    if problem.kind == "missing_key":
        above = value_at(value, problem.loc[:-1]) if len(problem.loc) != 0 else UNSET
        return value if above is UNSET else above
    there = value_at(value, problem.loc)
    return value if there is UNSET else there


CONTEXT_KEY: Final = "zarr_metadata_context"
"""The key of a mapping validation context that gives the v3 field types their context.

The value under it is a `ZarrV3Context`. Any other value raises `TypeError`.
"""
CONTEXT_KEY_V2: Final = "zarr_metadata_context_v2"
"""The key of a mapping validation context that gives the v2 field types their context.

The value under it is a `ZarrV2Context`. Any other value raises `TypeError`.
"""


_Read_co = TypeVar("_Read_co", covariant=True)


_Context_contra = TypeVar("_Context_contra", bound=Context, contravariant=True)
_C = TypeVar("_C", bound=Context)


class _Reads(Protocol[_Read_co, _Context_contra]):
    def __call__(self, data: object, /, *, context: _Context_contra) -> _Read_co: ...


def _read_in_context(
    cls: type[_M], read: _Reads[_M, _C], refine: Callable[[_M, _C], _M], default: _C, key: str
) -> Callable[[object, ValidationInfo], _M]:
    """Return a validator that reads in the context the validation context gives.

    Parameters
    ----------
    cls : type
        The model class.
    read : callable
        The `from_json` of `cls`.
    refine : callable
        The `refined_in` of `cls`.
    default : Context
        The context to read a document in when the validation context gives none.
    key : str
        The key under which a mapping validation context gives the context.

    Returns
    -------
    callable
        A validator that takes a value and pydantic's `ValidationInfo`. It reads a
        document with `read`. An instance of `cls` passes through unchanged when the
        validation context gives no context. Otherwise the instance is read again in the
        given context with `refine`.
    """

    def coerce(value: object, info: ValidationInfo) -> _M:
        given = _context_of(info.context, default, key)
        if isinstance(value, cls):
            return value if given is None else _refined(cls, value, refine, given)
        context = default if given is None else given
        return _as_pydantic_raises(cls, value, lambda: read(value, context=context))

    return coerce


def _read_in(
    cls: type[_M], read: _Reads[_M, _C], refine: Callable[[_M, _C], _M], context: _C
) -> Callable[[object], _M]:
    """Return a validator that reads a value in `context`.

    Parameters
    ----------
    cls : type
        The model class.
    read : callable
        The `from_json` of `cls`.
    refine : callable
        The `refined_in` of `cls`.
    context : Context
        The context to read in.

    Returns
    -------
    callable
        A validator that takes a value. It reads a document with `read`. An instance of
        `cls` is read again in `context` with `refine`.
    """

    def coerce(value: object) -> _M:
        if isinstance(value, cls):
            return _refined(cls, value, refine, context)
        return _as_pydantic_raises(cls, value, lambda: read(value, context=context))

    return coerce


def _refined(cls: type[_M], value: _M, refine: Callable[[_M, _C], _M], context: _C) -> _M:
    """Read `value`, an instance of `cls`, again in `context` with `refine`.

    Parameters
    ----------
    cls : type
        The model class.
    value : _M
        The instance to read again.
    refine : callable
        The `refined_in` of `cls`.
    context : Context
        The context to read in.

    Returns
    -------
    _M
        The model that `refine` returns.

    Raises
    ------
    pydantic_core.ValidationError
        If `refine` raises. A `MetadataValidationError` gives one line error for each
        problem, the same as for a document. A `ContextConflictError` gives one
        `context_conflict` line error for each conflict. It is located at the declaration
        the conflict is in, or at the root when the conflict has no loc.
    """
    try:
        return refine(value, context)
    except MetadataValidationError as error:
        # `to_json` copies the document, so it is built only to report an error.
        raise _validation_error(cls, error, value.to_json()) from error
    except ContextConflictError as error:
        document = value.to_json()
        line_errors = [
            InitErrorDetails(
                type=PydanticCustomError(
                    "context_conflict", "{message}", {"message": str(conflict)}
                ),
                loc=() if conflict.loc is None else conflict.loc,
                input=document if conflict.loc is None else _found_at(document, conflict.loc),
            )
            for conflict in error.conflicts
        ]
        raise ValidationError.from_exception_data(cls.__name__, line_errors) from error


def _found_at(document: object, loc: tuple[str | int, ...]) -> object:
    """Return the value at `loc` in `document`, or `document` when nothing is there."""
    found = value_at(document, loc)
    return document if found is UNSET else found


def _is_context(value: object) -> TypeGuard[ZarrV3Context | ZarrV2Context]:
    """Return whether `value` is a context of either format."""
    return isinstance(value, (ZarrV3Context, ZarrV2Context))


def _context_of(validation_context: object, default: _C, key: str) -> _C | None:
    """Return the context that a pydantic validation context gives for one format.

    Parameters
    ----------
    validation_context : object
        Pydantic's validation context.
    default : Context
        The default context of the format. Only its class is used.
    key : str
        The key under which a mapping gives the context for this format.

    Returns
    -------
    Context or None
        The validation context itself, when it is a context. The value under `key`, when
        the validation context is a mapping that has `key`. Otherwise None.

    Raises
    ------
    TypeError
        In any of these cases:

        - The validation context is a context of the other format. A model with fields
          of both formats must give each format's context under its own key.
        - A mapping has a key that starts with `zarr_metadata` and is neither
          `CONTEXT_KEY` nor `CONTEXT_KEY_V2`. A misspelled key is then not read as no
          context.
        - The value under `key` is not a context of this format.
    """
    if _is_context(validation_context):
        return require_context(validation_context, type(default))
    if not is_object(validation_context):
        return None
    unknown = [
        name
        for name in validation_context
        if isinstance(name, str)
        and name.startswith("zarr_metadata")
        and name not in (CONTEXT_KEY, CONTEXT_KEY_V2)
    ]
    if len(unknown) != 0:
        msg = (
            f"the validation context gives a context under {CONTEXT_KEY!r} or "
            f"{CONTEXT_KEY_V2!r}, got {', '.join(map(repr, unknown))}"
        )
        raise TypeError(msg)
    if key not in validation_context:
        return None
    context = validation_context[key]
    if not _is_context(context):
        msg = (
            f"{key}: the context to read in is a ZarrV3Context or a ZarrV2Context, got {context!r}"
        )
        raise TypeError(msg)
    return require_context(context, type(default))


ZarrV3ArrayMetadataField = Annotated[
    InstanceOf[_model.ZarrV3ArrayMetadata],
    BeforeValidator(
        _read_in_context(
            _model.ZarrV3ArrayMetadata,
            _model.ZarrV3ArrayMetadata.from_json,
            _model.ZarrV3ArrayMetadata.refined_in,
            CORE_AND_EXTENSIONS_CONTEXT,
            CONTEXT_KEY,
        ),
        json_schema_input_type=_ZarrV3ArrayMetadataSchema,
    ),
    PlainSerializer(_model.ZarrV3ArrayMetadata.to_json, return_type=_ZarrV3ArrayMetadataSchema),
]
"""The field type for a Zarr v3 array document (`zarr.json` content)."""

ZarrV2ArrayMetadataField = Annotated[
    InstanceOf[_model.ZarrV2ArrayMetadata],
    BeforeValidator(
        _read_in_context(
            _model.ZarrV2ArrayMetadata,
            _model.ZarrV2ArrayMetadata.from_json,
            _model.ZarrV2ArrayMetadata.refined_in,
            CORE_V2_CONTEXT,
            CONTEXT_KEY_V2,
        ),
        json_schema_input_type=_ZarrV2ArrayMetadataSchema,
    ),
    PlainSerializer(
        _model.ZarrV2ArrayMetadata.to_json, return_type=_ZarrV2WrittenArrayMetadataSchema
    ),
]
"""The field type for a Zarr v2 array document (`.zarray` merged with `.zattrs`)."""

ZarrV3GroupMetadataField = Annotated[
    InstanceOf[_model.ZarrV3GroupMetadata],
    BeforeValidator(
        _read_in_context(
            _model.ZarrV3GroupMetadata,
            _model.ZarrV3GroupMetadata.from_json,
            _model.ZarrV3GroupMetadata.refined_in,
            CORE_AND_EXTENSIONS_CONTEXT,
            CONTEXT_KEY,
        ),
        json_schema_input_type=_ZarrV3GroupMetadataSchema,
    ),
    PlainSerializer(
        _model.ZarrV3GroupMetadata.to_json, return_type=_ZarrV3WrittenGroupMetadataSchema
    ),
]
"""The field type for a Zarr v3 group document (`zarr.json` content)."""

ZarrV2GroupMetadataField = Annotated[
    InstanceOf[_model.ZarrV2GroupMetadata],
    BeforeValidator(
        _read_in_context(
            _model.ZarrV2GroupMetadata,
            _model.ZarrV2GroupMetadata.from_json,
            _model.ZarrV2GroupMetadata.refined_in,
            CORE_V2_CONTEXT,
            CONTEXT_KEY_V2,
        ),
        json_schema_input_type=_ZarrV2GroupMetadataSchema,
    ),
    PlainSerializer(_model.ZarrV2GroupMetadata.to_json, return_type=_ZarrV2GroupMetadataSchema),
]
"""The field type for a Zarr v2 group document (`.zgroup` merged with `.zattrs`)."""

ZarrV3ConsolidatedMetadataField = Annotated[
    InstanceOf[_model.ZarrV3ConsolidatedMetadata],
    BeforeValidator(
        _read_in_context(
            _model.ZarrV3ConsolidatedMetadata,
            _model.ZarrV3ConsolidatedMetadata.from_json,
            _model.ZarrV3ConsolidatedMetadata.refined_in,
            CORE_AND_EXTENSIONS_CONTEXT,
            CONTEXT_KEY,
        ),
        json_schema_input_type=_ZarrV3ConsolidatedMetadataSchema,
    ),
    PlainSerializer(
        _model.ZarrV3ConsolidatedMetadata.to_json,
        return_type=_ZarrV3WrittenConsolidatedMetadataSchema,
    ),
]
"""The field type for Zarr v3 inline consolidated metadata."""

ZarrV2ConsolidatedMetadataField = Annotated[
    InstanceOf[_model.ZarrV2ConsolidatedMetadata],
    BeforeValidator(
        _read_in_context(
            _model.ZarrV2ConsolidatedMetadata,
            _model.ZarrV2ConsolidatedMetadata.from_json,
            _model.ZarrV2ConsolidatedMetadata.refined_in,
            CORE_V2_CONTEXT,
            CONTEXT_KEY_V2,
        ),
        json_schema_input_type=_ZarrV2ConsolidatedMetadataSchema,
    ),
    PlainSerializer(
        _model.ZarrV2ConsolidatedMetadata.to_json,
        return_type=_ZarrV2ConsolidatedMetadataSchema,
    ),
]
"""The field type for a Zarr v2 `.zmetadata` document."""

_FIELD_PARTS: Final[Mapping[type[Any], tuple[ZarrV3Context | ZarrV2Context, object, object]]] = (
    MappingProxyType(
        {
            _model.ZarrV3ArrayMetadata: (
                CORE_AND_EXTENSIONS_CONTEXT,
                _ZarrV3ArrayMetadataSchema,
                _ZarrV3ArrayMetadataSchema,
            ),
            _model.ZarrV2ArrayMetadata: (
                CORE_V2_CONTEXT,
                _ZarrV2ArrayMetadataSchema,
                _ZarrV2WrittenArrayMetadataSchema,
            ),
            _model.ZarrV3GroupMetadata: (
                CORE_AND_EXTENSIONS_CONTEXT,
                _ZarrV3GroupMetadataSchema,
                _ZarrV3WrittenGroupMetadataSchema,
            ),
            _model.ZarrV2GroupMetadata: (
                CORE_V2_CONTEXT,
                _ZarrV2GroupMetadataSchema,
                _ZarrV2GroupMetadataSchema,
            ),
            _model.ZarrV3ConsolidatedMetadata: (
                CORE_AND_EXTENSIONS_CONTEXT,
                _ZarrV3ConsolidatedMetadataSchema,
                _ZarrV3WrittenConsolidatedMetadataSchema,
            ),
            _model.ZarrV2ConsolidatedMetadata: (
                CORE_V2_CONTEXT,
                _ZarrV2ConsolidatedMetadataSchema,
                _ZarrV2ConsolidatedMetadataSchema,
            ),
        }
    )
)
"""Default context, validation type, and serialization type for each model class."""


@dataclass(frozen=True, slots=True)
class InContext:
    """An annotation that fixes the context a field is read in.

    `Annotated[ZarrV3ArrayMetadata, InContext(CONTEXT)]` is a field of that model class
    read in `CONTEXT`. The validation context is ignored. A document is read in
    `context`. A model instance is always read again in `context` with `refined_in`.
    The instance is refused when its own context read a name with a definition and
    `context` reads that name with a different definition, or with none. The field
    writes the document as it was written. A type checker sees the model class.

    `InContext` builds the whole schema of the field. `Annotated` metadata before it is
    not applied. Put a validator of your own after it.

    Raises
    ------
    TypeError
        If `context` is not a `ZarrV3Context` or a `ZarrV2Context`. Also, when pydantic
        builds the schema, if the annotated type is not one of the six model classes of
        `zarr_metadata.model`, or if `context` is of the other format than the model
        class.
    """

    context: ZarrV3Context | ZarrV2Context
    """The context the field is read in.

    It replaces any context that the validation context gives. Its format must match
    the model class.
    """

    def __post_init__(self) -> None:
        if not _is_context(self.context):
            msg = f"InContext takes a ZarrV3Context or a ZarrV2Context, got {self.context!r}"
            raise TypeError(msg)

    def __get_pydantic_core_schema__(
        self,
        source: Any,  # noqa: ANN401 - pydantic passes the annotated class
        handler: GetCoreSchemaHandler,
    ) -> CoreSchema:
        parts = _FIELD_PARTS.get(source)
        if parts is None:
            msg = f"InContext annotates a model class of zarr_metadata.model, got {source!r}"
            raise TypeError(msg)
        default, read, written = parts
        cls: type[Any] = source
        return core_schema.no_info_before_validator_function(
            _read_in(
                cls, cls.from_json, cls.refined_in, require_context(self.context, type(default))
            ),
            core_schema.is_instance_schema(cls),
            json_schema_input_schema=handler.generate_schema(read),
            serialization=core_schema.plain_serializer_function_ser_schema(
                cls.to_json, return_schema=handler.generate_schema(written)
            ),
        )


__all__ = [
    "CONTEXT_KEY",
    "CONTEXT_KEY_V2",
    "InContext",
    "ZarrV2ArrayMetadataField",
    "ZarrV2ConsolidatedMetadataField",
    "ZarrV2GroupMetadataField",
    "ZarrV3ArrayMetadataField",
    "ZarrV3ConsolidatedMetadataField",
    "ZarrV3GroupMetadataField",
]
