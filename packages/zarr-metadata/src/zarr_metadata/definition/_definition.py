"""Reading one declaration against its definition.

There are three steps. Each step feeds the next and needs more input than
the step before:

1. The type check needs the value and a TypedDict. `check` runs the
   checker compiled from the TypedDict's annotations over the JSON. It
   checks the shape member by member, locates every problem, and returns
   a value of the TypedDict. A key the TypedDict does not declare is
   reported and left out. A member that holds another declaration (a
   shard's codecs, a cast's data type) is annotated with a declaration alias
   such as `ZarrV3CodecDeclaration`, and is checked as an envelope: a name, or
   a named configuration. Which definition the name refers to is a
   question for a scope, so the check does not need one.
2. The rules need the definition. They are plain functions over the
   checked TypedDict, for constraints that a type cannot express (a
   bound, or members that depend on each other).
   `Definition.read_configuration` runs the check and then the rules, for
   a caller that has one configuration.
3. The reading needs a scope. `resolve` maps the declaration's name to a
   definition through a `Context`, checks the configuration, and reads
   each nested declaration found by the check, in the same scope.

A definition is a value, not a class to subclass. It holds the name the
metadata uses, the TypedDict that is the single source of the
configuration's JSON, and its rules. It checks itself when it is built.
The kind of metadata it defines is its type (`CodecDefinition`,
`ChunkGridDefinition`), and a scope files it by that type. Building a
definition files it nowhere: only a scope built from it does.
"""

# The hooks of `Definition` (`_named_configuration`, `_envelope_problems` and
# the rest) are private: a kind overrides them, and no user calls them. The
# functions in this module that read a declaration call them, from outside the
# class body, which pyright reports as private use. This module is where
# reading is implemented, so it is allowed here, and nowhere else.
# pyright: reportPrivateUsage=false

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Final,
    Generic,
    Literal,
    Protocol,
    TypeAlias,
    TypeGuard,
    cast,
    get_origin,
    get_type_hints,
)

from typing_extensions import TypeAliasType, TypeVar, is_typeddict

from zarr_metadata._common import (
    EmptyConfiguration,
    JSONValue,
    ZarrV3NamedConfigJSON,
)
from zarr_metadata._json import (
    Problems,
    ValidationProblem,
    copied,
    frozen,
    is_object,
    is_tuple,
    json_text,
    refine_json,
    said,
    shown,
    with_input,
    within,
)
from zarr_metadata._sentinel import UNSET
from zarr_metadata._typed_json import (
    Loc,
    Parsed,
    Parser,
    is_alias,
    parser,
    problem,
    typeddict_keys,
    unread_in,
)
from zarr_metadata.definition._envelope import ENVELOPE_KEYS, envelope_problems, name_problem

if TYPE_CHECKING:
    from collections.abc import Sequence

C = TypeVar("C", default=Mapping[str, JSONValue])
"""A configuration: the TypedDict that a definition uses to declare its JSON.

Any configuration is a `Mapping[str, JSONValue]`. That is the default when
a kind is written without a type argument:
`resolve(declaration, CodecDefinition, context)` is typed as
`CodecDefinition[Mapping[str, JSONValue]]`, with no unknown types.
"""


T = TypeVar("T")


D = TypeVar("D", bound="Definition[Any]")


F = TypeVar("F", bound="WithFillValue[Any]")


def no_rules(*_: object) -> Iterator[ValidationProblem]:
    """The rules of a definition (of any kind) that has no rules. Every well-typed configuration is allowed."""
    yield from ()


def unchanged(configuration: T) -> T:
    """The canonical form of a configuration that has no simpler spelling: the configuration itself."""
    return configuration


def fill_value_as_written(configuration: object, nested: object, value: T) -> T:
    """The canonical spelling of a fill value for a data type that has only one spelling per value: the fill value as written."""
    return value


def no_fill_value_default(*_: object) -> UNSET:
    """The default fill value of a data type that declares none: `UNSET`, so a document built without a fill value must be given one."""
    return UNSET


def no_fill_value_named(*_: object) -> UNSET:
    """The named spelling of a fill value for a data type that gives a non-finite number no other spelling: `UNSET`, as there is nothing to write."""
    return UNSET


@dataclass(frozen=True, slots=True, eq=False)
class ConstantFillValue:
    """A data type's default fill value that is the same for every configuration, such as `0` for `int8`.

    It is a value and not a closure, so a definition that holds it can be
    pickled and compares equal to its loaded copy. Two compare equal when
    their values are written the same way, so `ConstantFillValue(0)` is
    not `ConstantFillValue(False)` or `ConstantFillValue(0.0)`.
    """

    value: JSONValue
    """The default fill value, as a document writes it."""

    def __post_init__(self) -> None:
        """Check that `value` is JSON, and hold it with arrays as tuples, so it cannot be changed through a reference to what was given. Raises `TypeError` for a value that is not JSON."""
        refined, problems = refine_json(self.value, ())
        if len(problems) != 0:
            msg = f"ConstantFillValue holds JSON, got {self.value!r}: {problems[0].message}"
            raise TypeError(msg)
        object.__setattr__(self, "value", refined)

    def __call__(self, configuration: object, nested: object) -> JSONValue:
        """Return `value`, whatever the configuration and the nested declarations."""
        return self.value

    def __eq__(self, other: object) -> bool:
        """Whether `other` is a `ConstantFillValue` whose value is written the same way."""
        return isinstance(other, ConstantFillValue) and json_text(self.value) == json_text(
            other.value
        )

    def __hash__(self) -> int:
        """The hash of the value as written."""
        return hash(json_text(self.value))


@dataclass(frozen=True, slots=True)
class _Defaults:
    """What an absent member of a configuration means, by key. It is a value and not a closure, as `ConstantFillValue` is. Two of the same class compare equal, and hash equal, when their defaults are written the same way and in the same order, so `0` and `False` are two defaults. Two equal values therefore give the same result for a configuration, down to the order of its members."""

    defaults: tuple[tuple[str, JSONValue], ...] = field(compare=False)
    texts: tuple[tuple[str, str], ...] = field(init=False)
    """Each key with its default as JSON text, in the order of `defaults`. It is derived from `defaults` when the value is built, so it always agrees with them, and comparing, hashing or calling the value does not encode a default again."""

    def __post_init__(self) -> None:
        """Check that each default is a JSON scalar, and write it as JSON text. Raises `TypeError` for any other default, however the value is built."""
        for key, value in self.defaults:
            if not (value is None or type(value) in (str, int, float, bool)):
                msg = (
                    f"a declared default takes a string, a number, a boolean or null for "
                    f"{key!r}, got {value!r}"
                )
                raise TypeError(msg)
        texts = tuple((key, json_text(value)) for key, value in self.defaults)
        object.__setattr__(self, "texts", texts)


class _WithoutDefaults(_Defaults):
    __slots__ = ()

    def __call__(self, configuration: T) -> T:
        """Return `configuration` without each member that is written with its default."""
        written = cast("Mapping[str, JSONValue]", configuration)
        redundant = [
            key for key, text in self.texts if key in written and json_text(written[key]) == text
        ]
        if len(redundant) == 0:
            return configuration
        return cast("T", {key: value for key, value in written.items() if key not in redundant})


class _WithDefaults(_Defaults):
    __slots__ = ()

    def __call__(self, configuration: T) -> T:
        """Return `configuration` with each absent member written with its default. A configuration that already starts with every such member, in the order of the defaults, is returned as it is, so the caller can tell that nothing was written."""
        written = cast("Mapping[str, JSONValue]", configuration)
        if len(written) >= len(self.defaults) and all(
            key == default for key, (default, _) in zip(written, self.defaults, strict=False)
        ):
            return configuration
        return cast("T", {**dict(self.defaults), **written})


def without_defaults(**defaults: JSONValue) -> Callable[[T], T]:
    """Return a `canonical` that removes each member written with the value its absence means.

    Each keyword names a member of the configuration and gives the value
    that an absent member means. A configuration that writes that value
    and one that leaves the member out describe the same thing, so the
    canonical form leaves it out: `without_defaults(checksum=False)` reads
    `{"level": 3, "checksum": False}` as `{"level": 3}`. A value is
    compared as JSON, so `0` is not `False`. A default is a string, a
    number, a boolean or null.
    """
    return _WithoutDefaults(tuple(defaults.items()))


def with_defaults(**defaults: JSONValue) -> Callable[[T], T]:
    """Return a `canonical` that writes each absent member with the value its absence means.

    This is `without_defaults` the other way round, for a format whose
    writers write every member: `with_defaults(level=1)` reads `{}` as
    `{"level": 1}`. The members that have a default come first, in the
    order the defaults are given, and then every other member as written.
    A configuration that is already written that way is returned as it
    is, and a `canonical` that returns what it received is not checked
    again. A default is a string, a number, a boolean or null.
    """
    return _WithDefaults(tuple(defaults.items()))


_DECLARATION_KINDS: Final[dict[TypeAliasType, type[Definition[Any]]]] = {}
"""Maps each declaration alias to the kind that a member annotated with it is read as. Each kind adds its aliases when its class is built."""


@dataclass(frozen=True, kw_only=True, slots=True)
class Definition(Generic[C]):
    """One extension's metadata as JSON: its name, its configuration TypedDict, and its rules.

    `configuration` is the TypedDict, and so it is the single source
    of the JSON. The checker is compiled from it, it is the static type of
    a checked configuration, and a document's author writes to it. It is
    interpreted as the typing spec defines a TypedDict: `total`,
    `Required`, `NotRequired`, `closed` and `extra_items` mean what they
    mean to a type checker. It also declares how keys it does not declare
    are handled. With `closed=True`, such a key is a problem, reported and
    left out. With `extra_items=`, such a key must have that type. With
    `closed=False`, anything is allowed. `rules` yields each violation of
    the spec it finds in a configuration of that type. It receives only a
    configuration that has passed the check: it contains only what the
    TypedDict admits, each member is within the bounds its type declares,
    and the nested declarations are passed as the scope read them (for example, a
    struct's field types). The nested declarations are empty when no scope read
    the configuration. `read_configuration` runs both steps, for a caller
    that has JSON.

    Each function receives the configuration as a read-only view, not a
    `dict`. `copy.deepcopy` and `json.dumps` reject this view. A function
    that simplifies a spelling must build a new mapping, such as
    `{**configuration}` without the member, instead of editing its input.

    `canonical` is where two spellings of the configuration that mean the
    same thing are reduced to one.

    A definition built by hand rejects inputs it could not read with: a
    `configuration` that is not a TypedDict, that does not declare how
    undeclared keys are handled, or that has a member no checker reads
    (the error names the member); and a `name` or rules of the wrong type.
    """

    _is_kind: ClassVar[bool] = False
    """Whether this class is a kind, which is what a scope files definitions by. Set by `class Kind(Definition, kind=True, format=3)`.

    Read from the class's own namespace and never inherited: a subclass of
    a kind is a definition of that kind, and does not declare `kind`.
    """
    _format: ClassVar[Literal[2, 3] | None] = None
    """The Zarr format of the documents that contain declarations of this kind. It is declared with the kind and inherited by its definitions, and it sets the format a scope reads."""
    label: ClassVar[str] = "definition"
    """The name of the kind in error messages, for example "codec"."""
    declaration_aliases: ClassVar[tuple[TypeAliasType, ...]] = ()
    """The declaration aliases used to annotate a configuration member that holds a declaration of this kind. For a codec: `ZarrV3CodecDeclaration` and `ZarrV3StaticCodecDeclaration`."""

    name: str
    """The name the metadata uses. A scope files the definition under this name."""
    configuration: type[C]
    """The configuration TypedDict."""
    rules: Callable[[C, Nested], Iterable[ValidationProblem]] = no_rules
    """The spec violations in a well-typed configuration and its nested declarations, located in the configuration."""
    canonical: Callable[[C], C] = unchanged
    """A well-typed, allowed configuration in its simplest equivalent spelling.

    This handles only the definition's own members. `canonicalize` puts
    each nested declaration in its own canonical form, because it knows the
    location of each one.
    """

    @classmethod
    def _name_problem(cls, name: str, at: Loc) -> ValidationProblem | None:
        """The problem to report at `at` when no document of the format may use `name` for a declaration of this kind; None when it may. For Zarr v3, a name may be used when it is a valid extension name under the spec."""
        return name_problem(name, at)

    @classmethod
    def _well_named(cls, name: str) -> bool:
        """Whether a document of the format may use `name` for a declaration of this kind, as decided by `_name_problem`."""
        return cls._name_problem(name, ()) is None

    @classmethod
    def _filed_under(cls, name: str) -> tuple[str | None, dict[str, JSONValue] | None]:
        """Interpret a name used in a document: return the name its definition is filed under, and the configuration encoded in the name.

        By default a name is filed as itself and encodes nothing:
        `(name, None)`. A kind whose names encode configuration overrides
        this. For example, the v3 data type `r16` is filed under `r*` with
        `{"bits": 16}`. A name that no document uses, and that exists only
        to file a definition, returns `(None, None)`.
        """
        return name, None

    def _carrying_name(self, configuration: Mapping[str, JSONValue]) -> str | None:
        """The name that encodes `configuration` for this definition. This is the inverse of `filed_under`: `r16` for `r*` with `{"bits": 16}`. None when this definition's names encode nothing."""
        return None

    @classmethod
    def _named_configuration(
        cls, value: object
    ) -> tuple[str | None, Mapping[str, object] | None, Problems]:
        """Split `value` (a declaration as a document of the format writes it) into `(name, configuration, problems)`, as the module-level `named_configuration` does for a v3 declaration."""
        return named_configuration(value)

    @classmethod
    def _envelope_problems(cls, value: object, loc: Loc = ()) -> Problems:
        """Every reason `value`, a declaration at `loc`, is not a valid envelope for a declaration of this kind in this format, located in the declaration. The contents of the configuration are not checked. Depth is counted from the root, where `loc` places the declaration."""
        return envelope_problems(value, loc, allow_must_understand_false=False)

    @classmethod
    def _envelope_json(cls, name: str, configuration: Mapping[str, JSONValue]) -> JSONValue:
        """A declaration with `name` and `configuration`, as a document of the format writes it, in the shortest form every reader accepts. For v3 this is an object."""
        if len(configuration) != 0:
            return {"name": name, "configuration": configuration}
        return {"name": name}

    @classmethod
    def _unclaimed_json(
        cls, json: JSONValue, name: str, configuration: Mapping[str, JSONValue]
    ) -> JSONValue:
        """A declaration of this kind that no definition claims, as a document writes it: `json` is the declaration as written. By default the name and configuration go in the envelope every reader accepts, as for a declaration a definition read."""
        return cls._envelope_json(name, configuration)

    @classmethod
    def _refined(
        cls, data: object, loc: Loc, definition: Definition[Any] | None
    ) -> tuple[JSONValue | UNSET, Problems]:
        """`data`, a declaration of this kind at `loc`, as the JSON a reading of it holds (`UNSET` when it is not JSON), and every problem that keeps a definition from reading it at all. `definition` is the definition that claims the declaration, if any.

        By default nothing keeps a declaration from being read. What it may
        hold is decided by the checks that read it, each by its annotation:
        its envelope's, then its definition's configuration, or `_unread`
        when nothing claims it. Each runs on the declaration as written
        when it is not JSON, so every problem is reported.
        """
        refined, found = refine_json(data, loc)
        return (UNSET if len(found) != 0 else refined), ()

    @classmethod
    def _not_json(cls, data: object, loc: Loc) -> Problems:
        """Every reason `data`, a declaration of this kind at `loc`, is not JSON, as `_refined` finds them."""
        return refine_json(data, loc)[1]

    @classmethod
    def _unread(cls, data: object, json: JSONValue | UNSET, loc: Loc) -> Problems:
        """Every problem of `data`, a declaration of this kind at `loc` that no definition reads, beyond its envelope's: its configuration must be JSON, as `JSONValue` says. `json` is the declaration as `_refined` refined it. A declaration is also unread when it has no name a definition could claim, and its configuration is checked all the same."""
        if json is not UNSET:
            # The whole declaration is JSON, so its configuration is.
            return ()
        name, given, _ = cls._named_configuration(data)
        if name is None and is_object(data) and isinstance(data.get("configuration"), Mapping):
            # Without a name, the envelope is not split. Its configuration
            # is still where this envelope says a configuration is. A kind
            # with another envelope (an extension field, a v2 dtype or
            # codec) does not get here: it overrides this check, or refuses
            # a declaration that is not JSON before any check of it runs.
            given = cast("Mapping[str, object]", data["configuration"])
        if given is None:
            return ()
        return _in_document(cls, loc, True, refine_json(given, cls._in_configuration(loc, ()))[1])

    @classmethod
    def _undeclared_parts(cls, family: str, name: str, keys: Sequence[str]) -> str:
        """The message for `name`, a name filed under `family` that encodes the configuration members `keys`, which the definition does not declare. For a kind whose names encode configuration; by default the message names the keys."""
        return (
            f"expected a name that {family!r} reads, got {shown(name)}, which encodes "
            f"{said(keys)} that it does not declare"
        )

    @classmethod
    def _in_configuration(cls, loc: Loc, place: Loc) -> Loc:
        """The location in the document of `place`, a location in the configuration of a declaration at `loc`: under `configuration` for v3, or under the declaration itself for a format that writes the parameters next to the name. `place` is `()` for the configuration itself."""
        return (*loc, "configuration", *place)

    @classmethod
    def _name_loc(cls, loc: Loc) -> Loc:
        """The location of the name of a declaration at `loc` that is written as an object: under `name` for v3."""
        return (*loc, "name")

    @classmethod
    def _alias_problems(
        cls, alias: TypeAliasType, definition: Definition[Any], loc: Loc
    ) -> Problems:
        """The problems with using `definition` in a member annotated with `alias`, one of this kind's `declaration_aliases`. Empty by default.

        A kind with an alias that admits only some of its definitions
        overrides this. For example, `ZarrV3StaticCodecDeclaration` admits only
        codecs of static size.
        """
        return ()

    def __init_subclass__(
        cls, *, kind: bool = False, format: Literal[2, 3] | None = None, **kwargs: object
    ) -> None:
        """Register a subclass. `kind=True` declares a kind, with the Zarr `format` of the documents that contain its declarations. This marks the class but not its subclasses, as `typing.Protocol` and SQLAlchemy's `__abstract__` do."""
        # Use the explicit form, not bare `super()`. A dataclass with slots
        # is rebuilt, and the cell that bare `super()` reads refers to the
        # discarded class.
        super(Definition, cls).__init_subclass__(**kwargs)
        # A dataclass with slots is built twice. The second build has no
        # class keywords but reuses the first class's namespace, and the
        # last class built is the one used to read documents. So the mark is
        # kept in the namespace, and the aliases are registered last.
        if kind:
            if format not in (2, 3):
                msg = (
                    f"{cls.__name__}: a kind declares the Zarr format its declarations belong to, "
                    f"format=2 or format=3, got {format!r}"
                )
                raise TypeError(msg)
            cls._is_kind = True
            cls._format = format
        elif format is not None:
            msg = f"{cls.__name__}: only a kind declares a format; a definition of a kind has its kind's"
            raise TypeError(msg)
        for alias in cls.__dict__.get("declaration_aliases", ()):
            _DECLARATION_KINDS[alias] = cls

    def __post_init__(self) -> None:
        refusal = _malformed(self) or self._refusal()
        if refusal is not None:
            raise TypeError(refusal)
        kind = kind_of(self)
        try:
            _vet(self.configuration, None if kind is None else format_of(kind))
        except TypeError as error:
            msg = f"{self.name!r}: {error}"
            raise TypeError(msg) from error

    def __repr__(self) -> str:
        # Keep this short, because readings that contain definitions show
        # them. A full repr would show every function the definition holds,
        # with its address.
        return f"{type(self).__name__}(name={self.name!r})"

    def _refusal(self) -> str | None:
        """A description of what is wrong with the attributes a kind adds; None if nothing is wrong, or if the kind adds no attributes."""
        return None

    @property
    def requires_configuration(self) -> bool:
        """Whether a document must include a configuration, meaning the TypedDict has a required key."""
        return len(typeddict_keys(self.configuration).required) != 0

    def _check_configuration(self, value: object, loc: Loc = ()) -> tuple[C | None, Problems]:
        """Type-check `value` as this definition's configuration, and check the envelope of each nested declaration.

        `zarr_metadata.typed_json.check` does only the type check. This
        method also checks the envelope of each declaration that a
        member holds.
        """
        configuration, problems = _configuration_checked(value, self.configuration, loc)
        return configuration, with_input(problems, value, loc)

    def read_configuration(self, value: object, loc: Loc = ()) -> tuple[C | None, Problems]:
        """Type-check `value`, then check it with the rules. Return the configuration if it is valid, and every problem.

        The rules run only on a configuration that passed the type check,
        including its bounds, and whose nested declarations are well formed. Such
        a configuration contains only what its TypedDict admits. So a rule
        never receives a member of the wrong type, a member out of bounds,
        or a member the type does not allow. No scope reads the nested
        declarations here, so the rules see none of them as read. A rule about a
        nested declaration (for example, a struct field whose type has values of
        varying size) finds nothing to check. `resolve` reads the declaration in a
        scope and runs every rule.
        """
        configuration, problems = self._check_configuration(value, loc)
        if configuration is None:
            return None, problems
        refused = ruled(self, lambda: self.rules(read_only(configuration), _nothing_nested()), loc)
        return (configuration if len(refused) == 0 else None), (
            *problems,
            *with_input(refused, value, loc),
        )


def _malformed(definition: Definition[Any]) -> str | None:
    """A description of what makes a hand-built definition unusable, checked before its configuration is examined; None if it is usable."""
    name = cast("object", definition.name)
    if not isinstance(name, str):
        return f"a definition's name is a string, got {name!r}"
    for attribute in _function_attributes(type(definition)):
        value = getattr(definition, attribute)
        if not callable(value):
            return f"{name!r}: {attribute} is a function, got {value!r}"
    kind = type(definition)
    filed, _ = kind._filed_under(name)
    bad = None if filed is None else kind._name_problem(name, ())
    if bad is not None:
        return (
            f"{name!r}: {bad.message}, so no document names it, and nothing would ever read "
            "with this definition"
        )
    return None


@functools.cache
def _function_attributes(kind: type[Definition[Any]]) -> tuple[str, ...]:
    """The attributes `kind` declares as functions: each attribute whose annotation is a `Callable`."""
    return tuple(
        attribute
        for attribute, annotation in get_type_hints(kind).items()
        if get_origin(annotation) is Callable
    )


def filed_under(
    kind: type[Definition[Any]], name: str
) -> tuple[str | None, dict[str, JSONValue] | None]:
    """Interpret a name used in a document: return the name its definition is filed under, and the configuration encoded in the name.

    A name is filed as itself and encodes nothing, except for raw bits:
    the data type `r16` is filed under `r*` and encodes `{"bits": 16}`.
    `r*` itself is filed under nothing, `(None, None)`, because no document
    uses it.
    """
    return kind._filed_under(name)


@dataclass(frozen=True, kw_only=True, slots=True, repr=False)
class WithFillValue(Definition[C]):
    """A definition of a type whose arrays have a fill value: the fill value's JSON shape, the rules for it, and its canonical spelling.

    This is not a kind. The data type kind of each format derives from it,
    so `fill_value_problems` can check a fill value for either format.

    `fill_value` is the JSON shape of a fill value, as an annotation. The
    checker reads it the same way it reads a configuration's members,
    including any range. `fill_value_rules` yields the spec violations in
    a fill value of that shape that the type cannot express. It receives
    the configuration, the nested declarations as the scope read them, and the
    typed fill value. `fill_value_canonical` writes a fill value without
    problems in the single canonical spelling of its value. So two fill
    values are the same value of the type exactly when their canonical
    spellings are written the same way. `fill_value_default` gives the
    fill value of an array whose document is built without one, as the
    models' `create_default` builds it. It receives the configuration and
    the nested declarations, and returns `UNSET` when the type has none.
    `fill_value_named` writes each non-finite number in a fill value of
    that shape (`NaN`, `Infinity` or `-Infinity`, which JSON text holds
    only as a bare token) as the type writes it, such as a float's `NaN`
    as `"NaN"`. It receives the same arguments as the rules, and returns
    `UNSET` when the fill value holds no such number.
    """

    fill_value: object = JSONValue
    """The JSON shape of a fill value, as an annotation, such as `Int8FillValue`."""
    fill_value_rules: Callable[[C, Nested, Any], Iterable[ValidationProblem]] = no_rules
    """The spec violations in a fill value of that shape, located in the fill value."""
    fill_value_canonical: Callable[[C, Nested, Any], JSONValue] = fill_value_as_written
    """A fill value without problems, in the single canonical spelling of its value."""
    fill_value_default: Callable[[C, Nested], JSONValue | UNSET] = no_fill_value_default
    """The fill value of an array built without one, such as `0` for `int8`; `UNSET` when the type has none."""
    fill_value_named: Callable[[C, Nested, Any], JSONValue | UNSET] = no_fill_value_named
    """A fill value of that shape with each non-finite number written as the type writes it; `UNSET` when it holds none."""

    def _refusal(self) -> str | None:
        try:
            _fill_value_parser(self.fill_value)
        except TypeError as error:
            return f"{self.name!r}: fill_value: {error}"
        return None


@functools.cache
def _fill_value_parser(annotation: object) -> Parser:
    """The checker for a fill value's JSON shape, compiled once. Raises `TypeError` naming any part that no checker reads, or any declaration in it."""
    return parser(annotation, _no_declaration)


def kind_of(definition: object) -> type[Definition[Any]] | None:
    """The kind of `definition`: the nearest class in its MRO declared with `kind=True`. None for a definition with no kind, which no scope can file, and for a value that is not a definition."""
    return _kind_of_class(type(definition))


@functools.lru_cache(maxsize=256)
def _kind_of_class(cls: type[object]) -> type[Definition[Any]] | None:
    """`kind_of` for a definition of class `cls`. It walks the MRO once per class. The cache is bounded, so a class created on each call is not kept forever."""
    return next((base for base in cls.__mro__ if _declares_kind(base)), None)


def format_of(kind: type[Definition[Any]]) -> Literal[2, 3]:
    """The Zarr format of the documents that contain declarations of `kind`, as declared by the kind. Raises `TypeError` for a class that is not a kind."""
    found = as_kind(kind)._format
    if found is None:  # a kind cannot be declared without one
        msg = f"{kind!r} declares no format"
        raise TypeError(msg)
    return found


def _declares_kind(cls: type[object]) -> TypeGuard[type[Definition[Any]]]:
    """Whether `cls` itself was declared with `kind=True`. The mark is read from the class's own namespace, which a subclass does not share."""
    return vars(cls).get("_is_kind") is True and issubclass(cls, Definition)


@functools.lru_cache(maxsize=256)
def _kind_named(kind: object) -> type[Definition[Any]] | None:
    """The kind that `kind` refers to, with type arguments removed, or None. This is the cached lookup behind `as_kind`, run once per form of a kind (`CodecDefinition`, `CodecDefinition[Any]`), since a class is a kind by its declaration. The cache is bounded, so a class created on each call is not kept forever."""
    origin = get_origin(kind) or kind
    if isinstance(origin, type) and _declares_kind(origin):
        return origin
    return None


def as_kind(kind: object) -> type[Definition[Any]]:
    """The kind of metadata that `kind` refers to, with type arguments removed. Raises `TypeError` if it refers to no kind.

    A scope files definitions by kind, so a declaration is read as a kind
    (`CodecDefinition`, or `CodecDefinition[Any]`). It is never read as
    the base `Definition` or as a class that declares no kind, because
    nothing is filed under those, and a declaration read as one would never be
    checked.
    """
    try:
        found = _kind_named(kind)
    except TypeError:
        # The value is not hashable. No kind is unhashable.
        found = None
    if found is not None:
        return found
    msg = (
        f"{kind!r} is not a kind of metadata; read a declaration as one of the kinds of a format, "
        "such as CodecDefinition"
    )
    raise TypeError(msg)


def declaration_kind(annotation: object) -> type[Definition[Any]] | None:
    """The kind of declaration held by a member annotated with `annotation` (`CodecDefinition` for `ZarrV3CodecDeclaration`), or None if the member holds no declaration."""
    if not is_alias(annotation):
        return None
    return _DECLARATION_KINDS.get(annotation)


class Context(Protocol):
    """A scope: the definitions in scope while metadata of one Zarr format is read.

    This is what reading a declaration needs from a scope: the Zarr format of the
    documents it reads, and which definition of a kind claims a name.
    `ZarrV3Context` and `ZarrV2Context` implement it, each with one slot
    per kind of declaration its format has, and so does any other object that
    provides these two. `resolve` reads a declaration in any `Context`.
    """

    @property
    def zarr_format(self) -> Literal[2, 3]:
        """The Zarr format of the documents this scope reads."""
        ...

    def claimant(self, kind: type[D], name: str) -> D | None:
        """The definition of `kind` in scope that reads `name` (a name as a document uses it), or None if there is none."""
        ...


@dataclass(frozen=True, slots=True)
class _NestedDeclaration:
    """A declaration that the check found in a configuration or a document: its location, its kind, and its JSON.

    The checker returns this in place of the JSON wherever a declaration alias
    appears. `_typed` collects each one, and its caller puts its JSON back. It is
    carried in the value instead of being recorded separately, so a union
    branch that did not match leaves nothing behind.
    """

    loc: Loc
    kind: type[Definition[Any]]
    json: JSONValue | UNSET
    """The declaration as JSON, as its kind refines it (`_refined`); `UNSET` when it is not JSON."""
    alias: TypeAliasType
    """Whether the member that holds it accepts only codecs of static size."""
    written: object
    """The declaration as written."""
    problems: Problems
    """Every problem that keeps a definition from reading the declaration at all, as its kind finds them (`_refined`), located in the input."""


class _DeclarationParser:
    """The parser of a member that holds a declaration: it refines the declaration where it sits, as its kind refines declarations, and passes it on. The declaration itself is never a problem of the member's type: whoever reads it (`check` without a scope, `resolve` with one) checks it and reports what it finds."""

    def __init__(self, kind: type[Definition[Any]], alias: TypeAliasType) -> None:
        self.kind = kind
        self.alias = alias

    def __call__(self, value: object, loc: Loc) -> Parsed:
        refined, found = self.kind._refined(value, loc, None)
        return _NestedDeclaration(loc, self.kind, refined, self.alias, value, found), ()


def _declaration(annotation: object) -> Parser | None:
    """The one checker shape that this module defines: a member that holds a declaration."""
    kind = declaration_kind(annotation)
    if kind is None or not is_alias(annotation):
        return None
    return _DeclarationParser(kind, annotation)


def _vetting(annotation: object) -> Parser | None:
    """`_declaration`, but rejecting annotations that a definition's configuration cannot contain and still be read.

    A member typed with the envelope's own TypedDict
    (`ZarrV3DeclarationJSON`) is checked as plain JSON, so its name would
    never be mapped to a definition and its configuration would never be
    checked. A TypedDict that does not declare how undeclared keys are
    handled is open, so an undeclared key would never be reported.
    """
    if annotation is ZarrV3NamedConfigJSON:
        msg = (
            "a member typed ZarrV3DeclarationJSON checks as plain JSON, and is never read as "
            "a declaration; annotate it with the declaration alias of its kind: "
            + ", ".join(alias.__name__ for alias in _DECLARATION_KINDS)
        )
        raise TypeError(msg)
    if (
        isinstance(annotation, type)
        and is_typeddict(annotation)
        and not typeddict_keys(annotation).declared
    ):
        msg = (
            f"{annotation.__name__} says nothing of the keys it does not declare, so it is "
            "open, and such a key would go unreported; declare it closed=True, or "
            "extra_items= for what such a key holds, or closed=False to take any, "
            "on a typing_extensions.TypedDict"
        )
        raise TypeError(msg)
    return _declaration(annotation)


def _no_declaration(annotation: object) -> Parser | None:
    """A leaf checker that rejects a declaration alias. A fill value is a value of its data type and never contains a declaration."""
    if is_alias(annotation) and declaration_kind(annotation) is not None:
        name = annotation.__name__
        msg = f"{name} holds a declaration, and a fill value is a value of its data type"
        raise TypeError(msg)
    return None


@functools.cache
def _vet(configuration: type, zarr_format: int | None) -> None:
    """Reject a configuration that no definition of a kind of Zarr format `zarr_format` could read with, and say what is wrong with it."""
    if not is_typeddict(configuration):
        msg = (
            f"configuration is {configuration!r}; give the TypedDict the configuration's JSON takes"
        )
        raise TypeError(msg)

    def vetting(annotation: object) -> Parser | None:
        # A document of one format never holds a declaration of the other, so a
        # definition never reads one.
        kind = declaration_kind(annotation)
        if kind is not None and zarr_format is not None and format_of(kind) != zarr_format:
            msg = (
                f"a member typed {getattr(annotation, '__name__', annotation)} holds a declaration of "
                f"a Zarr v{format_of(kind)} document, which a definition of a v{zarr_format} "
                "declaration never reads"
            )
            raise TypeError(msg)
        return _vetting(annotation)

    vetting(configuration)
    unread = unread_in(configuration, vetting)
    if unread is not None:
        # A constraint the checker does not read is one a rule checks.
        advice = "; check it in the definition's `rules`" if unread.constraint else ""
        msg = f"{unread.message}{advice}"
        raise TypeError(msg)


@dataclass(frozen=True, slots=True)
class _Checker:
    """A TypedDict's checker, compiled once, and whether a value of the TypedDict can contain a nested declaration."""

    parse: Parser
    nests: bool


class _Meeting:
    """The leaf of a checker: `_declaration`, recording whether the annotation it compiles holds a declaration anywhere."""

    def __init__(self) -> None:
        self.met = False

    def __call__(self, annotation: object) -> Parser | None:
        found = _declaration(annotation)
        self.met = self.met or found is not None
        return found


@functools.cache
def _checker(shape: type) -> _Checker:
    """The checker for a TypedDict, compiled once. Raises `TypeError` naming any part that no checker reads."""
    meeting = _Meeting()
    parse = parser(shape, meeting)
    return _Checker(parse, meeting.met)


@functools.cache
def _declaring(shape: type) -> frozenset[str]:
    """The members of `shape`, a TypedDict, whose values may hold a declaration, so a search for declarations walks only these."""
    held: set[str] = set()
    for key, (annotation, _) in typeddict_keys(shape).members.items():
        meeting = _Meeting()
        parser(annotation, meeting)
        if meeting.met:
            held.add(key)
    return frozenset(held)


def _typed(
    shape: type, value: object, loc: Loc
) -> tuple[object, Problems, tuple[_NestedDeclaration, ...]]:
    """Check `value` as `shape`, leaving each nested declaration where the checker found it. Return the typed value, every problem, and the nested declarations in order."""
    checker = _checker(shape)
    typed, found = checker.parse(value, loc)
    if not checker.nests:
        return typed, found, ()
    nested: list[_NestedDeclaration] = []
    _collect(typed, nested)
    return typed, found, tuple(nested)


def _collect(value: object, nested: list[_NestedDeclaration]) -> None:
    """Append to `nested` each nested declaration that the checker returned inside `value`, in order."""
    if isinstance(value, _NestedDeclaration):
        nested.append(value)
    elif is_tuple(value):
        for entry in value:
            _collect(entry, nested)
    elif is_object(value):
        for entry in value.values():
            _collect(entry, nested)


def _as_written(declaration: _NestedDeclaration) -> JSONValue:
    """A nested declaration restored as it was written: None when it is not JSON, which reading it reports."""
    return None if declaration.json is UNSET else declaration.json


def _envelope_keys_only(declaration: _NestedDeclaration) -> JSONValue:
    """A nested declaration restored as it was written, except for the members its envelope TypedDict does not declare. Those are reported and left out, in the same way the checker leaves out a key that a closed TypedDict does not declare."""
    if not isinstance(declaration.json, Mapping):
        return _as_written(declaration)
    envelope = cast("Mapping[str, JSONValue]", declaration.json)
    return {key: value for key, value in envelope.items() if key in ENVELOPE_KEYS}


def _put_back(
    value: object,
    put: Callable[[_NestedDeclaration], JSONValue],
    nested: Sequence[_NestedDeclaration],
) -> object:
    """Replace each of `nested` (the declarations the checker returned inside `value`) with the result of `put`. Return `value` unchanged when there are none."""
    if len(nested) == 0:
        return value
    return _putting_back(value, put)


def _putting_back(value: object, put: Callable[[_NestedDeclaration], JSONValue]) -> object:
    """`_put_back` for a value that contains nested declarations: a recursive walk."""
    if isinstance(value, _NestedDeclaration):
        return put(value)
    if is_tuple(value):
        return tuple(_putting_back(entry, put) for entry in value)
    if is_object(value):
        return {key: _putting_back(entry, put) for key, entry in value.items()}
    return value


def _usable(problems: Sequence[ValidationProblem]) -> bool:
    """Whether a value with these problems can still be read. An unknown key is allowed. Any other problem is not."""
    return all(found.kind == "unknown_key" for found in problems)


def read_only(configuration: C) -> C:
    """`configuration` in the form a definition's functions receive it: a read-only view of the declaration's own configuration, so a function that assigns a member fails.

    This function makes only the top-level members read-only. The value a
    member holds (for example, an object in a struct's `fields`) is passed
    as is. While a configuration is being read, that value can be mutable,
    and a function that writes into it changes the configuration. An
    accepted declaration's configuration is already read-only at every level.
    """
    return cast("C", MappingProxyType(cast("Mapping[str, JSONValue]", configuration)))


def asked(definition: Definition[Any], what: str, ask: Callable[[], T], at: Loc | None = None) -> T:
    """Return the result of `ask`, which calls the function `what` of `definition`.

    A definition's functions are the extension author's code. If one
    raises an error, a note is added that says which definition's
    function raised it and, when known, where the reader was reading.
    """
    try:
        return ask()
    except Exception as error:
        error.add_note(_raised_by(definition, what, at))
        raise


def _raised_by(definition: Definition[Any], what: str, at: Loc | None) -> str:
    """The note added to an error raised by the function `what` of `definition`: which definition's function raised it and, when known, where the reader was reading."""
    where = "" if at is None else f", reading {at!r}"
    return f"raised by the {what} of {definition.name!r}{where}"


def ruled(
    definition: Definition[Any], ask: Callable[[], Iterable[ValidationProblem]], at: Loc
) -> Problems:
    """The problems found by `ask`, which calls `definition`'s rules, located under `at`.

    Rules are the extension author's code. Their output is checked to have
    the declared type. If they raise an error, a note is added that says
    which definition's rules raised it and where they were reading.
    """
    try:
        found = tuple(cast("Iterable[object]", ask()))
    except Exception as error:
        error.add_note(_raised_by(definition, "rules", at))
        raise
    if len(found) == 0:
        return ()
    for item in found:
        if not isinstance(item, ValidationProblem):
            msg = f"{definition.name!r}: its rules yield ValidationProblem values, got {item!r}"
            raise TypeError(msg)
    return _located(at, cast("tuple[ValidationProblem, ...]", found))


def _located(prefix: Loc, problems: Iterable[ValidationProblem]) -> Problems:
    """`problems`, each located under `prefix`. The input may be lazy, because a kind's `_envelope_problems` may return an iterator."""
    found = tuple(problems)
    if len(found) == 0:
        return ()
    return tuple(dataclasses.replace(each, loc=(*prefix, *each.loc)) for each in found)


def _as_read(declaration: _NestedDeclaration) -> object:
    """A nested declaration as it is read: its JSON, or as written when it is not JSON."""
    return declaration.written if declaration.json is UNSET else declaration.json


def _envelope(declaration: _NestedDeclaration) -> Problems:
    """The problems with a nested declaration's envelope, located at the declaration; for a declaration its kind does not read at all, the problems that keep it from being read."""
    if len(declaration.problems) != 0:
        return declaration.problems
    found = declaration.kind._envelope_problems(_as_read(declaration), declaration.loc)
    return _located(declaration.loc, found)


def _unread_problems(declaration: _NestedDeclaration) -> Problems:
    """Every problem with a nested declaration that no scope reads: its envelope's, and its configuration's as its kind checks an unread one (`_unread`)."""
    if len(declaration.problems) != 0:
        return declaration.problems
    unread = declaration.kind._unread(_as_read(declaration), declaration.json, declaration.loc)
    return _explained(
        declaration.kind,
        declaration.written,
        declaration.json,
        declaration.loc,
        (*_envelope(declaration), *unread),
    )


def _moved(declaration: _NestedDeclaration, loc: Loc) -> _NestedDeclaration:
    """`declaration`, with it and the reasons it is not JSON located at `loc`."""
    problems = tuple(
        dataclasses.replace(each, loc=(*loc, *each.loc[len(declaration.loc) :]))
        for each in declaration.problems
    )
    return dataclasses.replace(declaration, loc=loc, problems=problems)


def _configuration_checked(
    value: object, shape: type[T], loc: Loc = ()
) -> tuple[T | None, Problems]:
    """Check `value` as `shape`, as `typed_json.check` does, and check the envelope of each nested declaration.

    A definition's `read_configuration` starts with this step. A member
    typed with a declaration alias holds a declaration, and its envelope is
    checked the same way as in a document. A `must_understand` of `false`
    is a problem of the configuration, and no value is returned. An extra
    member is an unknown key: it is reported and left out, and the value is
    still returned. This matches how the checker reports and leaves out a
    key that a closed TypedDict does not declare. The check refines `value`
    as it goes, so a part that is not JSON is reported where it sits,
    beside every other problem. No scope reads
    a nested declaration here, so its configuration is checked as an unread
    one (`_unread`).
    """
    typed, found, nested = _typed(shape, value, loc)
    problems = (
        *found,
        *(problem for declaration in nested for problem in _unread_problems(declaration)),
    )
    if not _usable(problems):
        return None, problems
    return cast("T", _put_back(typed, _envelope_keys_only, nested)), problems


@dataclass(frozen=True, slots=True)
class TypedDocument(Generic[T]):
    """A document as its TypedDict types it, before any scope reads its declarations and extension fields."""

    document: T | None
    """The members the TypedDict declares, refined, as the TypedDict: every required member is there, and each member holds what its annotation says, up to what a declaration's envelope holds (below).

    None when the document is not that: a member has a problem of its type,
    or holds a declaration that is not JSON (a value in it has no JSON
    type, or is nested past the depth limit), has no name, or has a
    configuration that is not an object (`_named`). So a check that compares
    one member with another reads a typed document, or does not run, as a
    definition's `rules` run only on a configuration that typed.

    What else a declaration's envelope holds (a `must_understand` that is
    not a boolean, a key the envelope does not declare) is not checked here:
    the scope's reading of the declaration reports it. A check that reads
    the typed document reads each declaration as the scope read it, not
    from here.
    """
    declarations: tuple[_NestedDeclaration, ...]
    """Each declaration held by a member that has no problem of its type, in order, located in the input. They are there whether or not `document` is None, so each is read on its own."""
    extension_fields: dict[str, object]
    """Each member the TypedDict does not declare, by key, as written, for the scope to read."""
    problems: Problems
    """Every reason a member is not what its annotation says, located in the document."""


def typed_document(doc: Mapping[object, object], shape: type[T], at: Loc = ()) -> TypedDocument[T]:
    """Type `doc`, a document at `at`, as `shape`, its TypedDict: the first step of reading a document, before any scope reads its declarations and extension fields.

    The document is checked as any configuration is, by the checker its
    TypedDict compiles to, which refines each value where it reads it. So
    each member is checked on its own, a problem in one does not hide a
    problem in another, and nesting depth counts from the root of the
    input. Each declaration is passed on
    for a scope to read, as its kind refines it. A member an open
    TypedDict does not declare is an extension field: what it holds is for
    the definition in scope that claims its key, so it is passed on as
    written.

    The result holds the document as `shape` only when it is one
    (`TypedDocument.document`), so a check that needs two members takes
    the TypedDict and reads each member it declares as required.
    """
    keys = typeddict_keys(shape)
    extension_fields: dict[str, object] = {}
    declared: Mapping[object, object] = doc
    if not keys.closed:
        declared = {}
        for key, value in doc.items():
            if isinstance(key, str) and key not in keys.members:
                extension_fields[key] = value
            else:
                declared[key] = value
    typed, found = _checker(shape).parse(declared, at)
    problems = within(found, at)
    # A member with a problem comes back as written, at any depth, so only
    # the members that typed cleanly are searched for declarations. The
    # checker builds a new object unless the document is refused whole.
    wrong = {problem.loc[0] for problem in problems if len(problem.loc) != 0}
    kept = (
        {}
        if typed is declared
        else {
            key: value
            for key, value in cast("dict[str, object]", typed).items()
            if key not in wrong
        }
    )
    declaring = _declaring(shape)
    nested: list[_NestedDeclaration] = []
    members: dict[str, object] = {}
    for key, value in kept.items():
        if key in declaring:
            start = len(nested)
            _collect(value, nested)
            value = _put_back(value, _as_written, nested[start:])
        members[key] = value
    # With no problem, no member was left out, so `members` is the whole
    # document.
    sound = len(problems) == 0 and all(_named(declaration) for declaration in nested)
    return TypedDocument(
        cast("T", members) if sound else None, tuple(nested), extension_fields, problems
    )


def read_found(
    declaration: _NestedDeclaration, context: Context, at: Loc = ()
) -> tuple[ResolvedDeclaration[Any], Problems]:
    """Read `declaration`, which `typed_document` found in a document at `at`, in `context`, as `resolve` reads it, and check that the member's alias admits the definition that read it. The problems are located in the document.

    `typed_document` refined the declaration as its kind refines
    declarations, so it is read without being refined again.
    """
    resolved, found = resolve_refined(
        declaration.written,
        declaration.json,
        declaration.problems,
        declaration.kind,
        context,
        declaration.loc,
    )
    return resolved, within((*found, *_sized(declaration, resolved)), at)


def named_configuration(
    value: object,
) -> tuple[str | None, Mapping[str, object] | None, Problems]:
    """Split a declaration into `(name, configuration, problems)`.

    A declaration is a bare name, or an object that contains a name. A `None`
    name means the value is not a declaration at all. A `None`
    configuration means the bare spelling was used, or the key was left
    out. The only problem reported is a configuration that is present but
    not an object, at `("configuration",)`.
    """
    if isinstance(value, str):
        return value, None, ()
    if not is_object(value):
        return None, None, ()
    entry = value
    name = entry.get("name")
    if not isinstance(name, str):
        return None, None, ()
    if "configuration" not in entry:
        return name, None, ()
    configuration = entry["configuration"]
    if not isinstance(configuration, Mapping):
        return (
            name,
            None,
            problem(("configuration",), f"expected an object, got {shown(configuration)}"),
        )
    return name, cast("Mapping[str, object]", configuration), ()


def _nothing_nested() -> Nested:
    """The nested declarations of a declaration that contains no read declarations: an empty mapping."""
    return {}


@dataclass(frozen=True, slots=True, kw_only=True)
class AcceptedDeclaration(Generic[D]):
    """A declaration that a definition in scope read: the name it is written with, the definition, and the configuration the definition allowed.

    A problem with the envelope (an extra envelope member, a `must_understand` of
    `false`) is reported with the declaration, and the declaration is still read. The
    same applies to a problem in a nested declaration, which belongs to that
    nested declaration, as `nested` shows. Two declarations are equal when they read
    the same, however each was spelled, as compared by `declaration_key`. For
    example, `"bytes"` and `{"name": "bytes"}` are one declaration. So are a
    blosc with and without the `typesize` that `noshuffle` ignores, because
    the definition's `canonical` removes it. Equal declarations have equal
    hashes.
    """

    json: JSONValue
    """The declaration as written, refined (arrays as tuples). An envelope member it should not have is kept, and reported. It is not used for equality."""
    name: str
    """The name the declaration is written with, for example `"r16"`, even though its definition is filed under `r*`."""
    definition: D
    """The definition that read the declaration."""
    configuration: Mapping[str, JSONValue]
    """The configuration, type-checked and allowed by the rules. For raw bits, this is the configuration encoded in the name.

    Each nested declaration is written as that declaration's `to_json` writes it, so
    the configuration shows what was read, however it was spelled. For
    example, a shard's `"crc32c"` and `{"name": "crc32c"}` are the same
    index codec.
    """
    nested: Nested = dataclasses.field(default_factory=_nothing_nested)
    """The declarations in the configuration, each as the scope read it, keyed by location in the configuration.

    For example, a struct's field types are at `("fields", 0, "data_type")`
    and a shard's codecs are at `("codecs", 0)`. A definition's functions
    use this to inspect the declarations inside its own configuration.
    """
    read_as: type[Definition[Any]] = dataclasses.field(init=False, repr=False)
    """The kind of metadata the declaration was read as: the kind of its definition."""

    def __eq__(self, other: object) -> bool:
        if not is_declaration(other):
            return NotImplemented
        return declaration_key(self) == declaration_key(other)

    def __hash__(self) -> int:
        return hash(declaration_key(self))

    def __post_init__(self) -> None:
        # Check the annotations at runtime. A declaration built by hand (an
        # extension may do this) fails here, not later in a function that
        # trusts it.
        definition = cast("object", self.definition)
        kind = kind_of(definition)
        refusal = (
            f"a declaration read is read by a definition of a kind, got {definition!r}"
            if kind is None
            else _misread(definition, kind, self.name)
        )
        if refusal is not None:
            raise TypeError(refusal)
        object.__setattr__(self, "read_as", kind)
        # Everything the declaration returns is read-only at every level, so
        # nothing can change what it holds after a model computes its normal
        # form from it.
        object.__setattr__(self, "json", frozen(self.json))
        object.__setattr__(self, "configuration", frozen(self.configuration))
        object.__setattr__(self, "nested", MappingProxyType(dict(self.nested)))

    def __reduce__(self) -> tuple[Callable[..., AcceptedDeclaration[Any]], tuple[object, ...]]:
        # Read-only views cannot be pickled, so pickle the declaration from its constructor arguments.
        return _accepted_field, (
            copied(self.json),
            self.name,
            self.definition,
            copied(self.configuration),
            dict(self.nested),
        )

    def to_json(self) -> JSONValue:
        """The declaration as a document writes it, in a form every reader accepts. The configuration is as read, and the result shares no objects with the declaration.

        The envelope uses the shortest form every reader accepts. A data
        type with nothing to configure is written as its bare name, as core
        data types have been written since Zarr v3.0. Any other declaration is an
        object, `{"name": ...}`, because a Zarr v3.0 reader does not accept a
        bare name in `codecs`
        (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L585-L592).
        A name that encodes its configuration, as the raw bits name does, is
        written alone.
        """
        return copied(written_json(self))


@dataclass(frozen=True, slots=True, kw_only=True)
class UnclaimedDeclaration:
    """A declaration that nothing in scope claims: an extension that the scope does not check. Accepting such declarations is what keeps the format open.

    It is equal to another unclaimed declaration when both are of the same kind,
    have the same name, and a document writes the same JSON for both.
    Nothing in scope interprets the declaration, so it is compared as JSON text,
    as `declaration_key` defines.
    """

    json: JSONValue
    """The declaration as written, refined (arrays as tuples). It is not used for equality."""
    name: str
    """The name that nothing in scope claims."""
    read_as: type[Definition[Any]]
    """The kind of metadata the declaration was read as: the kind a claiming definition would have."""
    configuration: Mapping[str, JSONValue] = dataclasses.field(init=False)
    """The configuration as written, not checked; empty when no configuration is written."""

    def __eq__(self, other: object) -> bool:
        if not is_declaration(other):
            return NotImplemented
        return declaration_key(self) == declaration_key(other)

    def __hash__(self) -> int:
        return hash(declaration_key(self))

    def __post_init__(self) -> None:
        # Check the annotations at runtime. Remove type arguments from
        # `read_as`, as `resolve` does.
        object.__setattr__(self, "read_as", as_kind(self.read_as))
        name = cast("object", self.name)
        if not isinstance(name, str) or not self.read_as._well_named(name):
            msg = (
                "a declaration nothing in scope claims is named as a document names a "
                f"{self.read_as.label}, got {name!r}"
            )
            raise TypeError(msg)
        _, written, _ = self.read_as._named_configuration(self.json)
        configuration: Mapping[str, object] = {} if written is None else written
        object.__setattr__(self, "json", frozen(self.json))
        object.__setattr__(
            self, "configuration", frozen(cast("Mapping[str, JSONValue]", configuration))
        )

    def __reduce__(self) -> tuple[Callable[..., UnclaimedDeclaration], tuple[object, ...]]:
        # Read-only views cannot be pickled, so pickle the declaration from its constructor arguments.
        return _unclaimed_field, (copied(self.json), self.name, self.read_as)

    @property
    def definition(self) -> None:
        """The definition that read the declaration. Always None, because no definition read it."""
        return None

    @property
    def nested(self) -> Nested:
        """The nested declarations as the scope read them. Always empty, because nothing read the configuration."""
        return _nothing_nested()

    def to_json(self) -> JSONValue:
        """The declaration as a document writes it, sharing no objects with the declaration. The configuration is as written, in the envelope form every reader accepts, as `AcceptedDeclaration.to_json` writes it."""
        return copied(written_json(self))


@dataclass(frozen=True, slots=True, kw_only=True)
class RefusedDeclaration(Generic[D]):
    """A declaration that could not be read: it is not a declaration at all, not JSON, or rejected by the definition that claims its name. Its problems explain why."""

    json: JSONValue | UNSET
    """The declaration as written, refined (arrays as tuples). `UNSET` when it is not JSON, which no document can contain."""
    name: str | None
    """The name the declaration is written with; None when it has no name."""
    read_as: type[Definition[Any]]
    """The kind of metadata the declaration was read as."""
    definition: D | None = None
    """The definition that claims the name and rejected the declaration; None when nothing in scope claims it, or when the declaration has no name."""
    nested: Nested = dataclasses.field(default_factory=_nothing_nested)
    """The nested declarations, each as the scope read it; empty when the configuration was not checked against its TypedDict."""

    def __eq__(self, other: object) -> bool:
        if not is_declaration(other):
            return NotImplemented
        return declaration_key(self) == declaration_key(other)

    def __hash__(self) -> int:
        return hash(declaration_key(self))

    def __post_init__(self) -> None:
        # Check the annotations at runtime. Remove type arguments from
        # `read_as`, as `resolve` does.
        kind = as_kind(self.read_as)
        object.__setattr__(self, "read_as", kind)
        definition = cast("object", self.definition)
        refusal = None if definition is None else _misread(definition, kind, self.name)
        if refusal is not None:
            raise TypeError(refusal)
        if self.json is not UNSET:
            object.__setattr__(self, "json", frozen(self.json))
        object.__setattr__(self, "nested", MappingProxyType(dict(self.nested)))

    def __reduce__(self) -> tuple[Callable[..., RefusedDeclaration[Any]], tuple[object, ...]]:
        # Read-only views cannot be pickled, so pickle the declaration from its constructor arguments.
        return _refused_field, (
            UNSET if self.json is UNSET else copied(self.json),
            self.name,
            self.read_as,
            self.definition,
            dict(self.nested),
        )


ResolvedDeclaration = TypeAliasType(
    "ResolvedDeclaration",
    "AcceptedDeclaration[D] | UnclaimedDeclaration | RefusedDeclaration[D]",
    type_params=(D,),
)
"""One declaration as a scope read it: accepted by the definition that claims its name, unclaimed, or refused."""


# The three rebuild functions keep their `_field` names: a pickle looks them
# up by name, so renaming them would break existing pickles.
def _accepted_field(
    json: JSONValue,
    name: str,
    definition: Definition[Any],
    configuration: Mapping[str, JSONValue],
    nested: Nested,
) -> AcceptedDeclaration[Any]:
    """Rebuild an accepted declaration from its pickled arguments."""
    return AcceptedDeclaration(
        json=json, name=name, definition=definition, configuration=configuration, nested=nested
    )


def _unclaimed_field(
    json: JSONValue, name: str, read_as: type[Definition[Any]]
) -> UnclaimedDeclaration:
    """Rebuild an unclaimed declaration from its pickled arguments."""
    return UnclaimedDeclaration(json=json, name=name, read_as=read_as)


def _refused_field(
    json: JSONValue | UNSET,
    name: str | None,
    read_as: type[Definition[Any]],
    definition: Definition[Any] | None,
    nested: Nested,
) -> RefusedDeclaration[Any]:
    """Rebuild a refused declaration from its pickled arguments."""
    return RefusedDeclaration(
        json=json, name=name, read_as=read_as, definition=definition, nested=nested
    )


_DECLARATIONS: Final = (AcceptedDeclaration, UnclaimedDeclaration, RefusedDeclaration)
"""The three possible results of reading a declaration in a scope."""


def _misread(definition: object, kind: type[Definition[Any]], name: object) -> str | None:
    """A description of why `definition` cannot be the definition that read a declaration named `name` as a `kind`; None when it can."""
    if not isinstance(definition, kind):
        return f"a declaration read as a {kind.__name__} is read by one, got {definition!r}"
    filed = definition.name
    if not isinstance(name, str) or filed_under(kind, name)[0] != filed:
        return (
            f"a declaration named {name!r} is read by the definition filed under it, got {filed!r}"
        )
    return None


def declaration_key(declaration: ResolvedDeclaration[Any]) -> tuple[object, ...]:
    """The key that `==` and `hash` compare for a declaration. It represents what the declaration means, not how it was spelled.

    An accepted declaration is compared by the definition that read it, by its
    configuration in the definition's canonical spelling (as
    `canonical_of` writes it) as JSON text, and by the key of each nested
    declaration. An unclaimed declaration is compared by its kind, its name and the
    JSON a document writes for it, as JSON text, because nothing
    interprets it.
    A refused declaration is compared by what was written and by the definition
    that rejected it. So two declarations are equal when the parts a reader
    understands read the same, and the parts no reader interprets are
    written the same way.
    """
    if isinstance(declaration, AcceptedDeclaration):
        definition = cast("Definition[Any]", declaration.definition)
        configuration: JSONValue = dict(declaration.configuration)
        # Each nested declaration is compared by its own key, so its location is
        # cleared before the definition's `canonical` sees the rest, in the
        # same order as `canonical_declaration`. `canonical` simplifies only the
        # definition's own members.
        for loc in declaration.nested:
            configuration = _replaced(configuration, loc, None)
        view = read_only(cast("Mapping[str, JSONValue]", configuration))
        _, own = _spelled(definition, view)
        spelled = asked(definition, "canonical", lambda: json_text(cast("JSONValue", own)))
        return ("read", definition, spelled, _nested_key(declaration.nested))
    if isinstance(declaration, UnclaimedDeclaration):
        return (
            "unclaimed",
            declaration.read_as,
            declaration.name,
            json_text(written_json(declaration)),
        )
    return (
        "refused",
        declaration.read_as,
        declaration.name,
        declaration.definition,
        UNSET if declaration.json is UNSET else json_text(declaration.json),
        _nested_key(declaration.nested),
    )


def _nested_key(nested: Nested) -> tuple[tuple[Loc, tuple[object, ...]], ...]:
    """The key of each nested declaration, paired with its location, in the order of the locations.

    `nested` holds the declarations in the order the configuration writes
    them, and the order of the members of a JSON object means nothing.
    So the key is sorted by location, and a shard that writes
    `index_codecs` before `codecs` has the same key as one that writes
    them the other way round. The items of an array keep their order,
    since their locations are their indices.
    """
    return tuple(
        sorted(
            ((loc, declaration_key(inner)) for loc, inner in nested.items()),
            key=lambda item: _location_order(item[0]),
        )
    )


def _location_order(loc: Loc) -> tuple[tuple[bool, str | int], ...]:
    """A sort key for a location: a key of an object and an index of an array are never compared with each other."""
    return tuple((isinstance(step, str), step) for step in loc)


def document_json(declaration: ResolvedDeclaration[Any]) -> JSONValue | UNSET:
    """A declaration as a document writes it, using the declaration's own values: as `to_json` writes it, or as originally written for a refused declaration. `UNSET` for a refused declaration that was not JSON.

    A writer serializes this without changing it, so it is not copied.
    `to_json` is a copy of this.
    """
    if isinstance(declaration, RefusedDeclaration):
        return declaration.json
    return written_json(declaration)


def written_json(declaration: AcceptedDeclaration[Any] | UnclaimedDeclaration) -> JSONValue:
    """A declaration that a scope accepted or left unclaimed, as a document writes it. This is `document_json` for a declaration that is JSON."""
    kind = declaration.read_as
    if isinstance(declaration, UnclaimedDeclaration):
        return kind._unclaimed_json(declaration.json, declaration.name, declaration.configuration)
    if kind._filed_under(declaration.name)[1] is not None:
        return kind._envelope_json(declaration.name, {})
    return kind._envelope_json(declaration.name, declaration.configuration)


def declaration_locations(definition: Definition[Any], configuration: JSONValue) -> tuple[Loc, ...]:
    """The location of each declaration that `configuration` holds, where `definition`'s TypedDict types a member with a declaration alias, in order. `configuration` is JSON with arrays as tuples."""
    return tuple(found.loc for found in _typed(definition.configuration, configuration, ())[2])


def item_at(value: JSONValue, path: Loc) -> JSONValue | UNSET:
    """The item of `value` at `path`; `UNSET` when `path` does not lead into `value`."""
    for step in path:
        if isinstance(step, str):
            if not isinstance(value, Mapping) or step not in value:
                return UNSET
            value = value[step]
        else:
            if not isinstance(value, tuple) or not 0 <= step < len(value):
                return UNSET
            value = value[step]
    return value


Nested: TypeAlias = Mapping[Loc, ResolvedDeclaration[Any]]
"""The declarations in a configuration, each as the scope read it, keyed by location in the configuration."""


def is_declaration(value: object) -> TypeGuard[ResolvedDeclaration[Any]]:
    """Whether `value` is a declaration that a scope read: `AcceptedDeclaration`, `UnclaimedDeclaration` or `RefusedDeclaration`."""
    return isinstance(value, _DECLARATIONS)


def held(
    declaration: ResolvedDeclaration[D] | UNSET,
) -> AcceptedDeclaration[D] | UnclaimedDeclaration:
    """Return `declaration`, which must come from a read that found no problems, as `AcceptedDeclaration` or `UnclaimedDeclaration`. Raises `TypeError` for a refused declaration or one never read, which such a read cannot produce."""
    if isinstance(declaration, (AcceptedDeclaration, UnclaimedDeclaration)):
        return declaration
    msg = f"expected a declaration a read found nothing wrong with, got {declaration!r}"
    raise TypeError(msg)


def declarations_of(
    resolved: ResolvedDeclaration[Any], loc: Loc = ()
) -> Iterator[tuple[Loc, ResolvedDeclaration[Any]]]:
    """Yield `resolved` (a declaration a scope read) with its location, then each nested declaration recursively, each with its location.

    `loc` is the location of `resolved`. A nested declaration is located where
    the document writes its place in the configuration, as the kind's
    `_in_configuration` says, the same way `resolve` locates problems.
    Each declaration's nested declarations are its `nested`. A declaration whose
    configuration was not checked has none.
    """
    yield loc, resolved
    for place, inner in resolved.nested.items():
        yield from declarations_of(inner, resolved.read_as._in_configuration(loc, place))


def with_problems(
    declarations: Iterable[tuple[Loc, ResolvedDeclaration[Any]]],
    problems: Sequence[ValidationProblem],
) -> Iterator[tuple[Loc, ResolvedDeclaration[Any], Problems]]:
    """Yield each of `declarations` with its location and the problems in `problems` located inside it, including inside its nested declarations.

    `declarations` and `problems` must come from the same read: a reading's
    `declarations()` and `problems`, or `declarations_of` a declaration and the problems that
    `resolve` returned with it. A declaration's problems include those found when
    it was read, and those the document found with it in its position (its
    place in the pipeline, the chunk it receives, the array's shape). So a
    declaration with no problems is valid in that position, and `canonical_of`
    can write it. This groups the problems at every depth, as zod's
    `treeifyError` groups issues: a problem with a shard's inner codec
    belongs to the inner codec and to the shard. Each declaration comes before
    its nested declarations, in the order of `declarations_of`, so the last declaration that
    lists a problem is the innermost declaration containing it. A problem
    outside every declaration (with the fill value or the shape) is not listed
    under any declaration.
    """
    located = list(declarations)
    held: dict[Loc, list[ValidationProblem]] = {loc: [] for loc, _ in located}
    for found in problems:
        for depth in range(len(found.loc) + 1):
            holder = held.get(found.loc[:depth])
            if holder is not None:
                holder.append(found)
    for loc, declaration in located:
        yield loc, declaration, tuple(held[loc])


def configuration_of(resolved: ResolvedDeclaration[Any], definition: Definition[C]) -> C | None:
    """The configuration of `resolved`, typed as `definition` declares it, if `definition` accepted it.

    `AcceptedDeclaration` stores its configuration as a read-only mapping. When
    called with the definition that read the declaration, or one equal to it
    (as with a pickled declaration), this returns a copy of it, a plain `dict`
    typed as the TypedDict, which shares nothing with the declaration. Returns
    None for any other declaration: one that another definition read, one that
    no definition claims, and one that `definition` claimed and refused.
    """
    if not isinstance(resolved, AcceptedDeclaration) or resolved.definition != definition:
        return None
    return cast("C", copied(resolved.configuration))


def fill_value_problems(
    data_type: ResolvedDeclaration[F], value: object, loc: Loc = ()
) -> Problems:
    """The problems with `value` as a fill value of `data_type` (a data type declaration a scope read).

    `value` is refined to JSON first. If it is not JSON, that is reported
    first, whatever the data type. It is then checked against the JSON
    shape that the data type's definition declares, and by the fill value
    rules, in the same way `read_configuration` reads a configuration: a
    key the shape does not declare is reported and left out, and the rules
    still check the rest. The rules see the nested declarations of the
    configuration as the scope read them, so a struct checks each field's
    fill value against that field's own type. If the scope did not read
    the data type (it is out of scope or invalid), a JSON fill value is not
    checked. `loc` prefixes every problem.
    """
    refined, problems = refine_json(value, loc)
    if len(problems) != 0 or not isinstance(data_type, AcceptedDeclaration):
        return with_input(problems, value, loc)
    definition, configuration = data_type.definition, data_type.configuration
    typed, problems = _fill_value_parser(definition.fill_value)(refined, loc)
    if not _usable(problems):
        return with_input(problems, value, loc)
    refused = ruled(
        definition,
        lambda: definition.fill_value_rules(read_only(configuration), data_type.nested, typed),
        loc,
    )
    return with_input((*problems, *refused), value, loc)


def canonical_fill_value(data_type: ResolvedDeclaration[F], value: object) -> JSONValue | UNSET:
    """`value` (a fill value of `data_type`, a data type declaration a scope read) in the single canonical spelling of its value; `UNSET` when it has a problem.

    The spelling comes from the data type's `fill_value_canonical`. Two
    fill values of a data type are the same value exactly when their
    canonical spellings are written the same way: the same JSON as
    `json.dumps` writes it. `==` is not the same test, because it treats
    `-0.0` as equal to `0.0`. A fill value with a problem found by
    `fill_value_problems` has no canonical spelling, just as `canonical_of`
    returns none for a declaration with a problem. The result is `UNSET` and not
    `None`, because `None` is the JSON `null`, which is a valid fill value
    for a data type the scope did not read (such a data type keeps a fill
    value as written).
    """
    if len(fill_value_problems(data_type, value)) != 0:
        return UNSET
    refined, _ = refine_json(value, ())
    return spelled_canonically(data_type, refined)


def default_fill_value(data_type: ResolvedDeclaration[F]) -> JSONValue | UNSET:
    """The fill value of an array of `data_type` (a data type declaration a scope read) whose document is built without one, as the data type's `fill_value_default` gives it; `UNSET` when the scope did not read the data type or the type has no default.

    The default is the extension author's code. Its result is checked to
    be JSON, and not against the data type's fill value rules: a document
    built with it is read, and the read reports a default that the type
    rejects. If it raises an error, a note is added that says which data
    type's default raised it.
    """
    if not isinstance(data_type, AcceptedDeclaration):
        return UNSET
    definition, configuration = data_type.definition, data_type.configuration
    found = asked(
        definition,
        "fill_value_default",
        lambda: cast(
            "object", definition.fill_value_default(read_only(configuration), data_type.nested)
        ),
    )
    if found is UNSET:
        return UNSET
    refined, problems = refine_json(found, ())
    if len(problems) != 0:
        msg = (
            f"{definition.name!r}: its fill_value_default gives JSON or UNSET, got {found!r}: "
            f"{problems[0].message}"
        )
        raise TypeError(msg)
    return refined


def spelled_canonically(data_type: ResolvedDeclaration[F], value: JSONValue) -> JSONValue:
    """`value` (a fill value of `data_type` with no problems) in its canonical spelling, as `canonical_fill_value` returns it, without checking it again.

    The data type's `fill_value_canonical` is the extension author's code.
    Its result is checked to be JSON. If it raises an error, a note is
    added that says which data type's canonical spelling raised it.
    """
    if not isinstance(data_type, AcceptedDeclaration):
        return value
    definition, configuration = data_type.definition, data_type.configuration
    spelled = asked(
        definition,
        "fill_value_canonical",
        lambda: cast(
            "object",
            definition.fill_value_canonical(read_only(configuration), data_type.nested, value),
        ),
    )
    refined, problems = refine_json(spelled, ())
    if len(problems) != 0:
        msg = (
            f"{definition.name!r}: its fill_value_canonical gives JSON, got {spelled!r}: "
            f"{problems[0].message}"
        )
        raise TypeError(msg)
    return refined


def named_fill_value(data_type: ResolvedDeclaration[F], value: object) -> JSONValue | UNSET:
    """`value` (a fill value of `data_type`, a data type declaration a scope read) with each non-finite number written as the data type writes it, such as a float's `NaN` as `"NaN"`.

    The spelling comes from the data type's `fill_value_named`. The result
    is `UNSET` when `value` holds no such number, when it is not JSON or not
    of the data type's fill value shape, and when the scope did not read
    the data type. The data type's function is the extension author's
    code: its result is checked to be JSON, and an error it raises gets a
    note that says which data type raised it.
    """
    if not isinstance(data_type, AcceptedDeclaration):
        return UNSET
    refined, problems = refine_json(value, ())
    if len(problems) != 0:
        return UNSET
    definition, configuration = data_type.definition, data_type.configuration
    typed, problems = _fill_value_parser(definition.fill_value)(refined, ())
    if not _usable(problems):
        return UNSET
    named = asked(
        definition,
        "fill_value_named",
        lambda: cast(
            "object", definition.fill_value_named(read_only(configuration), data_type.nested, typed)
        ),
    )
    if named is UNSET:
        return UNSET
    written, problems = refine_json(named, ())
    if len(problems) != 0:
        msg = (
            f"{definition.name!r}: its fill_value_named gives JSON or UNSET, got {named!r}: "
            f"{problems[0].message}"
        )
        raise TypeError(msg)
    return written


def resolve(
    data: object, kind: type[D], context: Context, loc: Loc = ()
) -> tuple[ResolvedDeclaration[D], Problems]:
    """Read `data` (one declaration) as a `kind` in `context`. Return the result of the reading, and every problem.

    This runs all three steps for one declaration. `data` is refined as its
    kind refines declarations (`UNSET` when it is not JSON, and then read as
    written), and its envelope is checked. An extra envelope member, a `configuration` that is not
    an object, and a `must_understand` that is not a boolean or is `false`
    are each a problem. The name is mapped to a definition in `context`.
    The configuration is checked against its TypedDict and by its rules.
    Each nested declaration found by the check is read the same way, in the same
    scope. A problem in a nested declaration belongs to that declaration and is
    reported at its location, as with a document's declarations. The result is
    an `AcceptedDeclaration` read by the definition that claims the name; an
    `UnclaimedDeclaration` when nothing in scope claims the name (an extension
    with no model, not checked, which is what keeps the format open); or a
    `RefusedDeclaration`, with the problems that explain why. `loc` prefixes
    every problem. `kind` must be one of the kinds of a format (for v3,
    those `ZarrV3Kind` names; for v2, those `ZarrV2Kind` names), with or
    without type arguments, and `context` a scope of that format. Anything
    else raises `TypeError`.
    """
    if not _is_scope(context):
        msg = f"a declaration is read in a scope, such as CORE_AND_EXTENSIONS_CONTEXT, got {described(context)}"
        raise TypeError(msg)
    asked = as_kind(kind)
    _check_format(asked, context)
    name = asked._named_configuration(data)[0]
    definition = (
        None if name is None or not asked._well_named(name) else context.claimant(asked, name)
    )
    refined, problems = asked._refined(data, loc, definition)
    return resolve_refined(data, refined, problems, kind, context, loc)


def _check_format(kind: type[Definition[Any]], context: Context) -> None:
    """Raise `TypeError` when `context` is a scope of a format other than `kind`'s."""
    scope_format = context.zarr_format
    if scope_format != format_of(kind):
        msg = (
            f"a {kind.label} is a declaration of a Zarr v{format_of(kind)} document, read in a scope "
            f"of that format, got a v{scope_format} scope"
        )
        raise TypeError(msg)


def _is_scope(value: object) -> bool:
    """Whether `value` has what `resolve` needs of a `Context`: a `zarr_format` of 2 or 3, and a `claimant` it can call. A class does not, though it may declare both."""
    if isinstance(value, type):
        return False
    try:
        zarr_format = getattr(value, "zarr_format", None)
        claimant = getattr(value, "claimant", None)
    except Exception:  # noqa: BLE001 - any value may be given, and only its shape is asked
        return False
    return type(zarr_format) is int and zarr_format in (2, 3) and callable(claimant)


def described(context: object) -> str:
    """`context`, a value given as a scope, as an error message names it: its class and the format it reads, or its repr when it reads none, or its class when even that fails."""
    zarr_format: object = None
    if not isinstance(context, type):
        try:
            zarr_format = getattr(context, "zarr_format", None)
        except Exception:  # noqa: BLE001 - any value may be given, and the message must still be built
            zarr_format = None
    if type(zarr_format) is int and zarr_format in (2, 3):
        return f"a {type(context).__name__}, a v{zarr_format} scope"
    try:
        return repr(context)
    except Exception:  # noqa: BLE001 - as above
        return f"a {type(context).__name__}"


def resolve_refined(
    data: object,
    refined: JSONValue | UNSET,
    problems: Problems,
    kind: type[D],
    context: Context,
    loc: Loc = (),
) -> tuple[ResolvedDeclaration[D], Problems]:
    """`resolve` for `data` that the caller has already refined, as the kind's `_refined` does: `refined` is its JSON (`UNSET` when it is not JSON), and `problems` every problem that keeps a definition from reading it at all.

    This is for a reader that refines a document's members once and keeps
    the result (the document a model holds is built from it), instead of
    refining each declaration again here. When `problems` holds any, the
    declaration is refused with them and `refined` is not used. Otherwise it
    is read: as JSON when `refined` holds it, else as written, so that each
    check reports what it finds and the declaration is refused.
    """
    asked = as_kind(kind)
    _check_format(asked, context)
    if len(problems) != 0:
        # The value is not JSON, so it is not read. If it has a name, the
        # name still determines which definition claims it. A name that is
        # not a valid extension name under the spec is a problem here, as on
        # the other path, and no definition is looked up for it.
        name = asked._named_configuration(data)[0]
        bad = None if name is None else asked._name_problem(name, asked._name_loc(loc))
        claimant = None if name is None or bad is not None else context.claimant(asked, name)
        refused = RefusedDeclaration(json=UNSET, name=name, read_as=asked, definition=claimant)
        found = problems if bad is None else (bad, *problems)
        return cast("ResolvedDeclaration[D]", refused), with_input(found, data, loc)
    resolved, found = _resolve_declaration(data, refined, asked, context, loc)
    return cast("ResolvedDeclaration[D]", resolved), with_input(found, data, loc)


def _resolve_declaration(
    data: object, json: JSONValue | UNSET, kind: type[Definition[Any]], context: Context, loc: Loc
) -> tuple[ResolvedDeclaration[Definition[Any]], Problems]:
    """Check the envelope of a declaration, then read the declaration: `json` is its JSON, or `UNSET` when it is not JSON, and it is then checked as written, `data`.

    The result of the reading depends only on the configuration. An extra
    member or a `must_understand` of `false` does not affect the
    configuration, so it is reported alongside the declaration that was read,
    and later layers can still check that declaration.
    """
    read = data if json is UNSET else json
    envelope = _located(loc, kind._envelope_problems(read, loc))
    resolved, found = _read(read, json, kind, context, loc)
    return resolved, _explained(kind, data, json, loc, (*envelope, *found))


def _explained(
    kind: type[Definition[Any]], data: object, json: JSONValue | UNSET, loc: Loc, problems: Problems
) -> Problems:
    """`problems`, the problems found with `data`, a declaration of `kind` at `loc`, and every reason it is not JSON when it is not (`json` is `UNSET`) and nothing they report but an unknown key says so. A declaration that is not JSON is always refused, so it is never refused without a reason."""
    if json is not UNSET or not _usable(problems):
        return problems
    return (*problems, *kind._not_json(data, loc))


def _read(
    data: object, json: JSONValue | UNSET, kind: type[Definition[Any]], context: Context, loc: Loc
) -> tuple[ResolvedDeclaration[Definition[Any]], Problems]:
    """Read `data`, a declaration of `kind` at `loc` whose envelope its caller checks: its JSON, `json`, or as written when that is `UNSET`. A declaration that is not JSON is refused, with what its checks find."""
    name, given, malformed = kind._named_configuration(data)
    if name is None or not kind._well_named(name):
        # The envelope check that every reader runs first reports the name.
        # No definition is looked up for it, so the configuration is
        # checked as an unread one: a problem with the name does not hide
        # a configuration that is not JSON.
        unread = kind._unread(data, json, loc)
        return RefusedDeclaration(json=json, name=name, read_as=kind), unread
    definition = context.claimant(kind, name)
    if len(malformed) != 0:
        # The configuration is not an object, which the envelope problems
        # report. The name still determines which definition claims the
        # declaration.
        return RefusedDeclaration(json=json, name=name, read_as=kind, definition=definition), ()
    if definition is None:
        unread = kind._unread(data, json, loc)
        if json is UNSET or len(unread) != 0:
            return RefusedDeclaration(json=json, name=name, read_as=kind), unread
        return UnclaimedDeclaration(json=json, name=name, read_as=kind), ()
    _, carried = kind._filed_under(name)
    if carried is not None:
        return _read_carried(json, name, kind, definition, given, carried, loc)
    at = kind._in_configuration(loc, ())
    if given is None and definition.requires_configuration:
        missing = problem(at, f"{name!r} requires a configuration", "missing_key")
        return RefusedDeclaration(
            json=json, name=name, read_as=kind, definition=definition
        ), missing
    typed, found, nested = _given(definition.configuration, given, at)
    # Read the nested declarations first, each one stack frame deeper, so the
    # rules see them as the scope read them. Each is put back as a document
    # writes it, so the configuration shows what was read, however each was
    # spelled. Their problems are reported after the problems from the
    # rules.
    within: dict[Loc, ResolvedDeclaration[Any]] = {}
    written: dict[Loc, JSONValue] = {}
    inside: list[ValidationProblem] = []
    for declaration in nested:
        place = declaration.loc[len(at) :]
        placed = _moved(declaration, kind._in_configuration(loc, place))
        if len(placed.problems) != 0:
            # Its kind does not read it at all, so it is refused as a
            # document's declarations are.
            inner, found_inside = resolve_refined(
                placed.written, UNSET, placed.problems, placed.kind, context, placed.loc
            )
        else:
            envelope = _envelope(placed)
            inner, found_inside = _read(
                _as_read(placed), placed.json, placed.kind, context, placed.loc
            )
            found_inside = _explained(
                placed.kind, placed.written, placed.json, placed.loc, (*envelope, *found_inside)
            )
        within[place] = inner
        written[declaration.loc] = _held(inner)
        inside.extend(found_inside)
        inside.extend(_sized(placed, inner))
    # The rules may look up a nested declaration by its name, so they run only
    # when every nested declaration is JSON and has a name (`_named`). Any
    # other problem with a nested declaration belongs to that declaration and
    # is reported at its location, as with a document's declarations. A
    # nested declaration that is not JSON leaves this one not JSON either
    # (`json` is `UNSET`), so it is refused.
    sound = _usable(found) and all(_named(declaration) for declaration in nested)
    configuration = (
        cast(
            "Mapping[str, JSONValue]",
            _put_back(typed, lambda declaration: written[declaration.loc], nested),
        )
        if sound
        else None
    )
    own = list(found)
    if configuration is not None:
        own.extend(
            ruled(definition, lambda: definition.rules(read_only(configuration), within), at)
        )
    placed = _in_document(kind, loc, given is not None, own)
    if configuration is None or json is UNSET or not _usable(placed):
        refused = RefusedDeclaration(
            json=json, name=name, read_as=kind, definition=definition, nested=within
        )
        return refused, (*placed, *inside)
    read = AcceptedDeclaration(
        json=json, name=name, definition=definition, configuration=configuration, nested=within
    )
    return read, (*placed, *inside)


def in_document(
    declaration: ResolvedDeclaration[Any], loc: Loc, problems: Sequence[ValidationProblem]
) -> Problems:
    """`problems`, which a definition's functions found in the configuration of `declaration` (a declaration at `loc`), located under the configuration as the kind locates it, each moved to where the document writes it, as `resolve` places a definition's rules."""
    written = declaration.read_as._named_configuration(declaration.json)[1] is not None
    return _in_document(declaration.read_as, loc, written, problems)


def _in_document(
    kind: type[Definition[Any]], loc: Loc, written: bool, problems: Sequence[ValidationProblem]
) -> Problems:
    """`problems`, found in the configuration of a declaration of `kind` at `loc` and located under the configuration's location, each moved to where the document writes its place, as `kind._in_configuration` says.

    `written` says whether the document writes a configuration. A declaration
    whose configuration has a location of its own, and which writes none
    (a v3 codec written as its name alone, or with no `configuration`),
    has an empty configuration that the document does not hold. A member
    found missing from it is then the configuration itself, missing, as
    for a declaration that requires a configuration, and a problem with the
    configuration as a whole is the declaration's.
    """
    at = kind._in_configuration(loc, ())
    absent = not written and at != loc
    placed: list[ValidationProblem] = []
    for found in problems:
        place = found.loc[len(at) :]
        if not absent:
            there = kind._in_configuration(loc, place)
        else:
            there = loc if len(place) == 0 else at
        placed.append(dataclasses.replace(found, loc=there))
    return tuple(placed)


def _named(declaration: _NestedDeclaration) -> bool:
    """Whether a nested declaration is JSON, has a name, and its configuration (if any) is an object. The rules of the declaration that holds it run only when each nested declaration is named, so a rule never sees a declaration that is not JSON."""
    if declaration.json is UNSET:
        return False
    name, _, malformed = declaration.kind._named_configuration(declaration.json)
    return name is not None and len(malformed) == 0


def _held(inner: ResolvedDeclaration[Any]) -> JSONValue:
    """A nested declaration as the configuration that holds it shows it to its rules: as a document writes it. The rules run only when every nested declaration is JSON (see `_named`), so the None for one that is not is never shown to a rule: it is there only for the type."""
    written = document_json(inner)
    return None if written is UNSET else written


def _given(
    shape: type, given: Mapping[str, object] | None, at: Loc
) -> tuple[object, Problems, tuple[_NestedDeclaration, ...]]:
    """`given`, the configuration a declaration writes at `at`, checked as `shape`, as `_typed` checks it.

    A declaration that writes no configuration has the empty one, which its
    caller has found the definition accepts. It is not in the input, so no
    rule of the input (such as its depth) applies to it, and it is not
    checked.
    """
    if given is None:
        return {}, (), ()
    return _typed(shape, given, at)


def _read_carried(
    json: JSONValue | UNSET,
    name: str,
    kind: type[Definition[Any]],
    definition: Definition[Any],
    given: Mapping[str, object] | None,
    carried: Mapping[str, JSONValue],
    loc: Loc,
) -> tuple[ResolvedDeclaration[Definition[Any]], Problems]:
    """Read a declaration whose name encodes its configuration (raw bits, such as `r16`) with the definition its name is filed under.

    The document wrote a name, so a problem with the configuration encoded
    in the name (such as a size that is not a positive multiple of 8) is a
    problem of the declaration. A configuration written next to the name must be
    empty, so each member in it is an undeclared key.
    """
    _, beside, _ = _given(EmptyConfiguration, given, kind._in_configuration(loc, ()))
    # A name is a single token, so a part the definition does not declare is
    # a wrong value of the name, not an unknown key a reader may leave out.
    # The parts it does not declare are reported in one problem, by how the
    # name spells them, and the rest is read.
    members = typeddict_keys(definition.configuration).members
    declared = {key: value for key, value in carried.items() if key in members}
    undeclared = [key for key in carried if key not in members]
    configuration, judged = definition.read_configuration(declared)
    # The type check describes a configuration member, which the document
    # never wrote, so its messages name the member and the name it was read
    # from. A rule of such a definition writes its messages for the name.
    _, typed = definition._check_configuration(declared)
    # A problem with the configuration encoded in the name belongs to the
    # declaration. It is located at the declaration, where the name is, and the
    # `input` and `ctx` that described a configuration member do not apply
    # to the name, so they are cleared. Each is a wrong value of the name:
    # a part it lacks is not a missing key.
    problems = (
        *beside,
        *(
            dataclasses.replace(
                found,
                loc=loc,
                input=UNSET,
                ctx={},
                kind="invalid_value",
                message=_read_from(name, found) if found in typed else found.message,
            )
            for found in judged
        ),
    )
    if len(undeclared) != 0:
        message = kind._undeclared_parts(definition.name, name, undeclared)
        problems = (*problems, ValidationProblem(loc, message, "invalid_value"))
    # Any problem with the encoded configuration refuses the declaration.
    if (
        json is UNSET
        or configuration is None
        or not _usable(beside)
        or len(judged) != 0
        or len(undeclared) != 0
    ):
        refused = RefusedDeclaration(json=json, name=name, read_as=kind, definition=definition)
        return refused, problems
    return AcceptedDeclaration(
        json=json, name=name, definition=definition, configuration=configuration
    ), problems


def _read_from(name: str, found: ValidationProblem) -> str:
    """The message of `found`, a problem the type check found in the configuration that `name` encodes, naming the member it is about and the name: `bits in "r12": expected ...`."""
    if len(found.loc) == 0:
        return f"{shown(name)}: {found.message}"
    member = ".".join(str(part) for part in found.loc)
    return f"{member} in {shown(name)}: {found.message}"


def _sized(declaration: _NestedDeclaration, inner: ResolvedDeclaration[Any]) -> Problems:
    """The problems with the definition that read `inner` in the member that holds `declaration`, as the kind of `declaration` reports them for its alias.

    A name that nothing in scope claims is not checked. Nothing is known
    about it.
    """
    definition = inner.definition
    if definition is None:
        return ()
    return declaration.kind._alias_problems(declaration.alias, definition, declaration.loc)


def canonicalize(
    data: object, kind: type[D], context: Context, loc: Loc = ()
) -> tuple[JSONValue | None, Problems]:
    """`data` (one declaration) in its simplest equivalent spelling, and every problem.

    Only a declaration without problems has a simplest spelling. A simplest
    spelling expresses what the author wrote in fewer words. A key the
    TypedDict does not declare, an extra envelope member, or a
    `must_understand` of `false` is something the author wrote that the
    simplest spelling would erase. So a declaration with any problem returns
    None, with its problems. Otherwise each nested declaration is written in its
    own simplest spelling, and then the definition's `canonical` handles
    the rest. Its result is checked again, so a `canonical` that returns
    an invalid configuration raises `ValueError`, which indicates a bug in
    the definition, not in the declaration. The envelope uses the shortest form
    every reader accepts. A data type with nothing to configure is written
    as its bare name, as core data types have been written since Zarr
    v3.0. Any other declaration is an object, `{"name": ...}`, because a Zarr
    v3.0 reader does not accept a short-hand name in `codecs`
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L585-L592).
    There is no `must_understand`, because leaving it out means `true`.
    A name that nothing in scope claims keeps the configuration it was
    written with, because only its own definition could decide how to
    simplify it. For a declaration that a scope has already read, use
    `canonical_of` with its problems.
    """
    resolved, problems = resolve(data, kind, context, loc)
    return canonical_of(resolved, problems), problems


def canonical_of(
    resolved: ResolvedDeclaration[Any], problems: Sequence[ValidationProblem]
) -> JSONValue | None:
    """`resolved` (a declaration a scope read) in its simplest equivalent spelling, as `canonicalize(data, kind, context)` in this module writes it; None when it has a problem.

    `problems` are the declaration's problems, as returned by `resolve`, or as
    `with_problems` returns them for each declaration of a reading. Only a declaration
    with no problems has a simplest spelling. A simpler spelling of a
    declaration with a problem would erase what its author wrote (such as a key
    its TypedDict does not declare), or would write something invalid.
    The result is built from what the scope read, without reading the
    declaration again, and is plain JSON that shares nothing with the declaration.
    """
    if len(problems) != 0:
        return None
    simplest = _simplest(resolved)
    return None if simplest is None else copied(simplest)


def _simplest(declaration: ResolvedDeclaration[Any]) -> JSONValue | None:
    """A declaration in its simplest spelling; None when the declaration or one of its nested declarations was refused, because a refused declaration has no simplest spelling."""
    if isinstance(declaration, AcceptedDeclaration):
        return canonical_declaration(declaration)
    if isinstance(declaration, UnclaimedDeclaration):
        return declaration.to_json()
    return None


@dataclass(frozen=True, slots=True)
class Further:
    """A simplification of a definition's own members by something `canonical` cannot know, such as the chunk a codec receives.

    `ask` receives the configuration in its simplest spelling so far,
    read-only: its own members as `canonical` spells them, and each
    nested declaration in its own simplest spelling. It returns a simpler
    configuration, as JSON with arrays as tuples, or None when it
    simplifies nothing. It answers for its result: it raises when the
    result does not hold. `what` names the function of the definition
    that `ask` calls, for the error raised when its result is not the
    simplest spelling.
    """

    what: str
    ask: Callable[[Mapping[str, JSONValue]], dict[str, JSONValue] | None]


def canonical_declaration(
    resolved: AcceptedDeclaration[Any],
    spelled: Mapping[Loc, JSONValue | None] | None = None,
    further: Further | None = None,
) -> JSONValue | None:
    """An accepted declaration in its simplest equivalent spelling: nested declarations first, then its own members. None when a nested declaration has no simplest spelling.

    This is the one walk that writes a declaration in its simplest
    spelling. A caller that knows more than the declaration says, as a
    pipeline knows the chunk each codec receives, takes part in it
    instead of walking the declaration again. `spelled` gives the
    simplest spelling of the nested declarations the caller wrote
    itself, by location, with None for one that has none. Each other
    nested declaration is written as this function writes it. `further`
    simplifies the declaration's own members once more, after
    `canonical`. What it gives is spelled by `canonical` again, and must
    then be the simplest spelling: asked about it, `further` must
    simplify nothing, or this raises `ValueError`, which indicates a bug
    in the definition.
    """
    definition, name = resolved.definition, resolved.name
    configuration: JSONValue = dict(resolved.configuration)
    for loc, inner in resolved.nested.items():
        simplest = spelled[loc] if spelled is not None and loc in spelled else _simplest(inner)
        if simplest is None:
            return None
        configuration = _replaced(configuration, loc, simplest)
    simplified = _spelled_and_checked(definition, cast("Mapping[str, JSONValue]", configuration))
    if further is not None:
        given = further.ask(read_only(simplified))
        if given is not None:
            simplified = _spelled_and_checked(definition, given)
            left = further.ask(read_only(simplified))
            if left is not None:
                # The simplest spelling has nothing left to simplify. Otherwise
                # a document written from it would read as another declaration.
                msg = (
                    f"{definition.name!r}: its {further.what} gave {given!r}, which is not the "
                    f"simplest spelling: asked again, it gave {left!r}"
                )
                raise ValueError(msg)
    carrying = definition._carrying_name(simplified)
    if carrying is not None:
        return carrying
    return resolved.read_as._envelope_json(name, simplified)


def _spelled_and_checked(
    definition: Definition[Any], configuration: Mapping[str, JSONValue]
) -> dict[str, JSONValue]:
    """`configuration` as `definition`'s `canonical` spells it. A result that the definition does not allow raises `ValueError`, which indicates a bug in the definition."""
    kept, simplified = _spelled(definition, read_only(configuration))
    # A `canonical` that returns what it received simplified nothing, so
    # there is nothing of its own to check.
    refused = () if kept else definition.read_configuration(simplified)[1]
    if len(refused) != 0:
        msg = (
            f"{definition.name!r}: its canonical gave {simplified!r}, which does not hold: "
            f"{list(refused)!r}"
        )
        raise ValueError(msg)
    return simplified


def _spelled(
    definition: Definition[Any], view: Mapping[str, JSONValue]
) -> tuple[bool, dict[str, JSONValue]]:
    """Whether `definition`'s `canonical` returned `view` itself, and what it returned, as a dict. Every function of a definition receives a read-only view."""
    return asked(definition, "canonical", functools.partial(_canonical_given, definition, view))


def _canonical_given(
    definition: Definition[Any], view: Mapping[str, JSONValue]
) -> tuple[bool, dict[str, JSONValue]]:
    """What `_spelled` returns, asked of `definition`'s `canonical`. This is the one place that calls `canonical`."""
    given = cast("Mapping[str, JSONValue]", definition.canonical(view))
    return given is view, dict(given)


def _replaced(value: JSONValue, path: Loc, new: JSONValue) -> JSONValue:
    """`value` with the item at `path` replaced by `new`. `path` must come from a check of `value`."""
    if len(path) == 0:
        return new
    step, rest = path[0], path[1:]
    if isinstance(step, str) and isinstance(value, Mapping):
        return {**value, step: _replaced(value[step], rest, new)}
    if isinstance(step, int) and isinstance(value, tuple):
        return (*value[:step], _replaced(value[step], rest, new), *value[step + 1 :])
    msg = f"{path!r} does not lead into {value!r}"
    raise TypeError(msg)


__all__ = [
    "AcceptedDeclaration",
    "C",
    "Context",
    "Definition",
    "Further",
    "Nested",
    "Problems",
    "RefusedDeclaration",
    "ResolvedDeclaration",
    "TypedDocument",
    "UnclaimedDeclaration",
    "WithFillValue",
    "as_kind",
    "asked",
    "canonical_declaration",
    "canonical_fill_value",
    "canonical_of",
    "canonicalize",
    "configuration_of",
    "declaration_key",
    "declaration_kind",
    "declaration_locations",
    "declarations_of",
    "document_json",
    "filed_under",
    "fill_value_as_written",
    "fill_value_problems",
    "format_of",
    "held",
    "in_document",
    "is_declaration",
    "item_at",
    "kind_of",
    "named_configuration",
    "named_fill_value",
    "no_fill_value_named",
    "no_rules",
    "read_found",
    "read_only",
    "resolve",
    "resolve_refined",
    "ruled",
    "spelled_canonically",
    "typed_document",
    "unchanged",
    "with_defaults",
    "with_problems",
    "without_defaults",
    "written_json",
]
