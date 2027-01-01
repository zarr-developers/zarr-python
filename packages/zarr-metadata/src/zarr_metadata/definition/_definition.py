"""Reading of one declaration against its definition.

Reading has three steps. Each step needs more input than the step before.

1. The type check needs the value and a TypedDict. `check` runs the checker compiled
   from the TypedDict's annotations over the JSON. It checks the shape member by member,
   locates every problem, and returns a value of the TypedDict. A member the TypedDict
   does not declare is reported and left out. A member that holds another declaration (a
   shard's codecs, a cast's data type) is annotated with a declaration alias such as
   `ZarrV3CodecDeclaration`. It is checked as an envelope, which is a name or a named
   configuration. The check does not map the name to a definition and needs no context.
2. The rules need the definition. They are plain functions over the checked TypedDict,
   for constraints that a type cannot express (a bound, or members that depend on each
   other). `Definition.read_configuration` runs the check and then the rules, for a
   caller that has one configuration.
3. Resolving needs a context. `resolve` maps the declaration's name to a definition
   through a `Context`, checks the configuration, and reads each nested declaration
   found by the check in the same context.

A definition is a value, not a class to subclass. It holds the name a document uses, the
TypedDict that is the single source of the configuration's JSON, and its rules. It
checks itself when it is built. Its type is its kind (`CodecDefinition`,
`ChunkGridDefinition`), and a context files it by that kind. Building a definition files
it nowhere. Only a context built from it files it.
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
    ZarrV3DeclarationJSON,
    ZarrV3MandatoryDeclarationJSON,
    ZarrV3MandatoryNamedConfigJSON,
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
    alias_value,
    is_alias,
    parser,
    problem,
    typeddict_keys,
    unread_in,
)
from zarr_metadata.definition._envelope import envelope_problems, name_problem

if TYPE_CHECKING:
    from collections.abc import Sequence

C = TypeVar("C", default=Mapping[str, JSONValue])
"""The TypedDict that a definition uses to declare its configuration's JSON.

Any configuration is a `Mapping[str, JSONValue]`. That is the default when a kind is
written without a type argument. For example, `resolve(declaration, CodecDefinition,
context)` is typed as `CodecDefinition[Mapping[str, JSONValue]]`, with no unknown types.
"""


T = TypeVar("T")


D = TypeVar("D", bound="Definition[Any]")


F = TypeVar("F", bound="WithFillValue[Any]")


def no_rules(*_: object) -> Iterator[ValidationProblem]:
    """Yield no problems.

    This is the default `rules` and `fill_value_rules` of a definition. Every well-typed
    value is allowed.

    Parameters
    ----------
    *_ : object
        Ignored.

    Yields
    ------
    ValidationProblem
        Nothing.
    """
    yield from ()


def unchanged(configuration: T) -> T:
    """Return `configuration` itself.

    This is the default `canonical` of a definition, for a configuration that has no
    simpler spelling.

    Parameters
    ----------
    configuration : T
        The configuration.

    Returns
    -------
    T
        The same object.
    """
    return configuration


def fill_value_as_written(configuration: object, nested: object, value: T) -> T:
    """Return `value` itself.

    This is the default `fill_value_canonical`, for a data type that has one spelling
    per value.

    Parameters
    ----------
    configuration : object
        Ignored.
    nested : object
        Ignored.
    value : T
        The fill value as written.

    Returns
    -------
    T
        The same object.
    """
    return value


def no_fill_value_default(*_: object) -> UNSET:
    """Return `UNSET`.

    This is the default `fill_value_default`, for a data type that declares no default
    fill value. A document of such a type must be built with a fill value.

    Parameters
    ----------
    *_ : object
        Ignored.

    Returns
    -------
    UNSET
        Always.
    """
    return UNSET


def no_fill_value_named(*_: object) -> UNSET:
    """Return `UNSET`.

    This is the default `fill_value_named`, for a data type that gives a non-finite
    number no spelling of its own.

    Parameters
    ----------
    *_ : object
        Ignored.

    Returns
    -------
    UNSET
        Always.
    """
    return UNSET


@dataclass(frozen=True, slots=True, eq=False)
class ConstantFillValue:
    """A `fill_value_default` that gives the same value for every configuration.

    For example, `ConstantFillValue(0)` for `int8`. It is a value and not a closure. A
    definition that holds it can be pickled and compares equal to its loaded copy. Two
    instances compare equal when their values are the same JSON text.
    `ConstantFillValue(0)` is not equal to `ConstantFillValue(False)` or
    `ConstantFillValue(0.0)`.

    Raises
    ------
    TypeError
        If `value` is not JSON.
    """

    value: JSONValue
    """The JSON of the default fill value. Arrays are held as tuples."""

    def __post_init__(self) -> None:
        """Check that `value` is JSON, and hold it with arrays as tuples.

        The held value cannot be changed through a reference to what was given.

        Raises
        ------
        TypeError
            If `value` is not JSON.
        """
        refined, problems = refine_json(self.value, ())
        if len(problems) != 0:
            msg = f"ConstantFillValue holds JSON, got {self.value!r}: {problems[0].message}"
            raise TypeError(msg)
        object.__setattr__(self, "value", refined)

    def __call__(self, configuration: object, nested: object) -> JSONValue:
        """Return `value`.

        Parameters
        ----------
        configuration : object
            Ignored.
        nested : object
            Ignored.

        Returns
        -------
        JSONValue
            The default fill value.
        """
        return self.value

    def __eq__(self, other: object) -> bool:
        """Return whether `other` is a `ConstantFillValue` with the same JSON text."""
        return isinstance(other, ConstantFillValue) and json_text(self.value) == json_text(
            other.value
        )

    def __hash__(self) -> int:
        """Return the hash of the value as JSON text."""
        return hash(json_text(self.value))


@dataclass(frozen=True, slots=True)
class _Defaults:
    """The value that an absent member of a configuration means, by member name.

    It is a value and not a closure. Two instances of the same class compare equal, and
    hash equal, when their defaults are the same JSON text in the same order. `0` and
    `False` are different defaults. Equal instances give the same result for a
    configuration, including the order of its members.

    Attributes
    ----------
    defaults : tuple of (str, JSONValue)
        Each member name with its default.

    Raises
    ------
    TypeError
        If a default is not a string, a number, a boolean or null.
    """

    defaults: tuple[tuple[str, JSONValue], ...] = field(compare=False)
    texts: tuple[tuple[str, str], ...] = field(init=False)
    """Each member name with its default as JSON text, in the order of `defaults`.

    It is derived from `defaults` when the instance is built. Comparing, hashing or
    calling the instance does not encode a default again.
    """

    def __post_init__(self) -> None:
        """Check that each default is a JSON scalar, and write it as JSON text.

        Raises
        ------
        TypeError
            If a default is not a string, a number, a boolean or null.
        """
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
        """Return `configuration` without each member written with its default.

        A configuration with no such member is returned as the same object.
        """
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
        """Return `configuration` with each absent member written with its default.

        A configuration that already starts with every such member, in the order of the
        defaults, is returned as the same object. The caller can then tell that nothing
        was written.
        """
        written = cast("Mapping[str, JSONValue]", configuration)
        if len(written) >= len(self.defaults) and all(
            key == default for key, (default, _) in zip(written, self.defaults, strict=False)
        ):
            return configuration
        return cast("T", {**dict(self.defaults), **written})


def without_defaults(**defaults: JSONValue) -> Callable[[T], T]:
    """Return a `canonical` that removes each member written with its default.

    A configuration that writes the default and one that leaves the member out mean the
    same thing. The canonical form leaves the member out. For example,
    `without_defaults(checksum=False)` turns `{"level": 3, "checksum": False}` into
    `{"level": 3}`. Values are compared as JSON text, and `0` is not `False`.

    Parameters
    ----------
    **defaults : JSONValue
        Each keyword names a member of the configuration and gives the value that an
        absent member means. A default is a string, a number, a boolean or null.

    Returns
    -------
    Callable
        A function for `Definition.canonical`.

    Raises
    ------
    TypeError
        If a default is not a string, a number, a boolean or null.
    """
    return _WithoutDefaults(tuple(defaults.items()))


def with_defaults(**defaults: JSONValue) -> Callable[[T], T]:
    """Return a `canonical` that writes each absent member with its default.

    This is the inverse of `without_defaults`, for a format whose writers write every
    member. For example, `with_defaults(level=1)` turns `{}` into `{"level": 1}`. The
    members that have a default come first, in the order the defaults are given. Every
    other member follows as written. A configuration already written that way is
    returned as the same object. A `canonical` result that is the object it received is
    not checked again.

    Parameters
    ----------
    **defaults : JSONValue
        Each keyword names a member of the configuration and gives the value that an
        absent member means. A default is a string, a number, a boolean or null.

    Returns
    -------
    Callable
        A function for `Definition.canonical`.

    Raises
    ------
    TypeError
        If a default is not a string, a number, a boolean or null.
    """
    return _WithDefaults(tuple(defaults.items()))


_DECLARATION_KINDS: Final[dict[TypeAliasType, type[Definition[Any]]]] = {}
"""The kind that a member annotated with each declaration alias is read as.

Each kind adds its aliases when its class is built.
"""


@dataclass(frozen=True, kw_only=True, slots=True)
class Definition(Generic[C]):
    """The base class of every kind of definition.

    A definition describes the JSON of one extension's declarations. It holds the name,
    the configuration TypedDict, and the rules. A kind is a subclass that a context
    files definitions under, such as `CodecDefinition` or `DataTypeDefinition`. Build a
    definition from a kind, not from `Definition`. A direct instance of `Definition` can
    be built, but `resolve` raises `TypeError` when asked to read a declaration as a
    `Definition`.

    `configuration` is the single source of the configuration's JSON. The checker is
    compiled from it, and it is the static type of a checked configuration. It is
    interpreted as the typing spec defines a TypedDict. `total`, `Required`,
    `NotRequired`, `closed` and `extra_items` mean what they mean to a type checker.

    `rules` receives only a configuration that has passed the type check. Such a
    configuration contains only what the TypedDict admits, and each member is within the
    bounds its type declares. The nested declarations (for example, a struct's field
    types) are passed as the context read them. They are empty when no context read the
    configuration. `read_configuration` runs the type check and the rules, for a caller
    that has JSON.

    `rules` and `canonical` receive the configuration as a read-only view, not a `dict`.
    `copy.deepcopy` and `json.dumps` reject this view. A function that simplifies a
    spelling must build a new mapping, such as `{**configuration}` without the member,
    instead of editing its input.

    Raises
    ------
    TypeError
        If `name` is not a string, or is a name that no document of the format may use.
        If an attribute declared as a function is not callable. If `configuration` is
        not a TypedDict, does not declare what it allows for members it does not
        declare, or has a part that no checker reads. The message names the part.
    """

    _is_kind: ClassVar[bool] = False
    """Whether this class is a kind, the class a context files definitions under.

    It is set by the class keyword `kind=True`, as in `class Kind(Definition, kind=True,
    format=3)`. It is read from the class's own namespace and never inherited. A
    subclass of a kind is a definition of that kind and does not declare `kind`.
    """
    _format: ClassVar[Literal[2, 3] | None] = None
    """The Zarr format of the documents that contain declarations of this kind.

    It is declared with the kind and inherited by the kind's subclasses. `resolve`
    requires a context of this format.
    """
    label: ClassVar[str] = "definition"
    """The name of the kind in messages, for example `"codec"`."""
    declaration_aliases: ClassVar[tuple[TypeAliasType, ...]] = ()
    """The declaration aliases that annotate a member holding this kind of declaration.

    For a codec, these are `ZarrV3CodecDeclaration` and `ZarrV3StaticCodecDeclaration`.
    """

    name: str
    """The name a document uses for the declaration.

    A context files the definition under this name. A family of names that encode
    configuration has one definition, filed under the family name. Raw bits (`r8`,
    `r16`) is filed under `r*`.
    """
    configuration: type[C]
    """The TypedDict of the configuration's JSON.

    It must declare what it allows for members it does not declare. With `closed=True`,
    such a member is a problem, reported and left out. With `extra_items=`, such a
    member must have that type. With `closed=False`, anything is allowed. Use
    `EmptyConfiguration` when there is nothing to configure.
    """
    rules: Callable[[C, Nested], Iterable[ValidationProblem]] = no_rules
    """A function that yields each problem the TypedDict cannot express.

    It is called with a well-typed configuration and its nested declarations. Each
    problem is located in the configuration. Defaults to `no_rules`.
    `read_configuration` returns no configuration when a rule yields any problem.
    `resolve` refuses the declaration when a rule yields a problem other than
    `unknown_key`.
    """
    canonical: Callable[[C], C] = unchanged
    """A function that returns the configuration in its simplest equivalent spelling.

    It is called with a well-typed configuration that the rules allow. It simplifies
    only this definition's own members. `canonical_of` simplifies each nested
    declaration separately. Defaults to `unchanged`. A result that the definition does
    not accept raises `ValueError` when the canonical form is computed.
    """

    @classmethod
    def _name_problem(cls, name: str, at: Loc) -> ValidationProblem | None:
        """Return the problem with using `name` for a declaration of this kind.

        Parameters
        ----------
        name : str
            A name as a document writes it.
        at : Loc
            The location to report the problem at.

        Returns
        -------
        ValidationProblem or None
            The problem, or None when a document of the format may use `name`. For Zarr
            v3, a name may be used when it is a valid extension name under the spec.
        """
        return name_problem(name, at)

    @classmethod
    def _well_named(cls, name: str) -> bool:
        """Return whether a document of the format may use `name` for this kind.

        `_name_problem` decides.
        """
        return cls._name_problem(name, ()) is None

    @classmethod
    def _filed_under(cls, name: str) -> tuple[str | None, dict[str, JSONValue] | None]:
        """Interpret a name that a document uses.

        By default a name is filed as itself and encodes nothing. A kind whose names
        encode configuration overrides this. For example, the v3 data type `r16` is
        filed under `r*` with `{"bits": 16}`.

        Parameters
        ----------
        name : str
            A name as a document writes it.

        Returns
        -------
        tuple of (str or None, dict or None)
            The name the definition is filed under, and the configuration encoded in the
            name. `(name, None)` by default. `(None, None)` for a name that no document
            uses and that exists only to file a definition.
        """
        return name, None

    def _carrying_name(self, configuration: Mapping[str, JSONValue]) -> str | None:
        """Return the name that encodes `configuration` for this definition.

        This is the inverse of `filed_under`. For example, `r*` with `{"bits": 16}`
        gives `r16`. Returns None when this definition's names encode nothing.
        """
        return None

    @classmethod
    def _named_configuration(
        cls, value: object
    ) -> tuple[str | None, Mapping[str, object] | None, Problems]:
        """Split `value`, a declaration as a document of the format writes it.

        Returns
        -------
        tuple
            `(name, configuration, problems)`. See `named_configuration`.
        """
        return named_configuration(value)

    @classmethod
    def _envelope_problems(cls, value: object, loc: Loc = ()) -> Problems:
        """Return every reason `value` is not a valid envelope for this kind.

        The contents of the configuration are not checked.

        Parameters
        ----------
        value : object
            A declaration.
        loc : Loc, optional
            The location of the declaration. Nesting depth is counted from the root,
            where `loc` places the declaration.

        Returns
        -------
        Problems
            The problems, located in the declaration.
        """
        return envelope_problems(value, loc, declaration=declaration_type(cls))

    @classmethod
    def _must_understand(cls, json: JSONValue | UNSET) -> bool:
        """Return whether a reader must understand `json`, a declaration of this kind.

        A kind without an envelope, such as an extra field, overrides this.

        Parameters
        ----------
        json : JSONValue or UNSET
            The declaration as written, or `UNSET` when it is not JSON.

        Returns
        -------
        bool
            False when this kind may say `"must_understand": false` and `json` has that
            member.
        """
        return not (
            _may_be_ignored(cls) and is_object(json) and json.get("must_understand") is False
        )

    @classmethod
    def _envelope_json(cls, name: str, configuration: Mapping[str, JSONValue]) -> JSONValue:
        """Return a declaration with `name` and `configuration` as a document writes it.

        The result is the shortest form every reader of the format accepts. For v3 this
        is an object, without `configuration` when the configuration is empty.
        """
        if len(configuration) != 0:
            return {"name": name, "configuration": configuration}
        return {"name": name}

    @classmethod
    def _unclaimed_json(
        cls, json: JSONValue, name: str, configuration: Mapping[str, JSONValue]
    ) -> JSONValue:
        """Return an unclaimed declaration of this kind as a document writes it.

        Parameters
        ----------
        json : JSONValue
            The declaration as written.
        name : str
            The name of the declaration.
        configuration : Mapping of str to JSONValue
            The configuration as written.

        Returns
        -------
        JSONValue
            By default, `_envelope_json(name, configuration)`.
        """
        return cls._envelope_json(name, configuration)

    @classmethod
    def _refined(
        cls, data: object, loc: Loc, definition: Definition[Any] | None
    ) -> tuple[JSONValue | UNSET, Problems]:
        """Refine `data`, a declaration of this kind, to JSON.

        By default nothing keeps a declaration from being read. What it may hold is
        decided by the checks that read it, each by its annotation. These are its
        envelope's check, then its definition's configuration, or `_unread` when nothing
        claims it. Each runs on the declaration as written when it is not JSON, so every
        problem is reported.

        Parameters
        ----------
        data : object
            The declaration as written.
        loc : Loc
            The location of the declaration.
        definition : Definition or None
            The definition that claims the declaration, if any.

        Returns
        -------
        tuple of (JSONValue or UNSET, Problems)
            The JSON that a resolved declaration holds, or `UNSET` when `data` is not
            JSON. Then every problem that keeps a definition from reading the
            declaration at all, which is none by default.
        """
        refined, found = refine_json(data, loc)
        return (UNSET if len(found) != 0 else refined), ()

    @classmethod
    def _input_value(cls, data: object) -> object:
        """Return the value that `loc` points to in `data`, for `with_input`.

        For most kinds, `data` is the declaration at `loc`. `ExtraFieldDefinition` wraps
        a document member as `{name: value}` while `loc` points to the member's value.
        """
        return data

    @classmethod
    def _not_json(cls, data: object, loc: Loc) -> Problems:
        """Return every reason `data`, a declaration at `loc`, is not JSON."""
        return refine_json(data, loc)[1]

    @classmethod
    def _unread(cls, data: object, json: JSONValue | UNSET, loc: Loc) -> Problems:
        """Return the problems of a declaration that no definition reads.

        The envelope's problems are not included. The configuration must be JSON. A
        declaration is also unread when it has no name a definition could claim. Its
        configuration is still checked.

        Parameters
        ----------
        data : object
            The declaration as written.
        json : JSONValue or UNSET
            The declaration as `_refined` refined it.
        loc : Loc
            The location of the declaration.

        Returns
        -------
        Problems
            Each reason the configuration is not JSON.
        """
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
        """Return the message for a name that encodes undeclared members.

        This is for a kind whose names encode configuration.

        Parameters
        ----------
        family : str
            The name the definition is filed under.
        name : str
            The name as written.
        keys : Sequence of str
            The members that `name` encodes and the definition does not declare.

        Returns
        -------
        str
            The message. By default it names the members.
        """
        return (
            f"expected a name that {family!r} reads, got {shown(name)}, which encodes "
            f"{said(keys)} that it does not declare"
        )

    @classmethod
    def _in_configuration(cls, loc: Loc, place: Loc) -> Loc:
        """Return the location in the document of a location in a configuration.

        Parameters
        ----------
        loc : Loc
            The location of the declaration.
        place : Loc
            A location in the declaration's configuration. `()` is the configuration
            itself.

        Returns
        -------
        Loc
            Under `configuration` for v3. Under the declaration itself for a format that
            writes the parameters next to the name.
        """
        return (*loc, "configuration", *place)

    @classmethod
    def _name_loc(cls, loc: Loc) -> Loc:
        """Return the location of the name of an object declaration at `loc`.

        For v3 this is under `name`.
        """
        return (*loc, "name")

    @classmethod
    def _alias_problems(
        cls, alias: TypeAliasType, definition: Definition[Any], loc: Loc
    ) -> Problems:
        """Return the problems with `definition` in a member annotated with `alias`.

        `alias` is one of this kind's `declaration_aliases`, and `loc` is the location
        of the declaration. Empty by default. A kind with an alias that admits only some
        of its definitions overrides this. For example, `ZarrV3StaticCodecDeclaration`
        admits only codecs of static size.
        """
        return ()

    def __init_subclass__(
        cls, *, kind: bool = False, format: Literal[2, 3] | None = None, **kwargs: object
    ) -> None:
        """Register a subclass, and mark it as a kind when `kind` is true.

        The mark applies to the class and not to its subclasses. The
        `declaration_aliases` in the class's own namespace are registered for the class.

        Parameters
        ----------
        kind : bool, optional
            Whether the class is a kind. Defaults to False.
        format : {2, 3}, optional
            The Zarr format of the documents that contain declarations of the kind.
            Required for a kind, and given only for a kind.
        **kwargs : object
            Passed to the next `__init_subclass__`.

        Raises
        ------
        TypeError
            If a kind is declared without a format of 2 or 3, or a format is given for a
            class that is not a kind.
        """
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
        """Return what is wrong with the attributes a kind adds.

        Returns None if nothing is wrong, or if the kind adds no attributes.
        """
        return None

    @property
    def requires_configuration(self) -> bool:
        """Whether a document must write a configuration.

        True when the TypedDict has a required member.
        """
        return len(typeddict_keys(self.configuration).required) != 0

    def _check_configuration(self, value: object, loc: Loc = ()) -> tuple[C | None, Problems]:
        """Type-check `value` as this definition's configuration.

        The envelope of each nested declaration is also checked.
        `zarr_metadata.typed_json.check` does only the type check. Returns the
        configuration or None, and every problem.
        """
        configuration, problems = _configuration_checked(value, self.configuration, loc)
        return configuration, with_input(problems, value, loc)

    def read_configuration(self, value: object, loc: Loc = ()) -> tuple[C | None, Problems]:
        """Type-check `value`, then check it with the rules.

        The rules run only on a configuration that passed the type check, including its
        bounds, and whose nested declarations are well formed. A rule never receives a
        member of the wrong type, a member out of bounds, or a member the type does not
        allow. No context reads the nested declarations here, and the rules receive none
        of them. A rule about a nested declaration (for example, a struct field whose
        type has values of varying size) finds nothing to check. `resolve` reads the
        declaration in a context and runs every rule.

        Parameters
        ----------
        value : object
            The configuration as written.
        loc : Loc, optional
            The location of the configuration. Every problem is located under it.
            Defaults to the root.

        Returns
        -------
        tuple of (C or None, Problems)
            The checked configuration and every problem. The configuration is None when
            the type check finds a problem other than `unknown_key`, or when a rule
            yields any problem. A member reported as `unknown_key` is left out of the
            configuration.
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
    """Return what makes a definition unusable, or None if it is usable.

    This runs before the configuration is examined.
    """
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
    """Return the attributes that `kind` declares as functions.

    These are the attributes whose annotation is a `Callable`.
    """
    return tuple(
        attribute
        for attribute, annotation in get_type_hints(kind).items()
        if get_origin(annotation) is Callable
    )


def filed_under(
    kind: type[Definition[Any]], name: str
) -> tuple[str | None, dict[str, JSONValue] | None]:
    """Interpret a name that a document uses.

    A name is filed as itself and encodes nothing, unless the kind's names encode
    configuration. The v3 data type `r16` is filed under `r*` and encodes `{"bits":
    16}`. The v2 data type `<f8` is filed under `float` and encodes `{"byteorder": "<",
    "itemsize": 8}`.

    Parameters
    ----------
    kind : type of Definition
        The kind of the declaration.
    name : str
        A name as a document writes it.

    Returns
    -------
    tuple of (str or None, dict or None)
        The name the definition is filed under, and the configuration encoded in the
        name. The configuration is None when the name encodes nothing. `r*` itself gives
        `(None, None)`, because no document uses it.
    """
    return kind._filed_under(name)


@dataclass(frozen=True, kw_only=True, slots=True, repr=False)
class WithFillValue(Definition[C]):
    """A definition of a type whose arrays have a fill value.

    It adds the JSON shape of the fill value, the rules for it, its canonical spelling,
    its default, and its spelling of non-finite numbers. This is not a kind. The data
    type kind of each format derives from it, so `fill_value_problems` can check a fill
    value for either format.

    Raises
    ------
    TypeError
        If `fill_value` has a part that no checker reads, or holds a declaration. Also
        in every case `Definition` lists.
    """

    fill_value: object = JSONValue
    """The JSON shape of a fill value, as an annotation such as `Int8FillValue`.

    The checker reads it the way it reads a configuration's members, including any
    range. Defaults to `JSONValue`.
    """
    fill_value_rules: Callable[[C, Nested, Any], Iterable[ValidationProblem]] = no_rules
    """A function that yields each problem the shape of a fill value cannot express.

    It is called with the configuration, the nested declarations as the context read
    them, and the typed fill value. Each problem is located in the fill value. Defaults
    to `no_rules`.
    """
    fill_value_canonical: Callable[[C, Nested, Any], JSONValue] = fill_value_as_written
    """A function that returns a fill value in its single canonical spelling.

    It is called with the same arguments as `fill_value_rules`, on a fill value without
    problems. Two fill values are the same value of the type exactly when their
    canonical spellings are the same JSON text. Defaults to `fill_value_as_written`.
    """
    fill_value_default: Callable[[C, Nested], JSONValue | UNSET] = no_fill_value_default
    """A function that returns the fill value of an array built without one.

    It is called with the configuration and the nested declarations. A model's
    `create_default` uses it. For example, `int8` gives `0`. It returns `UNSET` when the
    type has no default. Defaults to `no_fill_value_default`.
    """
    fill_value_named: Callable[[C, Nested, Any], JSONValue | UNSET] = no_fill_value_named
    """A function that rewrites each non-finite number in a fill value.

    The non-finite numbers are NaN, Infinity and -Infinity, which JSON text holds only
    as bare tokens. The function writes each in this type's spelling, such as `"NaN"`
    for a float's NaN. It is called with the same arguments as `fill_value_rules`. It
    returns `UNSET` when the fill value has no such number. Defaults to
    `no_fill_value_named`, which always returns `UNSET`.
    """

    def _refusal(self) -> str | None:
        try:
            _fill_value_parser(self.fill_value)
        except TypeError as error:
            return f"{self.name!r}: fill_value: {error}"
        return None


@functools.cache
def _fill_value_parser(annotation: object) -> Parser:
    """Return the checker for a fill value's JSON shape, compiled once.

    Raises
    ------
    TypeError
        If a part of `annotation` has no checker, or holds a declaration. The message
        names the part.
    """
    return parser(annotation, _no_declaration)


def kind_of(definition: object) -> type[Definition[Any]] | None:
    """Return the kind of `definition`.

    Parameters
    ----------
    definition : object
        A definition.

    Returns
    -------
    type of Definition or None
        The nearest class in the MRO of `definition` that was declared with `kind=True`.
        None for a definition with no kind, which no context can file, and for a value
        that is not a definition.
    """
    return _kind_of_class(type(definition))


@functools.lru_cache(maxsize=256)
def _kind_of_class(cls: type[object]) -> type[Definition[Any]] | None:
    """Return the kind of a definition whose class is `cls`.

    This is the cached lookup behind `kind_of`. It walks the MRO once per class. The
    cache is bounded, and a class created on each call is not kept forever.
    """
    return next((base for base in cls.__mro__ if _declares_kind(base)), None)


def format_of(kind: type[Definition[Any]]) -> Literal[2, 3]:
    """Return the Zarr format of the documents that contain declarations of `kind`.

    Parameters
    ----------
    kind : type of Definition
        A kind.

    Returns
    -------
    {2, 3}
        The format the kind declares.

    Raises
    ------
    TypeError
        If `kind` is not a kind.
    """
    found = as_kind(kind)._format
    if found is None:  # a kind cannot be declared without one
        msg = f"{kind!r} declares no format"
        raise TypeError(msg)
    return found


def _declares_kind(cls: type[object]) -> TypeGuard[type[Definition[Any]]]:
    """Return whether `cls` itself was declared with `kind=True`.

    The mark is read from the class's own namespace, which a subclass does not share.
    """
    return vars(cls).get("_is_kind") is True and issubclass(cls, Definition)


@functools.lru_cache(maxsize=256)
def _kind_named(kind: object) -> type[Definition[Any]] | None:
    """Return the kind that `kind` refers to, without type arguments, or None.

    This is the cached lookup behind `as_kind`. It runs once per form of a kind
    (`CodecDefinition`, `CodecDefinition[Any]`). The cache is bounded, and a class
    created on each call is not kept forever.
    """
    origin = get_origin(kind) or kind
    if isinstance(origin, type) and _declares_kind(origin):
        return origin
    return None


def as_kind(kind: object) -> type[Definition[Any]]:
    """Return the kind that `kind` refers to, without type arguments.

    A context files definitions by kind. A declaration is therefore read as a kind
    (`CodecDefinition`, or `CodecDefinition[Any]`). It is never read as the base
    `Definition` or as a class that declares no kind. Nothing is filed under those, and
    a declaration read as one would never be checked.

    Parameters
    ----------
    kind : object
        A kind, with or without type arguments.

    Returns
    -------
    type of Definition
        The kind.

    Raises
    ------
    TypeError
        If `kind` refers to no kind.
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
    """Return the kind of declaration held by a member annotated with `annotation`.

    Parameters
    ----------
    annotation : object
        The annotation of a member.

    Returns
    -------
    type of Definition or None
        The kind, such as `CodecDefinition` for `ZarrV3CodecDeclaration`. None if the
        member holds no declaration.
    """
    if not is_alias(annotation):
        return None
    return _DECLARATION_KINDS.get(annotation)


class Context(Protocol):
    """The definitions a declaration is read against, for one Zarr format.

    Reading a declaration needs two things from a context: the Zarr format of the
    documents it reads, and which definition of a kind claims a name. `ZarrV3Context`
    and `ZarrV2Context` implement this protocol, each with one slot per kind of
    declaration its format has. Any other object that provides `zarr_format` and
    `claimant` also implements it. `resolve` reads a declaration in any `Context`.
    """

    @property
    def zarr_format(self) -> Literal[2, 3]:
        """The Zarr format of the documents this context reads."""
        ...

    def claimant(self, kind: type[D], name: str) -> D | None:
        """Return the definition of `kind` in this context that claims `name`.

        Parameters
        ----------
        kind : type of Definition
            The kind of the declaration.
        name : str
            A name as a document writes it.

        Returns
        -------
        Definition or None
            The definition, or None if no definition claims `name`.
        """
        ...


@dataclass(frozen=True, slots=True)
class _NestedDeclaration:
    """A declaration that the check found in a configuration or a document.

    It holds the declaration's location (`loc`), its kind (`kind`) and its JSON. The
    checker returns this in place of the JSON wherever a declaration alias appears.
    `_typed` collects each one, and its caller puts its JSON back. It is carried in the
    value instead of being recorded separately, so a union branch that did not match
    leaves nothing behind.
    """

    loc: Loc
    kind: type[Definition[Any]]
    json: JSONValue | UNSET
    """The declaration as JSON, as its kind's `_refined` refines it.

    `UNSET` when it is not JSON.
    """
    alias: TypeAliasType
    """The declaration alias that annotates the member holding the declaration."""
    written: object
    """The declaration as written."""
    problems: Problems
    """Every problem that keeps a definition from reading the declaration at all.

    The kind's `_refined` finds them. They are located in the input.
    """


class _DeclarationParser:
    """The parser of a member that holds a declaration.

    It refines the declaration where it sits with its kind's `_refined`, and passes it
    on as a `_NestedDeclaration`. It never reports a problem of the member's type.
    Whoever reads the declaration (`check` without a context, `resolve` with one) checks
    it and reports what it finds.

    Parameters
    ----------
    kind : type of Definition
        The kind of the declaration.
    alias : TypeAliasType
        The declaration alias that annotates the member.
    """

    def __init__(self, kind: type[Definition[Any]], alias: TypeAliasType) -> None:
        self.kind = kind
        self.alias = alias

    def __call__(self, value: object, loc: Loc) -> Parsed:
        refined, found = self.kind._refined(value, loc, None)
        return _NestedDeclaration(loc, self.kind, refined, self.alias, value, found), ()


def _declaration(annotation: object) -> Parser | None:
    """Return the parser for a member that holds a declaration, or None.

    This is the one checker shape that this module defines. Returns None when
    `annotation` is not a declaration alias.
    """
    kind = declaration_kind(annotation)
    if kind is None or not is_alias(annotation):
        return None
    return _DeclarationParser(kind, annotation)


def _vetting(annotation: object) -> Parser | None:
    """Return `_declaration(annotation)` after rejecting an unreadable annotation.

    A member typed with one of the envelope's own TypedDicts (`ZarrV3NamedConfigJSON` or
    `ZarrV3MandatoryNamedConfigJSON`) is checked as plain JSON. Its name would never be
    mapped to a definition and its configuration would never be checked. A TypedDict
    that does not declare what it allows for members it does not declare is open, and
    such a member would never be reported.

    Raises
    ------
    TypeError
        If `annotation` is one of the envelope's TypedDicts, or a TypedDict that does not
        declare what it allows for members it does not declare.
    """
    if annotation is ZarrV3NamedConfigJSON or annotation is ZarrV3MandatoryNamedConfigJSON:
        msg = (
            "a member typed ZarrV3DeclarationJSON or ZarrV3MandatoryDeclarationJSON checks as "
            "plain JSON, and is never read as a declaration; annotate it with the "
            "declaration alias of its kind: "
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
    """Reject a declaration alias in the annotation of a fill value.

    A fill value is a value of its data type and never contains a declaration. Returns
    None for any other annotation.

    Raises
    ------
    TypeError
        If `annotation` is a declaration alias.
    """
    if is_alias(annotation) and declaration_kind(annotation) is not None:
        name = annotation.__name__
        msg = f"{name} holds a declaration, and a fill value is a value of its data type"
        raise TypeError(msg)
    return None


@functools.cache
def _vet(configuration: type, zarr_format: int | None) -> None:
    """Reject a configuration that no definition could read with.

    Parameters
    ----------
    configuration : type
        The configuration TypedDict of a definition.
    zarr_format : int or None
        The Zarr format of the definition's kind, or None for a definition with no kind.

    Raises
    ------
    TypeError
        If `configuration` is not a TypedDict, has a part that no checker reads, or
        holds a declaration of the other Zarr format. The message says what is wrong.
    """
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
    """A TypedDict's checker, compiled once.

    Attributes
    ----------
    parse : Parser
        The checker.
    nests : bool
        Whether a value of the TypedDict can contain a nested declaration.
    """

    parse: Parser
    nests: bool


class _Meeting:
    """A checker leaf that records whether it met a declaration.

    It returns what `_declaration` returns. `met` is True once an annotation it was
    called with is a declaration alias.
    """

    def __init__(self) -> None:
        self.met = False

    def __call__(self, annotation: object) -> Parser | None:
        found = _declaration(annotation)
        self.met = self.met or found is not None
        return found


@functools.cache
def _checker(shape: type) -> _Checker:
    """Return the checker for `shape`, a TypedDict, compiled once.

    Raises
    ------
    TypeError
        If a part of `shape` has no checker. The message names the part.
    """
    meeting = _Meeting()
    parse = parser(shape, meeting)
    return _Checker(parse, meeting.met)


@functools.cache
def declaring_members(shape: type) -> frozenset[str]:
    """Return the members of `shape`, a TypedDict, whose values may hold a declaration.

    A context reads these members. A search for declarations walks only these members.

    Parameters
    ----------
    shape : type
        The TypedDict of a document.

    Returns
    -------
    frozenset of str
        The names of the members.
    """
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
    """Check `value` as `shape`, leaving each nested declaration where it was found.

    Returns
    -------
    tuple
        The typed value, every problem, and the nested declarations in order.
    """
    checker = _checker(shape)
    typed, found = checker.parse(value, loc)
    if not checker.nests:
        return typed, found, ()
    nested: list[_NestedDeclaration] = []
    _collect(typed, nested)
    return typed, found, tuple(nested)


def _collect(value: object, nested: list[_NestedDeclaration]) -> None:
    """Append to `nested` each nested declaration inside `value`, in order."""
    if isinstance(value, _NestedDeclaration):
        nested.append(value)
    elif is_tuple(value):
        for entry in value:
            _collect(entry, nested)
    elif is_object(value):
        for entry in value.values():
            _collect(entry, nested)


def _as_written(declaration: _NestedDeclaration) -> JSONValue:
    """Return a nested declaration as it was written.

    Returns None when it is not JSON, which reading it reports.
    """
    return None if declaration.json is UNSET else declaration.json


def _without_unknown_envelope_keys(
    declaration: _NestedDeclaration, unknown_keys: Mapping[Loc, set[str | int]]
) -> JSONValue:
    """Return a nested declaration as written, without its unknown envelope members.

    `unknown_keys` holds, for the location of each envelope, the names of the members
    that the check of the envelope reported as unknown.
    """
    written = _as_written(declaration)
    keys = unknown_keys.get(declaration.loc)
    if keys is None or not isinstance(written, Mapping):
        return written
    return {key: value for key, value in written.items() if key not in keys}


def _put_back(
    value: object,
    put: Callable[[_NestedDeclaration], JSONValue],
    nested: Sequence[_NestedDeclaration],
) -> object:
    """Replace each nested declaration inside `value` with the result of `put`.

    `nested` holds the declarations the checker returned inside `value`. `value` is
    returned unchanged when there are none.
    """
    if len(nested) == 0:
        return value
    return _putting_back(value, put)


def _putting_back(value: object, put: Callable[[_NestedDeclaration], JSONValue]) -> object:
    """Replace each nested declaration inside `value`, walking it recursively.

    `_put_back` calls this for a value that contains nested declarations.
    """
    if isinstance(value, _NestedDeclaration):
        return put(value)
    if is_tuple(value):
        return tuple(_putting_back(entry, put) for entry in value)
    if is_object(value):
        return {key: _putting_back(entry, put) for key, entry in value.items()}
    return value


def _usable(problems: Sequence[ValidationProblem]) -> bool:
    """Return whether a value with these problems can still be read.

    Only `unknown_key` problems are allowed.
    """
    return all(found.kind == "unknown_key" for found in problems)


def read_only(configuration: C) -> C:
    """Return `configuration` as a read-only view.

    A definition's functions receive the configuration in this form. A function that
    assigns a member fails. Only the top-level members are read-only. The value a member
    holds (for example, an object in a struct's `fields`) is passed as is. While a
    configuration is being read, that value can be mutable, and a function that writes
    into it changes the configuration. An accepted declaration's configuration is
    already read-only at every level.

    Parameters
    ----------
    configuration : C
        A declaration's own configuration.

    Returns
    -------
    C
        A `MappingProxyType` over `configuration`.
    """
    return cast("C", MappingProxyType(cast("Mapping[str, JSONValue]", configuration)))


def asked(definition: Definition[Any], what: str, ask: Callable[[], T], at: Loc | None = None) -> T:
    """Return the result of `ask`, which calls the function `what` of `definition`.

    A definition's functions are the extension author's code. If one raises an
    exception, a note is added and the exception propagates. The note says which
    definition's function raised it and, when known, where the reader was reading.

    Parameters
    ----------
    definition : Definition
        The definition whose function is called.
    what : str
        The name of the function, for the note.
    ask : Callable
        A function of no arguments that calls the definition's function.
    at : Loc, optional
        The location being read, for the note. Defaults to None, for unknown.

    Returns
    -------
    T
        What `ask` returns.
    """
    try:
        return ask()
    except Exception as error:
        error.add_note(_raised_by(definition, what, at))
        raise


def _raised_by(definition: Definition[Any], what: str, at: Loc | None) -> str:
    """Return the note added to an exception raised by a definition's function.

    The note names `definition`, the function `what` and, when `at` is not None, the
    location being read.
    """
    where = "" if at is None else f", reading {at!r}"
    return f"raised by the {what} of {definition.name!r}{where}"


def ruled(
    definition: Definition[Any], ask: Callable[[], Iterable[ValidationProblem]], at: Loc
) -> Problems:
    """Return the problems that a definition's rules yield, located under `at`.

    Rules are the extension author's code. If they raise an exception, a note is added
    that says which definition's rules raised it and where they were reading.

    Parameters
    ----------
    definition : Definition
        The definition whose rules are called.
    ask : Callable
        A function of no arguments that calls the rules.
    at : Loc
        The location that prefixes each problem.

    Returns
    -------
    Problems
        The problems, each located under `at`.

    Raises
    ------
    TypeError
        If the rules yield a value that is not a `ValidationProblem`.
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
    """Return `problems`, each located under `prefix`.

    The input may be lazy, because a kind's `_envelope_problems` may return an iterator.
    """
    found = tuple(problems)
    if len(found) == 0:
        return ()
    return tuple(dataclasses.replace(each, loc=(*prefix, *each.loc)) for each in found)


def _as_read(declaration: _NestedDeclaration) -> object:
    """Return a nested declaration as it is read.

    This is its JSON, or the declaration as written when it is not JSON.
    """
    return declaration.written if declaration.json is UNSET else declaration.json


def _envelope(declaration: _NestedDeclaration) -> Problems:
    """Return the problems with a nested declaration's envelope.

    They are located at the declaration. For a declaration that its kind does not read
    at all, the problems that keep it from being read are returned instead.
    """
    if len(declaration.problems) != 0:
        return declaration.problems
    found = declaration.kind._envelope_problems(_as_read(declaration), declaration.loc)
    return _located(declaration.loc, found)


def _unread_problems(declaration: _NestedDeclaration) -> Problems:
    """Return every problem with a nested declaration that no context reads.

    These are its envelope's problems, and its configuration's problems as its kind's
    `_unread` finds them.
    """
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
    """Return `declaration` relocated to `loc`.

    The reasons it is not JSON are relocated with it.
    """
    problems = tuple(
        dataclasses.replace(each, loc=(*loc, *each.loc[len(declaration.loc) :]))
        for each in declaration.problems
    )
    return dataclasses.replace(declaration, loc=loc, problems=problems)


def _configuration_checked(
    value: object, shape: type[T], loc: Loc = ()
) -> tuple[T | None, Problems]:
    """Check `value` as `shape`, and check the envelope of each nested declaration.

    `Definition.read_configuration` starts with this step. The type check is the one
    `typed_json.check` makes. A member typed with a declaration alias holds a
    declaration, and its envelope is checked the same way as in a document. A
    `must_understand` of `false` on a kind that does not support it, such as a data
    type, is a problem of the configuration, and no value is returned. An extra envelope
    member is reported as `unknown_key` and left out, and the value is still returned.
    The check refines `value` as it goes, so a part that is not JSON is reported where
    it sits, beside every other problem. No context reads a nested declaration here, so
    its configuration is checked as an unread one (`_unread`).

    Returns
    -------
    tuple of (T or None, Problems)
        The typed value and every problem. The value is None when a problem other than
        `unknown_key` is found.
    """
    typed, found, nested = _typed(shape, value, loc)
    nested_problems = tuple(
        problem for declaration in nested for problem in _unread_problems(declaration)
    )
    problems = (*found, *nested_problems)
    if not _usable(problems):
        return None, problems

    # An unknown key is the only problem that still leaves a usable value. The problems
    # the envelope check reported decide which keys are left out, for every kind of
    # declaration.
    unknown_keys: dict[Loc, set[str | int]] = {}
    for issue in nested_problems:
        if len(issue.loc) != 0:
            unknown_keys.setdefault(issue.loc[:-1], set()).add(issue.loc[-1])
    restored = _put_back(
        typed, lambda declaration: _without_unknown_envelope_keys(declaration, unknown_keys), nested
    )
    return cast("T", restored), problems


@dataclass(frozen=True, slots=True)
class TypedDocument(Generic[T]):
    """A document as its TypedDict types it.

    No context has yet read its declarations and extra fields.
    """

    document: T | None
    """The members the TypedDict declares, refined and typed as the TypedDict.

    Every required member is there, and each member holds what its annotation says. A
    declaration's envelope is checked only in part, as described below.

    None when the document is not that. This happens when a key is not a string, when a
    required member is missing, and when a member has a problem of its type. In a
    document that takes no other members (a v2 group), it also happens when the
    document has a key the TypedDict does not declare. It also happens when a member
    holds a declaration that is not JSON, has no name, or has a configuration that is
    not an object (`_named`). A declaration is not JSON when a value in it has no JSON
    type or is nested past the depth limit. A model is built only from a typed
    document. A check of one member against another runs only on a typed document.

    The rest of a declaration's envelope is not checked here. A `must_understand` that
    is not a boolean, or a member the envelope does not declare, is reported when the
    context reads the declaration. A check reads each declaration as the context read
    it, not from here.
    """
    members: dict[str, object]
    """Each member the TypedDict declares that has no problem of its type, refined, by name.

    The members are present whether or not `document` is None. When `document` is not
    None, it holds the same members. The declarations a context reads are read from
    here (`read_member`). `read_member` also takes from here whether a v2 `compressor`
    or `filters` is `null`. A declaration is here as written, or None when it is not
    JSON. `declarations` gives the location of each declaration.
    """
    declarations: tuple[_NestedDeclaration, ...]
    """Each declaration held by a member that has no problem of its type, in order.

    Each is located in the input. They are present whether or not `document` is None, so
    each is read on its own.
    """
    extension_fields: dict[str, object]
    """Each member the TypedDict does not declare, as written, keyed by name.

    A context reads them.
    """
    problems: Problems
    """Every reason a member is not what its annotation says.

    Each is located in the document.
    """


def typed_document(doc: Mapping[object, object], shape: type[T], at: Loc = ()) -> TypedDocument[T]:
    """Type `doc`, a document, as `shape`, its TypedDict.

    This is the first step of reading a document, before any context reads its
    declarations and extra fields. The document is checked by the checker its TypedDict
    compiles to, which refines each value where it reads it. Each member is checked on
    its own, and a problem in one does not hide a problem in another. Each declaration
    is passed on for a context to read, as its kind refines it. A member that an open
    TypedDict does not declare is an extra field. It is passed on as written, for the
    definition in the context that claims its name.

    Parameters
    ----------
    doc : Mapping
        The document.
    shape : type
        The TypedDict of the document.
    at : Loc, optional
        The location of the document in the input. Nesting depth counts from the root of
        the input. Defaults to the root.

    Returns
    -------
    TypedDocument
        The typed document. Its `document` is None unless `doc` is a `shape`. Its
        `members` holds each member that has no problem of its type. A context reads
        the declarations of those members.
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
    declaring = declaring_members(shape)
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
        cast("T", members) if sound else None,
        members,
        tuple(nested),
        extension_fields,
        problems,
    )


def read_found(
    declaration: _NestedDeclaration, context: Context, at: Loc = ()
) -> tuple[ResolvedDeclaration[Any], Problems]:
    """Read a declaration that `typed_document` found, in `context`.

    The declaration is read as `resolve` reads it, without being refined again. The
    member's alias is then checked to admit the definition that read the declaration.

    Parameters
    ----------
    declaration : _NestedDeclaration
        A declaration from `TypedDocument.declarations`.
    context : Context
        The context to read the declaration in.
    at : Loc, optional
        The location of the document that holds the declaration. Defaults to the root.

    Returns
    -------
    tuple of (ResolvedDeclaration, Problems)
        The resolved declaration and every problem, located in the document.

    Raises
    ------
    TypeError
        If `context` is of another Zarr format than the declaration's kind.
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


def read_member(
    typed: TypedDocument[Any], key: str, context: Context, at: Loc = ()
) -> tuple[ResolvedDeclaration[Any] | tuple[ResolvedDeclaration[Any], ...] | None, Problems]:
    """Read the declarations that a member of a typed document holds, in `context`.

    Each declaration is read the way `read_found` reads it. A member that is a
    declaration is read as that declaration. A member that is a list of declarations is
    read as each one, in order, and an empty list gives an empty tuple. A v2
    `compressor` or `filters` that is `null` is read as None: `typed_document` finds no
    declaration there. A `null` where the annotation takes one declaration and no
    `null` (a v3 `data_type`, a v2 `dtype`) is read as a declaration, and the context
    refuses it. A declaration nested deeper than an entry of the member's list is
    listed with the entries, and its position is not kept. No document a reader types
    has such a declaration.

    Parameters
    ----------
    typed : TypedDocument
        The document, typed by `typed_document`.
    key : str
        The name of the member. Its annotation holds a declaration
        (`declaring_members`), and it has no problem of its type
        (`TypedDocument.members`).
    context : Context
        The context to read the declarations in.
    at : Loc, optional
        The location of the document within the input document. Defaults to the root.

    Returns
    -------
    tuple of (ResolvedDeclaration or tuple of ResolvedDeclaration or None, Problems)
        The member as the context read it. Then every problem, located in the document.
        A member that holds a value that is not a declaration is still read, and the
        context's reading reports the reason.
    """
    depth = len(at)
    read: list[ResolvedDeclaration[Any]] = []
    problems: list[ValidationProblem] = []
    alone = False
    for declaration in typed.declarations:
        if declaration.loc[depth] != key:
            continue
        resolved, found = read_found(declaration, context, at)
        read.append(resolved)
        problems.extend(found)
        alone = alone or len(declaration.loc) == depth + 1
    if alone:
        return read[0], tuple(problems)
    if typed.members[key] is None:
        return None, ()
    return tuple(read), tuple(problems)


def named_configuration(
    value: object,
) -> tuple[str | None, Mapping[str, object] | None, Problems]:
    """Split a declaration into its name and configuration.

    A declaration is a bare name, or an object that contains a name.

    Parameters
    ----------
    value : object
        A declaration as a Zarr v3 document writes it.

    Returns
    -------
    tuple of (str or None, Mapping or None, Problems)
        `(name, configuration, problems)`. The name is None when `value` is not a
        declaration at all. The configuration is None when the bare name was written or
        `configuration` was left out. The only problem reported is a configuration that
        is present but not an object, at `("configuration",)`.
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
    """Return an empty mapping of nested declarations."""
    return {}


@dataclass(frozen=True, slots=True, kw_only=True)
class AcceptedDeclaration(Generic[D]):
    """A declaration that a definition in the context claimed and could read.

    It holds the name the declaration is written with, the definition, and the
    configuration the definition allowed. Accepted does not mean valid. `resolve` can
    return problems with an accepted declaration:

    - a problem with its envelope (an extra envelope member, or a `must_understand` of
      `false` on a kind that does not support it),
    - a member that its configuration TypedDict does not declare,
    - any problem of a nested declaration, which belongs to that declaration in
      `nested`.

    A codec or a storage transformer may say `"must_understand": false`. The declaration
    is read the same way with or without the member. With it, `must_understand` is
    False, and `to_json` and `canonical_of` keep the member.

    Two declarations are equal when they read the same, however each was spelled. For
    example, `"bytes"` and `{"name": "bytes"}` are one declaration. So are a blosc with
    and without the `typesize` that `noshuffle` ignores, because the definition's
    `canonical` removes it. Equal declarations have equal hashes.

    Raises
    ------
    TypeError
        If `definition` is not a definition of a kind, or is not the definition filed
        under `name`.
    """

    json: JSONValue
    """The declaration as written, refined (arrays as tuples).

    An envelope member it should not have is kept, and reported. Equality uses only
    its `must_understand` member.
    """
    name: str
    """The name the declaration is written with.

    For example `"r16"`, whose definition is filed under `r*`.
    """
    definition: D
    """The definition that read the declaration."""
    configuration: Mapping[str, JSONValue]
    """The configuration, type-checked and allowed by the rules.

    For raw bits, this is the configuration encoded in the name. Each nested declaration
    is written as its `to_json` writes it, whatever its spelling was. For example, a
    shard's `"crc32c"` and `{"name": "crc32c"}` are the same index codec.
    """
    nested: Nested = dataclasses.field(default_factory=_nothing_nested)
    """The declarations in the configuration, each as the context read it.

    They are keyed by location in the configuration. For example, a struct's field types
    are at `("fields", 0, "data_type")` and a shard's codecs are at `("codecs", 0)`. A
    definition's functions use this to inspect the declarations inside its own
    configuration.
    """
    read_as: type[Definition[Any]] = dataclasses.field(init=False, repr=False)
    """The kind the declaration was read as, which is the kind of its definition.

    It is derived from `definition`. It is not a constructor argument.
    """

    @property
    def must_understand(self) -> bool:
        """Whether a reader must understand the declaration.

        False for a codec, a storage transformer or an extra field that says
        `"must_understand": false`. The member does not change how the definition
        reads the declaration.
        """
        return self.read_as._must_understand(self.json)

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
        """Return the declaration as a document writes it.

        The configuration is as read. The envelope is the shortest form every reader
        accepts, except for a `must_understand` of `false`. A data type with nothing to
        configure is written as its bare name, which is how Zarr v3.0 writes core data
        types. Any other declaration is an object, `{"name": ...}`, because a Zarr v3.0
        reader does not accept a bare name in `codecs`
        (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L585-L592).
        A name that encodes its configuration, such as the raw bits name, is written
        alone.

        A codec or a storage transformer that says `"must_understand": false` is written
        with that member. A Zarr v3.0 reader does not accept the member in `codecs`.
        Without it, a reader that does not understand the declaration has to refuse the
        node.

        Returns
        -------
        JSONValue
            The declaration, sharing no objects with this one.
        """
        return copied(written_json(self))


@dataclass(frozen=True, slots=True, kw_only=True)
class UnclaimedDeclaration:
    """A declaration whose name no definition in the context claims.

    Its configuration is not checked. Accepting such declarations keeps the format open
    to extensions. `resolve` reports no problem for a declaration being unclaimed.

    It is equal to another unclaimed declaration when both are of the same kind, have
    the same name, and a document writes the same JSON text for both.

    Raises
    ------
    TypeError
        If `read_as` is not a kind, or `name` is not a name that a document may use for
        a declaration of that kind.
    """

    json: JSONValue
    """The declaration as written, refined (arrays as tuples).

    Equality uses what `to_json` writes, not this.
    """
    name: str
    """The name that no definition in the context claims."""
    read_as: type[Definition[Any]]
    """The kind the declaration was read as.

    A definition that claimed the name would be of this kind. Type arguments are
    removed.
    """
    configuration: Mapping[str, JSONValue] = dataclasses.field(init=False)
    """The configuration as written, not checked.

    Empty when no configuration is written. It is derived from `json`. It is not a
    constructor argument.
    """

    @property
    def must_understand(self) -> bool:
        """Whether a reader must understand the declaration.

        False for a codec, a storage transformer or an extra field that says
        `"must_understand": false`. A reader that does not understand the declaration
        may ignore it, and a model's `unclaimed_declarations` leaves it out.
        """
        return self.read_as._must_understand(self.json)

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
                "a declaration nothing in the context claims is named as a document names a "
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
        """Always None, because no definition claims the declaration.

        The property exists so that every resolved declaration has a `definition`.
        """
        return None

    @property
    def nested(self) -> Nested:
        """Always empty, because an unclaimed configuration is not read.

        The property exists so that every resolved declaration has a `nested`.
        """
        return _nothing_nested()

    def to_json(self) -> JSONValue:
        """Return the declaration as a document writes it.

        The result has the name and the configuration as written, in the envelope
        `AcceptedDeclaration.to_json` writes. The `"must_understand": false` of a codec
        or a storage transformer is kept. Other envelope members are left out. An
        unclaimed extra field is returned as written.

        Returns
        -------
        JSONValue
            The declaration, sharing no objects with this one.
        """
        return copied(written_json(self))


@dataclass(frozen=True, slots=True, kw_only=True)
class RefusedDeclaration(Generic[D]):
    """A declaration that could not be read.

    It is not a declaration at all, is not JSON, or was rejected by the definition that
    claims its name. The problems that say why are the ones `resolve` returns with it.
    They are not held here. It has no `configuration` and no `to_json`.

    Raises
    ------
    TypeError
        If `read_as` is not a kind, or `definition` is not a definition of that kind
        filed under `name`.
    """

    json: JSONValue | UNSET
    """The declaration as written, refined (arrays as tuples).

    `UNSET` when it is not JSON. No document can contain such a declaration.
    """
    name: str | None
    """The name the declaration is written with, or None when it has no name."""
    read_as: type[Definition[Any]]
    """The kind the declaration was read as. Type arguments are removed."""
    definition: D | None = None
    """The definition that claims the name and rejected the declaration.

    None when no definition in the context claims the name, or when the declaration has
    no name.
    """
    nested: Nested = dataclasses.field(default_factory=_nothing_nested)
    """The nested declarations, each as the context read it.

    Empty when the configuration was not checked against its TypedDict.
    """

    @property
    def must_understand(self) -> bool:
        """Whether a reader must understand the declaration.

        False for a codec, a storage transformer or an extra field that says
        `"must_understand": false`. True when the declaration is not JSON and `json` is
        `UNSET`.
        """
        return self.read_as._must_understand(self.json)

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
"""One declaration as read in a context.

It is an `AcceptedDeclaration`, an `UnclaimedDeclaration` or a `RefusedDeclaration`.
"""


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
"""The three classes of a resolved declaration."""


def _misread(definition: object, kind: type[Definition[Any]], name: object) -> str | None:
    """Return why `definition` cannot have read a declaration named `name` as a `kind`.

    Returns None when it can.
    """
    if not isinstance(definition, kind):
        return f"a declaration read as a {kind.__name__} is read by one, got {definition!r}"
    filed = definition.name
    if not isinstance(name, str) or filed_under(kind, name)[0] != filed:
        return (
            f"a declaration named {name!r} is read by the definition filed under it, got {filed!r}"
        )
    return None


def declaration_key(declaration: ResolvedDeclaration[Any]) -> tuple[object, ...]:
    """Return the key that `==` and `hash` use for a declaration.

    The key represents what the declaration means, not how it was spelled. Two
    declarations are equal when the parts a reader understands read the same, and the
    parts no reader interprets are written the same way. Declarations of different
    classes are never equal.

    Parameters
    ----------
    declaration : ResolvedDeclaration
        The declaration.

    Returns
    -------
    tuple
        The parts that are compared:

        - For an accepted declaration, the definition that read it, its configuration in
          the definition's canonical spelling as JSON text, the key of each nested
          declaration, and its `must_understand`.
        - For an unclaimed declaration, its kind, its name and the JSON text a document
          writes for it. Nothing interprets it. That JSON text includes a
          `must_understand` of `false`.
        - For a refused declaration, its kind, its name, the definition that rejected
          it, the JSON text as written, and the key of each nested declaration.
    """
    if isinstance(declaration, AcceptedDeclaration):
        definition = cast("Definition[Any]", declaration.definition)
        view = read_only(declaration.configuration)
        _, own = _spelled(definition, view)
        # Each nested declaration is compared by its own key, so its location is
        # cleared after `canonical` runs on the well-typed configuration.
        cleared: JSONValue = own
        for loc in declaration.nested:
            cleared = _replaced(cleared, loc, None)
        spelled = asked(definition, "canonical", lambda: json_text(cleared))
        return (
            "read",
            definition,
            spelled,
            _nested_key(declaration.nested),
            declaration.must_understand,
        )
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
    """Return each nested declaration's key with its location, sorted by location.

    `nested` holds the declarations in the order the configuration writes them. The
    order of the members of a JSON object means nothing, so the key is sorted by
    location. A shard that writes `index_codecs` before `codecs` has the same key as one
    that writes them the other way round. The items of an array keep their order, since
    their locations are their indices.
    """
    return tuple(
        sorted(
            ((loc, declaration_key(inner)) for loc, inner in nested.items()),
            key=lambda item: _location_order(item[0]),
        )
    )


def _location_order(loc: Loc) -> tuple[tuple[bool, str | int], ...]:
    """Return a sort key for a location.

    A member name and an array index are never compared with each other.
    """
    return tuple((isinstance(step, str), step) for step in loc)


def document_json(declaration: ResolvedDeclaration[Any]) -> JSONValue | UNSET:
    """Return a declaration as a document writes it, without copying.

    The result uses the declaration's own values. A writer serializes it without
    changing it. `to_json` returns a copy of it.

    Parameters
    ----------
    declaration : ResolvedDeclaration
        The declaration.

    Returns
    -------
    JSONValue or UNSET
        For an accepted or unclaimed declaration, what `to_json` writes. For a refused
        declaration, the JSON as written, or `UNSET` when it was not JSON.
    """
    if isinstance(declaration, RefusedDeclaration):
        return declaration.json
    return written_json(declaration)


def written_json(declaration: AcceptedDeclaration[Any] | UnclaimedDeclaration) -> JSONValue:
    """Return an accepted or unclaimed declaration as a document writes it.

    This is `document_json` for a declaration that is JSON. A name that encodes its
    configuration is written without a configuration.

    Parameters
    ----------
    declaration : AcceptedDeclaration or UnclaimedDeclaration
        The declaration.

    Returns
    -------
    JSONValue
        The declaration as written by its kind, not copied.
    """
    kind = declaration.read_as
    if isinstance(declaration, UnclaimedDeclaration):
        written = kind._unclaimed_json(
            declaration.json, declaration.name, declaration.configuration
        )
    elif kind._filed_under(declaration.name)[1] is not None:
        written = kind._envelope_json(declaration.name, {})
    else:
        written = kind._envelope_json(declaration.name, declaration.configuration)
    return _with_must_understand(written, declaration)


@functools.cache
def declaration_type(kind: type[Definition[Any]]) -> object:
    """Return the JSON type of a declaration of `kind`.

    Every alias of a kind names this type. For a kind with no alias the type is
    `ZarrV3MandatoryDeclarationJSON`. An extra field has no envelope. Its kind overrides
    `_envelope_problems` and does not use this type.
    """
    aliases = kind.declaration_aliases
    if len(aliases) == 0:
        return ZarrV3MandatoryDeclarationJSON
    return alias_value(aliases[0])


def _may_be_ignored(kind: type[Definition[Any]]) -> bool:
    """Return whether a declaration of `kind` may say `"must_understand": false`."""
    return declaration_type(kind) == ZarrV3DeclarationJSON


def _with_must_understand(
    written: JSONValue, declaration: AcceptedDeclaration[Any] | UnclaimedDeclaration
) -> JSONValue:
    """Return `written` with `"must_understand": false` added when `declaration` has it.

    `written` is the envelope a document writes for `declaration`. Without the member, a
    reader that does not understand the declaration has to refuse the node, so every
    spelling keeps it. A `must_understand` of `true` is left out, because an absent
    member means `true`.
    """
    if not _may_be_ignored(declaration.read_as) or declaration.must_understand:
        return written
    envelope: Mapping[str, JSONValue] = (
        written if isinstance(written, Mapping) else {"name": written}
    )
    return {**envelope, "must_understand": False}


def declaration_locations(definition: Definition[Any], configuration: JSONValue) -> tuple[Loc, ...]:
    """Return the location of each declaration that `configuration` holds.

    Parameters
    ----------
    definition : Definition
        The definition whose TypedDict types `configuration`.
    configuration : JSONValue
        A configuration, as JSON with arrays as tuples.

    Returns
    -------
    tuple of Loc
        The location of each declaration in a member typed with a declaration alias, in
        order.
    """
    return tuple(found.loc for found in _typed(definition.configuration, configuration, ())[2])


def item_at(value: JSONValue, path: Loc) -> JSONValue | UNSET:
    """Return the item of `value` at `path`.

    Parameters
    ----------
    value : JSONValue
        JSON with arrays as tuples.
    path : Loc
        The member names and array indices that lead to the item.

    Returns
    -------
    JSONValue or UNSET
        The item. `UNSET` when `path` does not lead into `value`.
    """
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
"""The declarations in a configuration, each as the context read it.

They are keyed by location in the configuration.
"""


def is_declaration(value: object) -> TypeGuard[ResolvedDeclaration[Any]]:
    """Return whether `value` is a resolved declaration.

    Parameters
    ----------
    value : object
        Any value.

    Returns
    -------
    bool
        True for an `AcceptedDeclaration`, an `UnclaimedDeclaration` or a
        `RefusedDeclaration`.
    """
    return isinstance(value, _DECLARATIONS)


def held(
    declaration: ResolvedDeclaration[D] | UNSET,
) -> AcceptedDeclaration[D] | UnclaimedDeclaration:
    """Return `declaration` as an accepted or unclaimed declaration.

    Parameters
    ----------
    declaration : ResolvedDeclaration or UNSET
        A declaration from a reading that found no problems. Such a reading holds no
        refused declaration.

    Returns
    -------
    AcceptedDeclaration or UnclaimedDeclaration
        `declaration` itself.

    Raises
    ------
    TypeError
        If `declaration` is a refused declaration or `UNSET`.
    """
    if isinstance(declaration, (AcceptedDeclaration, UnclaimedDeclaration)):
        return declaration
    msg = f"expected a declaration a read found nothing wrong with, got {declaration!r}"
    raise TypeError(msg)


def declarations_of(
    resolved: ResolvedDeclaration[Any], loc: Loc = ()
) -> Iterator[tuple[Loc, ResolvedDeclaration[Any]]]:
    """Yield `resolved` with its location, then each nested declaration recursively.

    A nested declaration is located where the document writes its place in the
    configuration, the way `resolve` locates problems. A declaration whose configuration
    was not checked has no nested declarations.

    Parameters
    ----------
    resolved : ResolvedDeclaration
        A declaration read in a context.
    loc : Loc, optional
        The location of `resolved`. Defaults to the root.

    Yields
    ------
    tuple of (Loc, ResolvedDeclaration)
        Each declaration with its location. A declaration comes before the declarations
        in its `nested`.
    """
    yield loc, resolved
    for place, inner in resolved.nested.items():
        yield from declarations_of(inner, resolved.read_as._in_configuration(loc, place))


def with_problems(
    declarations: Iterable[tuple[Loc, ResolvedDeclaration[Any]]],
    problems: Sequence[ValidationProblem],
) -> Iterator[tuple[Loc, ResolvedDeclaration[Any], Problems]]:
    """Yield each declaration with its location and the problems located inside it.

    A problem is listed under every declaration whose location is a prefix of the
    problem's `loc`. A problem with a shard's inner codec is listed under the inner
    codec and under the shard. A problem outside every declaration (with the fill value
    or the shape) is listed under none.

    A declaration's problems include those found when it was read, and those the
    document found with it in its position (its place in the pipeline, the chunk it
    receives, the array's shape). A declaration with no problems is valid in that
    position, and `canonical_of` can write it.

    Parameters
    ----------
    declarations : Iterable of (Loc, ResolvedDeclaration)
        Each declaration with its location. These come from a reading's
        `declarations()`, or from `declarations_of` applied to a declaration that
        `resolve` returned. `declarations_of` is in
        `zarr_metadata.definition._definition`. `zarr_metadata.definition` does not
        export it.
    problems : Sequence of ValidationProblem
        The problems found with the same declarations. These are the reading's
        `problems`, or the problems that `resolve` returned with the declaration.

    Yields
    ------
    tuple of (Loc, ResolvedDeclaration, Problems)
        Each declaration in the order given, with its location and its problems. When
        each declaration comes before its nested declarations, as `declarations_of`
        orders them, the last declaration that lists a problem is the innermost one
        containing it.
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
    """Return the configuration of `resolved`, typed as `definition` declares it.

    Parameters
    ----------
    resolved : ResolvedDeclaration
        A declaration read in a context.
    definition : Definition
        The definition expected to have read `resolved`.

    Returns
    -------
    C or None
        A copy of the configuration, as a plain `dict` typed as the TypedDict. It shares
        nothing with the declaration. None unless `resolved` is an `AcceptedDeclaration`
        whose definition equals `definition`. A definition equal to the one that read
        the declaration is enough, as with a pickled declaration.
    """
    if not isinstance(resolved, AcceptedDeclaration) or resolved.definition != definition:
        return None
    return cast("C", copied(resolved.configuration))


def fill_value_problems(
    data_type: ResolvedDeclaration[F], value: object, loc: Loc = ()
) -> Problems:
    """Return the problems with `value` as a fill value of `data_type`.

    `value` is refined to JSON first. If it is not JSON, only that is reported. It is
    then checked against the JSON shape that the data type's definition declares, and by
    the definition's `fill_value_rules`. A member the shape does not declare is reported
    and left out, and the rules check the rest. The rules receive the nested
    declarations of the configuration as the context read them. A struct can then check
    each field's fill value against that field's own type.

    Parameters
    ----------
    data_type : ResolvedDeclaration
        A data type declaration read in a context. When it is not an
        `AcceptedDeclaration`, `value` is checked only to be JSON.
    value : object
        The fill value.
    loc : Loc, optional
        The location of the fill value. It prefixes every problem. Defaults to the root.

    Returns
    -------
    Problems
        Every problem found.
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
    """Return `value` in the single canonical spelling of its value.

    The spelling comes from the data type's `fill_value_canonical`. Two fill values of a
    data type are the same value exactly when `json.dumps` writes the same text for
    their canonical spellings. `==` is not the same test, because it treats `-0.0` as
    equal to `0.0`.

    Parameters
    ----------
    data_type : ResolvedDeclaration
        A data type declaration read in a context.
    value : object
        A fill value of `data_type`.

    Returns
    -------
    JSONValue or UNSET
        The canonical spelling. `UNSET` when `fill_value_problems` finds any problem
        with `value`, including an `unknown_key` problem. When `data_type` is not an
        `AcceptedDeclaration`, a JSON `value` is returned as written, with arrays as
        tuples. The result for a problem is `UNSET` and not None, because None is the
        JSON `null`, which is a valid fill value.

    Raises
    ------
    TypeError
        If the definition's `fill_value_canonical` returns a value that is not JSON.
    """
    if len(fill_value_problems(data_type, value)) != 0:
        return UNSET
    refined, _ = refine_json(value, ())
    return spelled_canonically(data_type, refined)


def default_fill_value(data_type: ResolvedDeclaration[F]) -> JSONValue | UNSET:
    """Return the fill value of an array of `data_type` built without one.

    The data type's `fill_value_default` gives it. That function is the extension
    author's code. Its result is checked to be JSON, and not against the data type's
    fill value rules. A document built with the default is read, and that reading
    reports a default the type rejects. If the function raises an exception, a note is
    added that says which data type's default raised it.

    Parameters
    ----------
    data_type : ResolvedDeclaration
        A data type declaration read in a context.

    Returns
    -------
    JSONValue or UNSET
        The default fill value. `UNSET` when `data_type` is not an
        `AcceptedDeclaration`, or when the type has no default.

    Raises
    ------
    TypeError
        If the definition's `fill_value_default` returns a value that is neither JSON
        nor `UNSET`.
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
    """Return `value` in its canonical spelling, without checking it.

    `canonical_fill_value` checks `value` and then calls this. The data type's
    `fill_value_canonical` is the extension author's code. If it raises an exception, a
    note is added that says which data type's canonical spelling raised it.

    Parameters
    ----------
    data_type : ResolvedDeclaration
        A data type declaration read in a context.
    value : JSONValue
        A fill value of `data_type` with no problems.

    Returns
    -------
    JSONValue
        The canonical spelling. `value` itself when `data_type` is not an
        `AcceptedDeclaration`.

    Raises
    ------
    TypeError
        If the definition's `fill_value_canonical` returns a value that is not JSON.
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
    """Return `value` with each non-finite number in the data type's spelling.

    For example, a float's `NaN` is written as `"NaN"`. The spelling comes from the data
    type's `fill_value_named`. `value` is checked against the data type's fill value
    shape only. The fill value rules are not run. The data type's function is the
    extension author's code. If it raises an exception, a note is added that says which
    data type raised it.

    Parameters
    ----------
    data_type : ResolvedDeclaration
        A data type declaration read in a context.
    value : object
        A fill value of `data_type`.

    Returns
    -------
    JSONValue or UNSET
        The rewritten fill value. `UNSET` when `value` has no non-finite number, is not
        JSON, or is not of the data type's fill value shape. Also `UNSET` when
        `data_type` is not an `AcceptedDeclaration`.

    Raises
    ------
    TypeError
        If the definition's `fill_value_named` returns a value that is neither JSON nor
        `UNSET`.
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
    """Read `data`, one declaration, as a `kind` in `context`.

    `data` is refined to JSON as its kind refines declarations, and its envelope is
    checked. An extra envelope member, a `configuration` that is not an object, and a
    `must_understand` that is not a boolean are each a problem. A `must_understand` of
    `false` is also a problem on a data type, a chunk grid or a chunk key encoding. The
    spec does not support it there. The name is mapped to a definition in `context`.
    The configuration is checked against the definition's TypedDict and by its rules.
    Each nested declaration found by the check is read the same way, in the same
    context. A problem in a nested declaration belongs to that declaration and is
    reported at its location.

    Parameters
    ----------
    data : object
        The declaration as written.
    kind : type of Definition
        One of the kinds of a format, with or without type arguments. For v3 these are
        the kinds in `ZarrV3Kind`, and for v2 the kinds in `ZarrV2Kind`.
    context : Context
        A context of the Zarr format of `kind`.
    loc : Loc, optional
        The location of the declaration. It prefixes every problem. Defaults to the
        root.

    Returns
    -------
    tuple of (ResolvedDeclaration, Problems)
        The resolved declaration and every problem. The declaration is one of:

        - an `AcceptedDeclaration`, read by the definition that claims the name,
        - an `UnclaimedDeclaration`, when no definition in `context` claims the name, in
          which case the configuration is not checked,
        - a `RefusedDeclaration`, when the declaration could not be read, in which case
          the problems say why.

    Raises
    ------
    TypeError
        If `context` is not a context, `kind` is not a kind, or `context` is of another
        Zarr format than `kind`.
    """
    if not _implements_context(context):
        msg = f"a declaration is read in a context, such as CORE_AND_EXTENSIONS_CONTEXT, got {described(context)}"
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
    """Check that `context` is of the Zarr format of `kind`.

    Raises
    ------
    TypeError
        If the formats differ.
    """
    context_format = context.zarr_format
    if context_format != format_of(kind):
        msg = (
            f"a {kind.label} is a declaration of a Zarr v{format_of(kind)} document, read in a context "
            f"of that format, got a v{context_format} context"
        )
        raise TypeError(msg)


def _implements_context(value: object) -> bool:
    """Return whether `value` has what `resolve` needs of a `Context`.

    That is a `zarr_format` of 2 or 3 and a callable `claimant`. A class does not have
    them, even when it declares both.
    """
    if isinstance(value, type):
        return False
    try:
        zarr_format = getattr(value, "zarr_format", None)
        claimant = getattr(value, "claimant", None)
    except Exception:  # noqa: BLE001 - any value may be given, and only its shape is asked
        return False
    return type(zarr_format) is int and zarr_format in (2, 3) and callable(claimant)


def described(context: object) -> str:
    """Describe `context`, a value given as a context, for an error message.

    Parameters
    ----------
    context : object
        Any value.

    Returns
    -------
    str
        The class of `context` and the Zarr format it reads. The repr of `context` when
        it reads no format. Its class when the repr fails.
    """
    zarr_format: object = None
    if not isinstance(context, type):
        try:
            zarr_format = getattr(context, "zarr_format", None)
        except Exception:  # noqa: BLE001 - any value may be given, and the message must still be built
            zarr_format = None
    if type(zarr_format) is int and zarr_format in (2, 3):
        return f"a {type(context).__name__}, a v{zarr_format} context"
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
    """Read a declaration that the caller has already refined.

    This is for a reader that refines a document's members once and keeps the result,
    instead of refining each declaration again. When `problems` is not empty, the
    declaration is refused with them and `refined` is not used. Otherwise the
    declaration is read as JSON when `refined` holds it, and as written when it does
    not. Read as written, each check reports what it finds and the declaration is
    refused.

    Parameters
    ----------
    data : object
        The declaration as written.
    refined : JSONValue or UNSET
        The declaration as the kind's `_refined` refines it. `UNSET` when it is not
        JSON.
    problems : Problems
        The problems that the kind's `_refined` returns. Each keeps a definition from
        reading the declaration at all.
    kind : type of Definition
        One of the kinds of a format, with or without type arguments.
    context : Context
        A context of the Zarr format of `kind`.
    loc : Loc, optional
        The location of the declaration. Defaults to the root.

    Returns
    -------
    tuple of (ResolvedDeclaration, Problems)
        The resolved declaration and every problem. See `resolve`.

    Raises
    ------
    TypeError
        If `kind` is not a kind, or `context` is of another Zarr format than `kind`.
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
        return cast("ResolvedDeclaration[D]", refused), with_input(
            found, asked._input_value(data), loc
        )
    resolved, found = _resolve_declaration(data, refined, asked, context, loc)
    return cast("ResolvedDeclaration[D]", resolved), with_input(
        found, asked._input_value(data), loc
    )


def _resolve_declaration(
    data: object, json: JSONValue | UNSET, kind: type[Definition[Any]], context: Context, loc: Loc
) -> tuple[ResolvedDeclaration[Definition[Any]], Problems]:
    """Check the envelope of a declaration, then read the declaration.

    `json` is the declaration as JSON, or `UNSET` when it is not JSON. In that case the
    declaration is checked as written, from `data`. Whether the declaration is accepted
    depends only on its configuration. An extra envelope member, or a `must_understand`
    of `false` on a kind that does not support it, does not affect the configuration. It
    is reported with the declaration that was read, and later layers can still check
    that declaration.
    """
    read = data if json is UNSET else json
    envelope = _located(loc, kind._envelope_problems(read, loc))
    resolved, found = _read(read, json, kind, context, loc)
    return resolved, _explained(kind, data, json, loc, (*envelope, *found))


def _explained(
    kind: type[Definition[Any]], data: object, json: JSONValue | UNSET, loc: Loc, problems: Problems
) -> Problems:
    """Return `problems`, adding why a declaration is not JSON when nothing says so.

    `problems` are the problems found with `data`, a declaration of `kind` at `loc`.
    When `json` is `UNSET` and `problems` holds nothing but `unknown_key` problems,
    every reason `data` is not JSON is added. A declaration that is not JSON is always
    refused, and this gives the refusal a reason.
    """
    if json is not UNSET or not _usable(problems):
        return problems
    return (*problems, *kind._not_json(data, loc))


def _read(
    data: object, json: JSONValue | UNSET, kind: type[Definition[Any]], context: Context, loc: Loc
) -> tuple[ResolvedDeclaration[Definition[Any]], Problems]:
    """Read `data`, a declaration of `kind` at `loc`, in `context`.

    The caller checks the envelope. `json` is the declaration as JSON, or `UNSET` when
    it is not JSON. In that case the declaration is read as written and refused, with
    the problems its checks find.
    """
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
    # rules see them as the context read them. Each is put back as a document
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
    """Locate problems in a declaration's configuration where the document writes them.

    Parameters
    ----------
    declaration : ResolvedDeclaration
        The declaration.
    loc : Loc
        The location of `declaration`.
    problems : Sequence of ValidationProblem
        Problems that a definition's functions found in the configuration of
        `declaration`. They are located under the configuration, as the kind locates it.

    Returns
    -------
    Problems
        The problems, each located where the document writes its place. `resolve` places
        the problems of a definition's rules the same way.
    """
    written = declaration.read_as._named_configuration(declaration.json)[1] is not None
    return _in_document(declaration.read_as, loc, written, problems)


def _in_document(
    kind: type[Definition[Any]], loc: Loc, written: bool, problems: Sequence[ValidationProblem]
) -> Problems:
    """Locate problems in a configuration where the document writes them.

    `problems` were found in the configuration of a declaration of `kind` at `loc`, and
    are located under the configuration's location. Each is moved to the place that
    `kind._in_configuration` gives.

    `written` says whether the document writes a configuration. It matters for a kind
    whose configuration has a location of its own. A declaration of such a kind that
    writes none (a v3 codec written as its name alone, or with no `configuration`) has
    an empty configuration that the document does not hold. A member found missing from
    it is then reported as the configuration itself, missing. A declaration that
    requires a configuration gets the same report. A problem with the configuration as
    a whole is located at the declaration.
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
    """Return whether a nested declaration is JSON and has a name.

    Its configuration, if any, must also be an object. The rules of the declaration that
    holds it run only when each nested declaration is named, so a rule never receives a
    declaration that is not JSON.
    """
    if declaration.json is UNSET:
        return False
    name, _, malformed = declaration.kind._named_configuration(declaration.json)
    return name is not None and len(malformed) == 0


def _held(inner: ResolvedDeclaration[Any]) -> JSONValue:
    """Return a nested declaration as its holder's configuration shows it to rules.

    This is the declaration as a document writes it. None stands for a declaration that
    is not JSON, and is there only for the type. No rule receives that None, because the
    rules run only when every nested declaration is JSON (see `_named`).
    """
    written = document_json(inner)
    return None if written is UNSET else written


def _given(
    shape: type, given: Mapping[str, object] | None, at: Loc
) -> tuple[object, Problems, tuple[_NestedDeclaration, ...]]:
    """Check `given`, the configuration a declaration writes at `at`, as `shape`.

    `_typed` makes the check. A declaration that writes no configuration has the empty
    one, which the caller has found the definition accepts. It is not in the input, so
    no rule of the input (such as its depth) applies to it, and it is not checked.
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
    """Read a declaration whose name encodes its configuration, such as `r16`.

    It is read with the definition its name is filed under. The document wrote a name,
    so a problem with the configuration encoded in the name (such as a size that is not
    a positive multiple of 8) is a problem of the declaration. A configuration written
    next to the name must be empty, and each member in it is an undeclared member.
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
    """Return the message of `found`, naming the member it is about and `name`.

    `found` is a problem the type check found in the configuration that `name` encodes.
    For example: `bits in "r12": expected ...`.
    """
    if len(found.loc) == 0:
        return f"{shown(name)}: {found.message}"
    member = ".".join(str(part) for part in found.loc)
    return f"{member} in {shown(name)}: {found.message}"


def _sized(declaration: _NestedDeclaration, inner: ResolvedDeclaration[Any]) -> Problems:
    """Return the problems with the definition that read `inner` in its member.

    `declaration` is the nested declaration that `inner` was read from. Its kind reports
    the problems for the member's alias (`_alias_problems`). A declaration that no
    definition read is not checked, because nothing is known about it.
    """
    definition = inner.definition
    if definition is None:
        return ()
    return declaration.kind._alias_problems(declaration.alias, definition, declaration.loc)


def canonicalize(
    data: object, kind: type[D], context: Context, loc: Loc = ()
) -> tuple[JSONValue | None, Problems]:
    """Return `data`, one declaration, in its simplest equivalent spelling.

    Only a declaration without problems has a simplest spelling. A member the TypedDict
    does not declare, or an extra envelope member, is something the author wrote that
    the simplest spelling would erase. Each nested declaration is written in its own
    simplest spelling, and then the definition's `canonical` simplifies the rest. The
    envelope is the shortest form every reader accepts, which
    `AcceptedDeclaration.to_json` describes. A `must_understand` of `true` is left out,
    because leaving it out means `true`. A `must_understand` of `false` on a codec or a
    storage transformer is kept. A Zarr v3.0 reader does not accept that member, but a
    reader that does not understand the declaration may ignore the declaration only when
    the member is present. An unclaimed declaration
    keeps the configuration it was written with, because only its own definition could
    simplify it. For a declaration already read in a context, use `canonical_of` with
    its problems.

    Parameters
    ----------
    data : object
        The declaration as written.
    kind : type of Definition
        One of the kinds of a format, with or without type arguments.
    context : Context
        A context of the Zarr format of `kind`.
    loc : Loc, optional
        The location of the declaration. It prefixes every problem. Defaults to the
        root.

    Returns
    -------
    tuple of (JSONValue or None, Problems)
        The simplest spelling and every problem. The spelling is None when there is any
        problem.

    Raises
    ------
    TypeError
        If `context` is not a context, `kind` is not a kind, or `context` is of another
        Zarr format than `kind`.
    ValueError
        If a definition's `canonical` returns a configuration that the definition does
        not accept. This indicates a bug in the definition, not in the declaration.
    """
    resolved, problems = resolve(data, kind, context, loc)
    return canonical_of(resolved, problems), problems


def canonical_of(
    resolved: ResolvedDeclaration[Any], problems: Sequence[ValidationProblem]
) -> JSONValue | None:
    """Return a resolved declaration in its simplest equivalent spelling.

    Each nested declaration is written in its own simplest spelling. The definition's
    `canonical` then simplifies the declaration's own members, and the result is written
    in the envelope `AcceptedDeclaration.to_json` writes. An unclaimed declaration is
    written as its `to_json` writes it. Only a declaration with no problems has a simplest
    spelling. A simpler spelling of a declaration with a problem would erase what its
    author wrote (such as a member its TypedDict does not declare), or would write
    something invalid. The result is built from what the context read, without reading
    the declaration again.

    Parameters
    ----------
    resolved : ResolvedDeclaration
        A declaration read in a context.
    problems : Sequence of ValidationProblem
        The declaration's problems. `resolve` returns them, and `with_problems` lists
        them for each declaration of a reading.

    Returns
    -------
    JSONValue or None
        The simplest spelling, as plain JSON that shares nothing with the declaration.
        None when `problems` is not empty, or when the declaration or one nested in it
        was refused.

    Raises
    ------
    ValueError
        If a definition's `canonical` returns a configuration that the definition does
        not accept. This indicates a bug in the definition.
    """
    if len(problems) != 0:
        return None
    simplest = _simplest(resolved)
    return None if simplest is None else copied(simplest)


def _simplest(declaration: ResolvedDeclaration[Any]) -> JSONValue | None:
    """Return a declaration in its simplest spelling.

    Returns None when the declaration or one of its nested declarations was refused. A
    refused declaration has no simplest spelling.
    """
    if isinstance(declaration, AcceptedDeclaration):
        return canonical_declaration(declaration)
    if isinstance(declaration, UnclaimedDeclaration):
        return declaration.to_json()
    return None


@dataclass(frozen=True, slots=True)
class Further:
    """A simplification of a definition's own members that `canonical` cannot make.

    It uses something `canonical` cannot know, such as the chunk a codec receives.

    Attributes
    ----------
    what : str
        The name of the function of the definition that `ask` calls. It is used in the
        exception raised when the result of `ask` is not the simplest spelling.
    ask : Callable
        A function of the configuration in its simplest spelling so far, read-only. The
        configuration has its own members as `canonical` spells them, and each nested
        declaration in its own simplest spelling. `ask` returns a simpler configuration,
        as JSON with arrays as tuples, or None when it simplifies nothing. It answers
        for its result, and raises when the result does not hold.
    """

    what: str
    ask: Callable[[Mapping[str, JSONValue]], dict[str, JSONValue] | None]


def canonical_declaration(
    resolved: AcceptedDeclaration[Any],
    spelled: Mapping[Loc, JSONValue | None] | None = None,
    further: Further | None = None,
) -> JSONValue | None:
    """Return an accepted declaration in its simplest equivalent spelling.

    Nested declarations are simplified first, then the declaration's own members. This
    is the one walk that writes a declaration in its simplest spelling. A caller that
    knows more than the declaration says (a pipeline knows the chunk each codec
    receives) takes part in it instead of walking the declaration again.

    Parameters
    ----------
    resolved : AcceptedDeclaration
        The declaration.
    spelled : Mapping of Loc to JSONValue or None, optional
        The simplest spelling of each nested declaration that the caller wrote itself,
        by location, with None for one that has none. Every other nested declaration is
        written as this function writes it.
    further : Further, optional
        A simplification of the declaration's own members, applied after `canonical`.
        Its result is spelled by `canonical` again and must then be the simplest
        spelling. Asked about that spelling, `further` must simplify nothing.

    Returns
    -------
    JSONValue or None
        The simplest spelling, not copied. None when a nested declaration has no
        simplest spelling.

    Raises
    ------
    ValueError
        If the definition's `canonical` returns a configuration that the definition does
        not accept, or `further` simplifies its own result again. Either indicates a bug
        in the definition.
    """
    definition, name = resolved.definition, resolved.name
    configuration: JSONValue = dict(resolved.configuration)
    for loc, inner in resolved.nested.items():
        simplest = spelled[loc] if spelled is not None and loc in spelled else _simplest(inner)
        if simplest is None:
            return None
        configuration = _replaced(configuration, loc, simplest)
    nested_locs = frozenset(resolved.nested)
    simplified = _spelled_and_checked(
        definition, cast("Mapping[str, JSONValue]", configuration), nested_locs
    )
    if further is not None:
        given = further.ask(read_only(simplified))
        if given is not None:
            simplified = _spelled_and_checked(definition, given, nested_locs)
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
    return _with_must_understand(resolved.read_as._envelope_json(name, simplified), resolved)


def _item_text(configuration: JSONValue, loc: Loc) -> str | None:
    """Return the JSON text of the item at `loc` in `configuration`, or None if absent."""
    item = item_at(configuration, loc)
    return None if item is UNSET else json_text(item)


def _spelled_and_checked(
    definition: Definition[Any],
    configuration: Mapping[str, JSONValue],
    nested_locs: frozenset[Loc] = frozenset(),
) -> dict[str, JSONValue]:
    """Return `configuration` as `definition`'s `canonical` spells it, checked.

    A result that is the object `canonical` received is not checked.

    Raises
    ------
    ValueError
        If the definition does not allow the result, if `canonical` alters or adds a
        nested declaration, or if `canonical` is not idempotent on its own result.
    """
    kept, simplified = _spelled(definition, read_only(configuration))
    # A `canonical` that returns what it received simplified nothing, so
    # there is nothing of its own to check.
    if kept:
        return simplified
    refined, refused = definition.read_configuration(simplified)
    found: list[ValidationProblem] = list(refused)
    if refined is not None:
        held_at = frozenset(declaration_locations(definition, refined))
        before: JSONValue = dict(configuration)
        found.extend(
            ValidationProblem(
                loc, "expected the nested declaration to stay as it is", "invalid_value"
            )
            for loc in sorted(nested_locs, key=_location_order)
            if _item_text(refined, loc) != _item_text(before, loc)
        )
        found.extend(
            ValidationProblem(
                loc, "expected no declaration that the definition did not hold", "invalid_value"
            )
            for loc in sorted(held_at.difference(nested_locs), key=_location_order)
        )
    if len(found) != 0 or refined is None:
        msg = (
            f"{definition.name!r}: its canonical gave {simplified!r}, which does not hold: "
            f"{found!r}"
        )
        raise ValueError(msg)
    result = dict(refined)
    kept_again, again = _spelled(definition, read_only(result))
    if not kept_again and json_text(cast("JSONValue", again)) != json_text(
        cast("JSONValue", result)
    ):
        msg = (
            f"{definition.name!r}: its canonical gave {simplified!r}, which is not the "
            f"simplest spelling: asked again, it gave {again!r}"
        )
        raise ValueError(msg)
    return result


def _spelled(
    definition: Definition[Any], view: Mapping[str, JSONValue]
) -> tuple[bool, dict[str, JSONValue]]:
    """Return whether `canonical` returned `view` itself, and what it returned.

    The second item is a dict. `view` is read-only for every function of a definition.
    """
    return asked(definition, "canonical", functools.partial(_canonical_given, definition, view))


def _canonical_given(
    definition: Definition[Any], view: Mapping[str, JSONValue]
) -> tuple[bool, dict[str, JSONValue]]:
    """Call `definition`'s `canonical` on `view`, and return what `_spelled` returns.

    This is the one place that calls `canonical`.
    """
    given = cast("Mapping[str, JSONValue]", definition.canonical(view))
    return given is view, dict(given)


def _replaced(value: JSONValue, path: Loc, new: JSONValue) -> JSONValue:
    """Return `value` with the item at `path` replaced by `new`.

    `path` must come from a check of `value`.

    Raises
    ------
    TypeError
        If `path` does not lead into `value`.
    """
    if len(path) == 0:
        return new
    step, rest = path[0], path[1:]
    if isinstance(step, str) and isinstance(value, Mapping):
        return {**value, step: _replaced(value[step], rest, new)}
    if isinstance(step, int) and isinstance(value, (tuple, list)):
        items = tuple(value)
        return (*items[:step], _replaced(items[step], rest, new), *items[step + 1 :])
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
    "declaration_type",
    "declarations_of",
    "declaring_members",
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
    "read_member",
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
