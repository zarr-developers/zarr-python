"""Functions that draw declarations from `Strategies`.

A configuration that nests declarations draws them with these functions. The public
strategies are built from them:

- `any_spelling` draws a declaration in an envelope the spec allows.
- `data_type_declarations` draws a data type declaration of any definition the
  strategies hold.
- `pipelines_for` draws a codec pipeline. Each codec is drawn for the chunk the codec
  before it hands on.

Each drawn declaration is read in the context of the strategies' own definitions. A
nested declaration therefore reads as the definition it was drawn for.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Final, TypeVar, cast

from hypothesis import reject
from hypothesis import strategies as st

from zarr_metadata.definition._definition import AcceptedDeclaration, resolve
from zarr_metadata.testing._strategy import NOTHING_KNOWN
from zarr_metadata.v3._context import ZarrV3Context
from zarr_metadata.v3._core import CORE_CONTEXT
from zarr_metadata.v3._definition import (
    ArrayArrayCodecDefinition,
    ArrayBytesCodecDefinition,
    ArrayCodecDefinition,
    BytesBytesCodecDefinition,
    CodecDefinition,
    DataTypeDefinition,
    no_pipelines,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence

    from hypothesis.strategies import SearchStrategy

    from zarr_metadata._common import JSONValue
    from zarr_metadata.definition._definition import D, Definition, ResolvedDeclaration
    from zarr_metadata.testing._strategy import (
        CodecStrategy,
        Configurations,
        DataTypeStrategy,
        DefinitionStrategy,
        Strategies,
    )
    from zarr_metadata.v3 import ZarrV3DeclarationJSON, ZarrV3MandatoryDeclarationJSON
    from zarr_metadata.v3._context import ZarrV3ContextSlots
    from zarr_metadata.v3._definition import Chunk, CodecSize

K = TypeVar("K", bound="CodecDefinition[Any]")
"""A type variable for a kind of codec: the class of its definitions."""

_MAX_ARRAY_ARRAY: Final = 2
"""The largest number of array -> array codecs drawn in a pipeline."""

_MAX_BYTES_BYTES: Final = 2
"""The largest number of bytes -> bytes codecs drawn in a pipeline."""

EVERY_SIZE: Final[frozenset[CodecSize]] = frozenset({"static", "dynamic"})
"""Both codec sizes. Every pipeline takes them except the index pipeline of a shard."""


class _Brief(Mapping["Definition[Any]", "DefinitionStrategy"]):
    """`Strategies` with a short repr, and the context drawn declarations are read in.

    The repr gives the number of definitions, not the strategy of each. Hypothesis
    writes the repr of a strategy's arguments into the note on any error raised while
    drawing from it. Those errors include the rejections Hypothesis raises itself, for
    example from `floats(width=16)`. Hypothesis warns when the repr is longer than
    30,000 characters. The full repr of every definition's strategy is longer than
    that. The warning fails a test suite that turns warnings into errors.

    The `context` attribute is the context that drawn declarations are read in. It is
    built once, not for every declaration read.

    Parameters
    ----------
    strategies : Strategies
        The strategies to wrap.
    """

    __slots__ = ("_strategies", "context")

    def __init__(self, strategies: Strategies) -> None:
        self._strategies = strategies
        self.context = _context(strategies)

    def __getitem__(self, definition: Definition[Any]) -> DefinitionStrategy:
        return self._strategies[definition]

    def __iter__(self) -> Iterator[Definition[Any]]:
        return iter(self._strategies)

    def __len__(self) -> int:
        return len(self._strategies)

    def __repr__(self) -> str:
        return f"<strategies for {len(self)} definitions>"


def _slot_of(definition: Definition[Any]) -> str:
    """Return the name of the `ZarrV3Context` slot that holds `definition`.

    Raises
    ------
    TypeError
        If no slot holds a definition of that kind, such as a v2 codec.
    """
    for slot, kind in ZarrV3Context.kinds.items():
        if isinstance(definition, kind):
            return slot
    msg = (
        f"{definition.name!r} is a {type(definition).__name__}, "
        "which no slot of a Zarr v3 context holds"
    )
    raise TypeError(msg)


def _context(definitions: Iterable[Definition[Any]]) -> ZarrV3Context:
    """Return the context that claims `definitions` and nothing else.

    Each definition is in the slot of its kind. Of two definitions with one name, the
    later one is kept.

    Raises
    ------
    TypeError
        If no slot of a `ZarrV3Context` holds one of the definitions.
    """
    slots: dict[str, dict[str, Definition[Any]]] = {}
    for definition in definitions:
        slots.setdefault(_slot_of(definition), {})[definition.name] = definition
    return ZarrV3Context(**cast("ZarrV3ContextSlots", slots))


def briefly(strategies: Strategies) -> _Brief:
    """Return `strategies` with a repr short enough for the notes Hypothesis writes.

    Parameters
    ----------
    strategies : Strategies
        The strategies to wrap.

    Returns
    -------
    _Brief
        `strategies` itself when it is a `_Brief`, otherwise a new `_Brief` of it.
    """
    return strategies if isinstance(strategies, _Brief) else _Brief(strategies)


def strategy_for(definition: Definition[Any], strategies: Strategies) -> DefinitionStrategy:
    """Return the strategy `strategies` holds for `definition`.

    Parameters
    ----------
    definition : Definition
        The definition to look up.
    strategies : Strategies
        The strategies to look in.

    Returns
    -------
    DefinitionStrategy
        The strategy, which draws configurations of the kind of `definition`.

    Raises
    ------
    LookupError
        If `strategies` holds no strategy for `definition`.
    TypeError
        If the strategy held draws configurations of another kind of definition.
    """
    found = strategies.get(definition)
    if found is None:
        msg = f"no strategy for {definition.name!r}; pass one in `strategies`"
        raise LookupError(msg)
    if not isinstance(definition, found.kind):
        msg = (
            f"the strategy for {definition.name!r}, a {type(definition).__name__}, draws "
            f"configurations of a {found.kind.__name__}: {found!r}"
        )
        raise TypeError(msg)
    return found


def context_of(strategies: Strategies) -> ZarrV3Context:
    """Return the context a drawn declaration is read in.

    Parameters
    ----------
    strategies : Strategies
        The strategies the declaration is drawn from.

    Returns
    -------
    ZarrV3Context
        A context of every definition the strategies draw for.
    """
    return briefly(strategies).context


def context_with(definition: Definition[Any], strategies: Strategies) -> ZarrV3Context:
    """Return the context a declaration of `definition` is read in.

    Parameters
    ----------
    definition : Definition
        The definition the declaration is drawn for.
    strategies : Strategies
        The strategies the declaration is drawn from.

    Returns
    -------
    ZarrV3Context
        A context of every definition the strategies draw for. `definition` claims its
        name in it, whether or not the strategies hold it.

    Raises
    ------
    TypeError
        If no slot of a `ZarrV3Context` holds `definition`, such as a v2 codec.
    """
    return _context((*strategies, definition))


def read(declaration: object, kind: type[D], strategies: Strategies) -> ResolvedDeclaration[D]:
    """Read `declaration` as `kind` in the context of `strategies`.

    A strategy draws what its definition accepts. A refused declaration is therefore a
    fault in a strategy or in the configuration it was handed. It is not something to
    draw again.

    Parameters
    ----------
    declaration : object
        A declaration drawn from `strategies`, or held by a configuration handed to one
        of them.
    kind : type of Definition
        The kind of definition to read the declaration as.
    strategies : Strategies
        The strategies whose context the declaration is read in.

    Returns
    -------
    ResolvedDeclaration
        The declaration as read.

    Raises
    ------
    ValueError
        If reading the declaration finds a problem.
    """
    resolved, problems = resolve(declaration, kind, context_of(strategies))
    if len(problems) != 0:
        msg = f"{declaration!r}, read in the strategies' context, is refused: {problems!r}"
        raise ValueError(msg)
    return resolved


def _written_bare(definition: Definition[Any]) -> bool:
    """Return whether the spec requires the declaration written as its bare name.

    It does for a data type the core spec defines:
    "If the data type is defined in this specification, then the value
    must be the data type identifier provided as a string"
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L509-L512).
    """
    if not isinstance(definition, DataTypeDefinition):
        return False
    return CORE_CONTEXT.claimant(DataTypeDefinition, definition.name) is definition


@st.composite
def any_spelling(
    draw: st.DrawFn, definition: Definition[Any], configurations: SearchStrategy[Any]
) -> ZarrV3MandatoryDeclarationJSON:
    """Draw a configuration of `definition` and write it in an envelope the spec allows.

    An empty configuration is written as the bare name, as an object without a
    `configuration`, or as an object with an empty one. Any object may say
    `must_understand` is `true`, the meaning of its absence. Two cases are always
    written as a bare name: a name that carries the configuration, such as `r16`, and
    a data type the spec defines.

    Parameters
    ----------
    draw : DrawFn
        The draw function `st.composite` supplies. Callers omit it.
    definition : Definition
        The definition to draw a declaration of.
    configurations : SearchStrategy
        A strategy for the configurations of `definition`.

    Returns
    -------
    ZarrV3MandatoryDeclarationJSON
        The drawn declaration.
    """
    configuration = cast("Mapping[str, JSONValue]", draw(configurations))
    carried = definition._carrying_name(configuration)  # pyright: ignore[reportPrivateUsage]
    if carried is not None:
        return carried
    if _written_bare(definition):
        return definition.name
    empty = len(configuration) == 0
    if empty and draw(st.booleans()):
        return definition.name
    declaration: dict[str, JSONValue] = {"name": definition.name}
    if not empty or draw(st.booleans()):
        declaration["configuration"] = configuration
    if draw(st.booleans()):
        declaration["must_understand"] = True
    return cast("ZarrV3MandatoryDeclarationJSON", declaration)


def data_type_names(strategies: Strategies) -> list[str]:
    """Return the sorted names of the data types `strategies` draw for.

    The strategies built from the result hold names, not definitions. Hypothesis prints
    a definition with every field it has. A list of definitions would make the repr of
    the strategy grow with the number of data types.

    Parameters
    ----------
    strategies : Strategies
        The strategies to list the data types of.

    Returns
    -------
    list of str
        The names, sorted.
    """
    return sorted(context_of(strategies).data_types)


@st.composite
def data_type_declarations(
    draw: st.DrawFn, among: Sequence[str], strategies: Strategies
) -> ZarrV3MandatoryDeclarationJSON:
    """Draw a data type declaration of one of the definitions named in `among`.

    Parameters
    ----------
    draw : DrawFn
        The draw function `st.composite` supplies. Callers omit it.
    among : Sequence of str
        Names of data types `strategies` draw for.
    strategies : Strategies
        The strategies to draw the configuration from.

    Returns
    -------
    ZarrV3MandatoryDeclarationJSON
        The drawn declaration, in any spelling the spec allows.
    """
    definition = context_of(strategies).data_types[draw(st.sampled_from(among))]
    found = cast("DataTypeStrategy", strategy_for(definition, strategies))
    return draw(any_spelling(definition, found.configurations(strategies)))


def fill_values_of(
    data_type: ResolvedDeclaration[DataTypeDefinition[Any]], strategies: Strategies
) -> SearchStrategy[JSONValue]:
    """Return a strategy for the fill values of `data_type`.

    Parameters
    ----------
    data_type : ResolvedDeclaration
        A data type declaration read in the context of `strategies`.
    strategies : Strategies
        The strategies that hold the data type's strategy.

    Returns
    -------
    SearchStrategy of JSONValue
        A strategy for the fill values.

    Raises
    ------
    LookupError
        If `data_type` is not an `AcceptedDeclaration`.
    """
    if isinstance(data_type, AcceptedDeclaration):
        found = cast("DataTypeStrategy", strategy_for(data_type.definition, strategies))
        return found.fill_values(data_type.configuration, strategies)
    msg = f"no strategy draws fill values of {data_type.json!r}, which no definition in `strategies` reads"
    raise LookupError(msg)


def _taking(
    chunk: Chunk,
    kind: type[K],
    sizes: frozenset[CodecSize],
    strategies: Strategies,
    *,
    holding: bool = True,
) -> list[tuple[K, Configurations]]:
    """Return each codec that takes `chunk`, with a strategy for its configurations.

    A codec is included when it is of `kind`, its size is in `sizes`, `strategies` draw
    for it, and its strategy returns configurations for `chunk`. The codecs are sorted
    by name.

    When `holding` is false, a codec that holds pipelines of its own is left out. What
    such a codec takes depends on what its pipelines do.
    """
    taking: list[tuple[K, Configurations]] = []
    for definition in sorted(context_of(strategies).codecs.values(), key=lambda d: d.name):
        if not isinstance(definition, kind) or definition.size not in sizes:
            continue
        if not holding and _holds_pipelines(definition):
            continue
        found = cast("CodecStrategy", strategy_for(definition, strategies))
        configurations = found.configurations(chunk, strategies)
        if configurations is not None:
            taking.append((definition, configurations))
    return taking


def _holds_pipelines(definition: CodecDefinition[Any]) -> bool:
    return isinstance(definition, ArrayCodecDefinition) and definition.pipelines is not no_pipelines


def pipelines_for(
    chunk: Chunk, strategies: Strategies, sizes: frozenset[CodecSize] = EVERY_SIZE
) -> SearchStrategy[tuple[ZarrV3DeclarationJSON, ...]] | None:
    """Return a strategy for codec pipelines handed `chunk`.

    Parameters
    ----------
    chunk : Chunk
        The chunk the first codec of the pipeline is handed.
    strategies : Strategies
        The strategies to draw the codecs from.
    sizes : frozenset of CodecSize, optional
        The sizes of codec to draw. Defaults to `EVERY_SIZE`.

    Returns
    -------
    SearchStrategy of tuple of ZarrV3DeclarationJSON, or None
        A strategy for the pipelines. None when no array -> bytes codec that holds no
        pipelines takes `chunk` as it is. One such codec is enough for a pipeline of
        only that codec. A codec that holds pipelines of its own takes a chunk only if
        its pipelines do, and is not counted.
    """
    if len(_taking(chunk, ArrayBytesCodecDefinition, sizes, strategies, holding=False)) == 0:
        return None
    return _walk(chunk, strategies, sizes)


@st.composite
def _codec(
    draw: st.DrawFn, options: Sequence[tuple[K, Configurations]]
) -> tuple[K, ZarrV3DeclarationJSON]:
    # A name, not an option: Hypothesis labels a `sampled_from` by hashing its
    # elements, and an option holds a strategy, which hashes by its `id`. A
    # label that follows where a strategy sits in memory sends Hypothesis's
    # mutator down other paths from one run to the next, so a derandomized
    # run would not draw the same examples twice. Names also keep one set of
    # options apart from another, as an index into either would not.
    named = {
        definition.name: (definition, configurations) for definition, configurations in options
    }
    definition, configurations = named[draw(st.sampled_from(list(named)))]
    return definition, draw(any_spelling(definition, configurations))


@st.composite
def _walk(
    draw: st.DrawFn, chunk: Chunk, strategies: Strategies, sizes: frozenset[CodecSize]
) -> tuple[ZarrV3DeclarationJSON, ...]:
    """Draw the codecs of a pipeline handed `chunk`.

    The codecs are array -> array codecs, then one array -> bytes codec, then bytes ->
    bytes codecs. The size of each is in `sizes`. Each is drawn for the chunk the codec
    before it hands on. An array -> array codec hands on what the `transition` of its
    definition returns for the codec as drawn. For example, a `cast_value` hands the
    next codec the data type it casts to. The draw is rejected when no array -> bytes
    codec takes the chunk handed to it.
    """
    codecs: list[ZarrV3DeclarationJSON] = []
    handed = chunk
    for _ in range(draw(st.integers(0, _MAX_ARRAY_ARRAY))):
        options = _taking(handed, ArrayArrayCodecDefinition, sizes, strategies)
        if len(options) == 0:
            break
        definition, declaration = draw(_codec(options))
        codec = read(declaration, CodecDefinition, strategies)
        assert isinstance(codec, AcceptedDeclaration)
        handed = definition.transition(codec.configuration, codec.nested, handed)
        codecs.append(declaration)
    options = _taking(handed, ArrayBytesCodecDefinition, sizes, strategies)
    if len(options) == 0:
        reject()  # what the array -> array codecs handed on, no array -> bytes codec takes
    codecs.append(draw(_codec(options))[1])
    options = _taking(NOTHING_KNOWN, BytesBytesCodecDefinition, sizes, strategies)
    if len(options) != 0:
        count = draw(st.integers(0, _MAX_BYTES_BYTES))
        codecs.extend(draw(_codec(options))[1] for _ in range(count))
    return tuple(codecs)


__all__ = [
    "EVERY_SIZE",
    "any_spelling",
    "briefly",
    "context_of",
    "context_with",
    "data_type_declarations",
    "data_type_names",
    "fill_values_of",
    "pipelines_for",
    "read",
    "strategy_for",
]
