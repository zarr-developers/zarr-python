"""Reader that pairs each codec of a pipeline with the chunk it receives.

A pipeline is array -> array codecs, then one array -> bytes codec, then bytes -> bytes
codecs. The array passes a `Chunk` to its first codec. The chunk has "the same data type
as the Zarr array, and shape equal to the chunk shape"
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1048-L1050).
The shape is the lengths of the grid's chunks along each axis. Each array -> array codec
passes the next codec the chunk that its `transition` returns.

Each codec that receives an array is checked by its chunk rules against that chunk. For
example, a `bytes` codec that receives a multi-byte data type without an `endian` is a
problem. So is a `transpose` whose `order` has the wrong number of axes. If a codec
contains its own pipelines, each one is read the same way, starting from the chunk that
the codec's `pipelines` returns. For a shard, the inner codecs receive the inner chunks,
and the index codecs receive the shard index.

The reader does not guess. A codec is not read when no definition in the context claims
its name, or when its configuration has problems. Its output is then unknown, and the
next codec receives a chunk with unknown shape and data type. The same applies after a
codec that does not declare its output. A later codec can still declare its output
itself. For example, `cast_value` declares its data type. If the pipeline contains no
recognized array -> bytes codec, the ordering check looks for an unclaimed codec that
could fill that role. A candidate must follow every recognized array -> array codec and
precede every recognized bytes -> bytes codec. A chunk rule checks only the properties
of the chunk that are known.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, TypeGuard, cast

from zarr_metadata._json import (
    ValidationProblem,
    copied,
    is_object,
    is_tuple,
    json_text,
    refine_json,
    with_input,
)
from zarr_metadata._sentinel import UNSET
from zarr_metadata.definition._definition import (
    AcceptedDeclaration,
    Further,
    ResolvedDeclaration,
    asked,
    canonical_declaration,
    canonical_of,
    declaration_locations,
    in_document,
    item_at,
    read_only,
    ruled,
)
from zarr_metadata.v3._definition import (
    ArrayArrayCodecDefinition,
    ArrayCodecDefinition,
    Chunk,
    CodecDefinition,
    CodecKind,
    unchanged_for_chunk,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from zarr_metadata._common import JSONValue
    from zarr_metadata._typed_json import Loc
    from zarr_metadata.definition._definition import (
        Nested,
        Problems,
    )


def _no_stages() -> Mapping[str, tuple[Stage, ...]]:
    """Return an empty mapping of pipelines.

    These are the pipelines of a codec that contains none or was not read.
    """
    return {}


@dataclass(frozen=True, slots=True)
class Stage:
    """One codec of a pipeline, and the chunk it receives."""

    codec: ResolvedDeclaration[CodecDefinition[Any]]
    """The codec declaration, resolved in a context."""
    incoming: Chunk | None
    """The chunk the codec receives.

    In a pipeline that was read, a codec whose definition takes an array always has a
    chunk. The chunk is `Chunk()` when nothing is known of its input. None for a bytes
    -> bytes codec, which receives bytes. Also None for an unclaimed codec when its
    input is not known to be an array, and for every codec of a pipeline that was not
    read (`unread_pipeline`).
    """
    inner: Mapping[str, tuple[Stage, ...]] = dataclasses.field(default_factory=_no_stages)
    """The pipelines the codec contains, keyed by the configuration member holding each.

    Each pipeline pairs each codec with the chunk it receives. Empty for a codec that
    contains no pipeline, for a codec the context did not accept, and for a codec of a
    pipeline that was not read (`unread_pipeline`). The mapping is read-only.
    """

    def __post_init__(self) -> None:
        # Make this read-only, like everything else a reading returns.
        object.__setattr__(self, "inner", MappingProxyType(dict(self.inner)))

    def __reduce__(self) -> tuple[type[Stage], tuple[object, ...]]:
        # A read-only view cannot be pickled, so pickle the stage from its constructor arguments.
        return Stage, (self.codec, self.incoming, dict(self.inner))


_POSITIONS: Final[Mapping[CodecKind, int]] = {
    "array_array": 0,
    "array_bytes": 1,
    "bytes_bytes": 2,
}
"""The position of each kind of codec in a pipeline."""

_SPOKEN: Final[Mapping[CodecKind, str]] = {
    "array_array": "array -> array",
    "array_bytes": "array -> bytes",
    "bytes_bytes": "bytes -> bytes",
}


def read_pipeline(
    codecs: Sequence[ResolvedDeclaration[CodecDefinition[Any]]], chunk: Chunk, loc: Loc = ()
) -> tuple[tuple[Stage, ...], Problems]:
    """Read `codecs` as a pipeline that receives `chunk`.

    First the order is checked: array -> array codecs, then one array -> bytes codec,
    then bytes -> bytes codecs. Then each codec is processed in turn, with the chunk the
    previous codec passed on. Its chunk rules check it. Each pipeline it contains is
    read the same way, at its location in the configuration. An array -> array codec is
    also asked what chunk it passes on.

    Each problem is located where the document writes it. A problem with a member of the
    configuration is located in the configuration. For a codec that writes no
    configuration, it is located at the missing configuration. A problem with the codec
    as a whole is located at the codec.

    Parameters
    ----------
    codecs : Sequence of ResolvedDeclaration
        Codec declarations read by a context.
    chunk : Chunk
        The chunk the first codec receives.
    loc : Loc, optional
        The location of `codecs`. Problems are located under it, with each codec at its
        index. Defaults to `()`.

    Returns
    -------
    tuple of Stage
        Each codec with the chunk it receives.
    Problems
        The problems found.

    Raises
    ------
    TypeError
        If a definition's `pipelines` or `transition` returns a value of the wrong type.
        This indicates a bug in the definition.
    """
    problems = list(_order_problems(codecs, loc))
    stages: list[Stage] = []
    # The chunk the next codec receives. None once the input is not known
    # to be an array: after the array -> bytes codec, or after a codec of
    # unknown kind.
    handed: Chunk | None = chunk
    for index, codec in enumerate(codecs):
        definition = codec.definition
        if definition is None:
            stages.append(Stage(codec, handed))
            handed = None
            continue
        if not isinstance(definition, ArrayCodecDefinition):
            # A bytes -> bytes codec receives bytes, which are not a chunk.
            stages.append(Stage(codec, None))
            handed = None
            continue
        incoming = Chunk() if handed is None else handed
        at = (*loc, index, "configuration")
        inner = _no_stages()
        if isinstance(codec, AcceptedDeclaration):
            configuration, nested = codec.configuration, codec.nested
            found = _chunk_problems(definition, configuration, nested, incoming, at)
            problems.extend(_codec_problems(codec, (*loc, index), at, found))
            inner, found = _inner_pipelines(definition, configuration, nested, incoming, at)
            problems.extend(found)
        stages.append(Stage(codec, incoming, inner))
        if not isinstance(definition, ArrayArrayCodecDefinition):
            handed = None
        elif not isinstance(codec, AcceptedDeclaration):
            handed = Chunk()
        else:
            handed = _handed_on(definition, codec.configuration, codec.nested, incoming, at)
    if len(problems) == 0:
        return tuple(stages), ()
    return tuple(stages), with_input(problems, tuple(codec.json for codec in codecs), loc)


def unread_pipeline(
    codecs: Sequence[ResolvedDeclaration[CodecDefinition[Any]]],
) -> tuple[Stage, ...]:
    """Return `codecs` as the stages of a pipeline that was not read.

    No codec is paired with a chunk, and no pipeline a codec contains is read. A reader
    holds the codecs this way when it cannot say what chunk they receive. That is the
    case in a document whose members are not compared with each other
    (`TypedDocument.document` is None). The order of the codecs is not checked, and no
    codec is checked against a chunk, until the members can be compared. A codec that
    derives a chunk from its own configuration could otherwise report a problem that a
    member with a problem of its own decides. A shard derives such a chunk for its
    inner codecs.

    Parameters
    ----------
    codecs : Sequence of ResolvedDeclaration
        Codec declarations read by a context.

    Returns
    -------
    tuple of Stage
        One stage per codec, each with an `incoming` of None and an empty `inner`.
    """
    return tuple(Stage(codec, None) for codec in codecs)


def _order_problems(
    codecs: Sequence[ResolvedDeclaration[CodecDefinition[Any]]], loc: Loc
) -> Iterator[ValidationProblem]:
    """Yield the problems with the order of `codecs`.

    The order is array -> array codecs, then one array -> bytes codec, then bytes ->
    bytes codecs: "the list of codecs must be of the following form: zero or more array
    -> array codecs; followed by exactly one array -> bytes codec; followed by zero or
    more bytes -> bytes codecs"
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L974-L983).
    A recognized codec out of order, or a second recognized array -> bytes codec, is
    reported at the codec's location. When the pipeline contains no recognized array ->
    bytes codec and no unclaimed codec could fill that role, the missing codec is
    reported at `loc`. An unclaimed codec followed by `gzip` could encode the array. An
    unclaimed codec after `gzip` could not, because `gzip` requires bytes as input.
    """
    furthest: CodecDefinition[Any] | None = None
    encoder: CodecDefinition[Any] | None = None
    for index, codec in enumerate(codecs):
        definition = codec.definition
        if definition is None:
            continue
        if furthest is not None and _POSITIONS[definition.kind] < _POSITIONS[furthest.kind]:
            yield ValidationProblem(
                (*loc, index),
                f"expected {_SPOKEN[definition.kind]} codecs before "
                f"{_SPOKEN[furthest.kind]} codecs, got {definition.name!r} after "
                f"{furthest.name!r}",
                "invalid_value",
            )
        elif definition.kind == "array_bytes" and encoder is not None:
            yield ValidationProblem(
                (*loc, index),
                f"expected one array -> bytes codec, got {definition.name!r} after "
                f"{encoder.name!r}",
                "invalid_value",
            )
        if furthest is None or _POSITIONS[definition.kind] > _POSITIONS[furthest.kind]:
            furthest = definition
        if definition.kind == "array_bytes" and encoder is None:
            encoder = definition
    if encoder is None and not _could_hold_encoder(codecs):
        yield ValidationProblem(loc, "expected an array -> bytes codec, got none", "invalid_value")


def _could_hold_encoder(codecs: Sequence[ResolvedDeclaration[CodecDefinition[Any]]]) -> bool:
    """Return whether an unclaimed codec of `codecs` could be the array -> bytes codec.

    In a valid ordering, every recognized codec before the array -> bytes codec takes
    and returns an array, and every recognized codec after it takes and returns bytes.
    """
    kinds = [None if codec.definition is None else codec.definition.kind for codec in codecs]
    # The encoder must precede the first recognized codec that returns bytes.
    stop = next(
        (index for index, kind in enumerate(kinds) if kind not in (None, "array_array")),
        len(kinds),
    )
    # The encoder must follow the last recognized codec that takes an array.
    start = next(
        (
            index + 1
            for index, kind in reversed(tuple(enumerate(kinds)))
            if kind not in (None, "bytes_bytes")
        ),
        0,
    )
    return any(kind is None for kind in kinds[start:stop])


def _chunk_problems(
    definition: ArrayCodecDefinition[Any],
    configuration: Mapping[str, object],
    nested: Nested,
    chunk: Chunk,
    at: Loc,
) -> Problems:
    """Return the problems that a definition's chunk rules find in a codec.

    The codec receives `chunk`. The problems are located under `at`.
    """
    return ruled(
        definition, lambda: definition.chunk_rules(read_only(configuration), nested, chunk), at
    )


def _codec_problems(
    codec: ResolvedDeclaration[CodecDefinition[Any]], here: Loc, at: Loc, found: Problems
) -> Problems:
    """Return `found`, each problem moved to where the document writes it.

    `found` holds the problems the chunk rules find in `codec`, located under `at`.
    `here` is the location of the codec, and `at` is the location of its configuration.
    A chunk rule judges the codec against the chunk it is handed. A problem it reports
    at the configuration as a whole is therefore a problem with the codec, however the
    codec is spelled, and is located at `here`. For example, a `bytes` codec handed
    values that vary in size is one mistake at `here`, whether it is written as
    `"bytes"` or with a configuration. Any other problem is located as `in_document`
    locates the problems of a definition's rules.
    """
    return tuple(
        dataclasses.replace(each, loc=here)
        if each.loc == at
        else in_document(codec, here, (each,))[0]
        for each in found
    )


def _inner_pipelines(
    definition: ArrayCodecDefinition[Any],
    configuration: Mapping[str, object],
    nested: Nested,
    chunk: Chunk,
    at: Loc,
) -> tuple[Mapping[str, tuple[Stage, ...]], Problems]:
    """Read each pipeline contained in a codec that receives `chunk`.

    Each pipeline starts from the chunk that the codec's `pipelines` returns for it. A
    pipeline's codecs are the declarations that the context read in the configuration
    member that holds it. Its problems are located at that member, under `at`.

    Returns
    -------
    Mapping of str to tuple of Stage
        The stages of each pipeline, keyed by the configuration member that holds it.
    Problems
        The problems found.

    Raises
    ------
    TypeError
        If `pipelines` does not return a mapping of configuration members to chunks, or
        a member it names does not hold a list of codecs. Either indicates a bug in the
        definition.
    """
    given = asked(
        definition,
        "pipelines",
        lambda: cast("object", definition.pipelines(read_only(configuration), nested, chunk)),
        at,
    )
    if not _is_pipelines(given):
        msg = (
            f"{definition.name!r}: its pipelines give a mapping of members to chunks, got {given!r}"
        )
        raise TypeError(msg)
    read: dict[str, tuple[Stage, ...]] = {}
    problems: list[ValidationProblem] = []
    for member, handed in given.items():
        codecs = _held(definition, configuration, nested, member)
        read[member], found = read_pipeline(codecs, handed, (*at, member))
        problems.extend(found)
    return read, tuple(problems)


def _is_pipelines(value: object) -> TypeGuard[Mapping[str, Chunk]]:
    """Return whether `value` maps members of a configuration to chunks."""
    return is_object(value) and all(
        isinstance(member, str) and isinstance(chunk, Chunk) for member, chunk in value.items()
    )


def _held(
    definition: CodecDefinition[Any],
    configuration: Mapping[str, object],
    nested: Nested,
    member: str,
) -> tuple[ResolvedDeclaration[CodecDefinition[Any]], ...]:
    """Return the codecs that the context read in configuration member `member`.

    Raises
    ------
    TypeError
        If the member holds anything other than a list of declarations read as codecs.
        This indicates a bug in the definition that names the member.
    """
    entries: object = configuration.get(member)
    places = [(member, index) for index in range(len(entries))] if is_tuple(entries) else None
    if places is None or not all(
        place in nested and nested[place].read_as is CodecDefinition for place in places
    ):
        msg = f"{definition.name!r}: its pipelines name {member!r}, which holds no list of codecs"
        raise TypeError(msg)
    return tuple(nested[place] for place in places)


def _handed_on(
    definition: ArrayArrayCodecDefinition[Any],
    configuration: Mapping[str, object],
    nested: Nested,
    chunk: Chunk,
    at: Loc,
) -> Chunk:
    """Return the chunk an array -> array codec passes on when it receives `chunk`.

    The codec's `transition` is the extension author's code. If it raises an exception,
    a note says which codec's transition raised it and where the reader was reading.

    Raises
    ------
    TypeError
        If `transition` returns anything other than a `Chunk`.
    """
    given = asked(
        definition,
        "transition",
        lambda: cast("object", definition.transition(read_only(configuration), nested, chunk)),
        at,
    )
    if not isinstance(given, Chunk):
        msg = f"{definition.name!r}: its transition gives a Chunk, got {given!r}"
        raise TypeError(msg)
    return given


def codec_for_chunk(stage: Stage) -> JSONValue | None:
    """Return the codec of `stage` in its simplest equivalent spelling for its chunk.

    A codec's own `canonical` reduces the spellings that mean the same thing wherever
    the codec is used. Some spellings mean the same thing only for some chunks. For
    example, a `bytes` codec with and without `endian` is one codec for values that take
    one byte, and two for values that take several.

    The codec is written in three steps. First each codec of each pipeline it contains
    is written for the chunk that codec receives. Then its own members are written as
    its definition's `canonical` spells them. Then its definition's `chunk_canonical`
    simplifies them for the chunk in `stage`. This is the walk that `canonical_of` makes
    for any declaration, with the chunks taking part in it.

    A codec's own members are not simplified for the chunk when the codec receives
    bytes, or when its chunk rules find a problem with it.

    `chunk_canonical` is the extension author's code, and its result is checked. The
    definition must allow it. The chunk rules must find no problem with it. It must hold
    the nested declarations the codec holds, each as it was given. `chunk_canonical`
    must have nothing left to simplify in it.

    Parameters
    ----------
    stage : Stage
        A stage from a read that found no problems, such as a stage of a model's
        pipeline.

    Returns
    -------
    JSONValue or None
        The spelling, as plain JSON that shares nothing with `stage`. A codec the
        context left unclaimed is written as it was, in the envelope
        `UnclaimedDeclaration.to_json` writes. None for a codec the context refused, and
        for a codec that holds a refused codec.

    Raises
    ------
    TypeError
        If a definition's `chunk_canonical` returns something that is not a JSON
        configuration. This indicates a bug in the definition.
    ValueError
        If the result of a definition's `canonical` or `chunk_canonical` fails a check.
        This indicates a bug in the definition, not in the codec.
    """
    spelled = _spelled_for_chunk(stage)
    return None if spelled is None else copied(spelled)


def _spelled_for_chunk(stage: Stage) -> JSONValue | None:
    """Return the result of `codec_for_chunk`, sharing what it can with the declaration."""
    codec = stage.codec
    if not isinstance(codec, AcceptedDeclaration):
        return canonical_of(codec, ())
    inner: dict[Loc, JSONValue | None] = {
        (member, index): _spelled_for_chunk(each)
        for member, stages in stage.inner.items()
        for index, each in enumerate(stages)
    }
    return canonical_declaration(codec, inner, _further(codec, stage.incoming))


def _further(
    codec: AcceptedDeclaration[CodecDefinition[Any]], chunk: Chunk | None
) -> Further | None:
    """Return how the own members of `codec` are simplified for `chunk`.

    The simplification applies after the codec's `canonical`.

    Returns None when they are not simplified: the codec receives bytes, its
    `chunk_canonical` is the default, or its chunk rules find a problem with it. A codec
    with a problem has no simpler spelling.
    """
    definition = codec.definition
    if chunk is None or not isinstance(definition, ArrayCodecDefinition):
        return None
    if definition.chunk_canonical is unchanged_for_chunk:
        return None
    nested = codec.nested
    if len(_chunk_problems(definition, codec.configuration, nested, chunk, ())) != 0:
        return None
    return Further(
        "chunk_canonical",
        lambda configuration: _asked_for_chunk(definition, configuration, nested, chunk),
    )


def _asked_for_chunk(
    definition: ArrayCodecDefinition[Any],
    configuration: Mapping[str, JSONValue],
    nested: Nested,
    chunk: Chunk,
) -> dict[str, JSONValue] | None:
    """Return what `definition`'s `chunk_canonical` gives for `configuration`, checked.

    `configuration` is the read-only configuration in its simplest spelling so far: the
    codec's own members as `canonical` spells them, and each nested declaration in its
    simplest spelling. Every spelling that `canonical` reduces to one is therefore
    simplified for the chunk in the same way, and `chunk_canonical` does not have to
    know each of them.

    Returns
    -------
    dict of str to JSONValue, or None
        The simplified configuration, as JSON with arrays as tuples. None when
        `chunk_canonical` changes nothing.

    Raises
    ------
    TypeError
        If `chunk_canonical` returns something that is not a JSON configuration.
    ValueError
        If the definition does not accept the result, the chunk rules find a problem
        with it, or it does not hold the nested declarations of `configuration`, each as
        it was given.
    """
    given: object = asked(
        definition,
        "chunk_canonical",
        lambda: cast("object", definition.chunk_canonical(configuration, nested, chunk)),
    )
    if given is configuration:
        return None
    # The result is the extension author's value, so it is read as any JSON
    # is: an array may be a list, and what is not JSON is refused here,
    # naming the definition.
    simplified, not_json = refine_json(dict(given)) if is_object(given) else (None, ())
    if not isinstance(simplified, dict) or len(not_json) != 0:
        msg = f"{definition.name!r}: its chunk_canonical gives a configuration, got {given!r}"
        raise TypeError(msg)
    if json_text(simplified) == json_text(cast("JSONValue", dict(configuration))):
        return None
    _, refused = definition.read_configuration(simplified)
    held_at = frozenset(declaration_locations(definition, simplified))
    found = (
        *refused,
        *_chunk_problems(definition, simplified, nested, chunk, ()),
        *(
            ValidationProblem(
                loc, "expected the nested declaration to stay as it is", "invalid_value"
            )
            for loc in nested
            if _text_at(simplified, loc) != _text_at(cast("JSONValue", dict(configuration)), loc)
        ),
        *(
            ValidationProblem(
                loc, "expected no declaration that the codec did not hold", "invalid_value"
            )
            for loc in sorted(held_at.difference(nested), key=repr)
        ),
    )
    if len(found) != 0:
        msg = (
            f"{definition.name!r}: its chunk_canonical gave {simplified!r}, which does not hold: "
            f"{list(found)!r}"
        )
        raise ValueError(msg)
    return simplified


def _text_at(configuration: JSONValue, loc: Loc) -> str | None:
    """Return the JSON text of the item of `configuration` at `loc`.

    Returns None when `loc` does not lead into `configuration`.
    """
    item = item_at(configuration, loc)
    return None if item is UNSET else json_text(item)


__all__ = ["Stage", "codec_for_chunk", "read_pipeline"]
