"""The rectilinear chunk grid, from zarr-extensions.

See https://github.com/zarr-developers/zarr-extensions/blob/cadd1dab6c9aebafb66080b78b583f6507466b3d/chunk-grids/rectilinear/README.md
"""

from collections.abc import Iterator
from typing import Final

from zarr_metadata._json import ValidationProblem
from zarr_metadata.definition._definition import Nested
from zarr_metadata.v3._definition import (
    ChunkGridDefinition,
    Lengths,
)
from zarr_metadata.v3._types.chunk_grid import (
    RECTILINEAR_CHUNK_GRID_NAME,
    RectilinearChunkGridConfiguration,
    RectilinearChunkGridMetadata,
    RectilinearChunkGridName,
    RectilinearChunkGridObject,
    RectilinearDimSpec,
)


def canonical_dim_spec(spec: RectilinearDimSpec) -> RectilinearDimSpec:
    """Return one dimension's chunk lengths in canonical form.

    Canonical form is the shortest equivalent spelling. Adjacent equal lengths merge
    into one `[length, count]` run. A run of one is a bare length, and `[length, 1]`
    becomes `length`. The function is idempotent. For example, `[[32, 2], 32]` and
    `[32, [32, 2]]` both become `[[32, 3]]`.

    A bare integer for the whole dimension is returned unchanged. It is a step that
    repeats until it covers the dimension, whatever the dimension's length. A fixed
    list stops matching it when the array is resized. For the same reason a
    one-element list is never collapsed to a bare integer: `[32]` declares exactly one
    chunk, and `32` declares as many as it takes.

    Parameters
    ----------
    spec : RectilinearDimSpec
        One entry of `chunk_shapes`. It must already satisfy the grid's rules.

    Returns
    -------
    RectilinearDimSpec
        The entry in canonical form.
    """
    if not isinstance(spec, tuple):
        return spec
    runs: list[tuple[int, int]] = []
    for entry in spec:
        size, count = entry if isinstance(entry, tuple) else (entry, 1)
        if len(runs) != 0 and runs[-1][0] == size:
            runs[-1] = (size, runs[-1][1] + count)
        else:
            runs.append((size, count))
    return tuple(size if count == 1 else (size, count) for size, count in runs)


def canonical_chunk_shapes(
    chunk_shapes: tuple[RectilinearDimSpec, ...],
) -> tuple[RectilinearDimSpec, ...]:
    """Return every dimension's chunk lengths in canonical form.

    Parameters
    ----------
    chunk_shapes : tuple of RectilinearDimSpec
        The `chunk_shapes` of a rectilinear configuration, one entry per dimension.
        It must already satisfy the grid's rules.

    Returns
    -------
    tuple of RectilinearDimSpec
        Each entry as `canonical_dim_spec` returns it.
    """
    return tuple(canonical_dim_spec(spec) for spec in chunk_shapes)


def _canonical(
    configuration: RectilinearChunkGridConfiguration,
) -> RectilinearChunkGridConfiguration:
    """Return the configuration with its `chunk_shapes` in canonical form."""
    return RectilinearChunkGridConfiguration(
        kind=configuration["kind"],
        chunk_shapes=canonical_chunk_shapes(configuration["chunk_shapes"]),
    )


def _shape_rules(
    configuration: RectilinearChunkGridConfiguration, nested: Nested, shape: tuple[int, ...]
) -> Iterator[ValidationProblem]:
    """Check that `chunk_shapes` has an entry per dimension and each list covers it.

    "The length of `chunk_shapes` MUST match the number of dimensions of
    the array", and "The sum of the edge lengths MUST equal or exceed `L`"
    (https://github.com/zarr-developers/zarr-extensions/blob/cadd1dab6c9aebafb66080b78b583f6507466b3d/chunk-grids/rectilinear/README.md?plain=1#L62-L95).
    A bare integer repeats until it covers the dimension. It always passes. If the
    number of entries is wrong, that is the only problem reported.
    """
    chunk_shapes = configuration["chunk_shapes"]
    if len(chunk_shapes) != len(shape):
        yield ValidationProblem(
            ("chunk_shapes",),
            f"expected one chunk_shapes entry per dimension of shape, got {len(chunk_shapes)}",
            "invalid_value",
        )
        return
    for axis, (spec, extent) in enumerate(zip(chunk_shapes, shape, strict=True)):
        if isinstance(spec, int):
            continue
        covered = sum(entry if isinstance(entry, int) else entry[0] * entry[1] for entry in spec)
        if covered < extent:
            yield ValidationProblem(
                ("chunk_shapes", axis),
                f"expected chunk lengths that cover the dimension's length {extent}, "
                f"got lengths summing to {covered}",
                "invalid_value",
            )


def _chunk_lengths(
    configuration: RectilinearChunkGridConfiguration, nested: Nested, shape: tuple[int, ...]
) -> Lengths:
    """Return, for each axis, every chunk length that its entry lists.

    A bare integer is the length of every chunk along its axis. A list gives the
    length of each chunk. A `[length, count]` pair gives `count` chunks of that length
    (https://github.com/zarr-developers/zarr-extensions/blob/cadd1dab6c9aebafb66080b78b583f6507466b3d/chunk-grids/rectilinear/README.md?plain=1#L62-L95).
    Every listed length counts. That includes the length of a chunk past the array's
    edge, where the array grows when it is resized.
    """
    return tuple(
        frozenset({spec})
        if isinstance(spec, int)
        else frozenset(entry if isinstance(entry, int) else entry[0] for entry in spec)
        for spec in configuration["chunk_shapes"]
    )


RECTILINEAR_CHUNK_GRID: Final = ChunkGridDefinition(
    name=RECTILINEAR_CHUNK_GRID_NAME,
    configuration=RectilinearChunkGridConfiguration,
    canonical=_canonical,
    shape_rules=_shape_rules,
    chunk_lengths=_chunk_lengths,
)
"""The definition of the `rectilinear` chunk grid.

Checked against an array's shape, `chunk_shapes` must have one entry per dimension.
The chunk lengths of an entry written as a list must sum to at least the
dimension's length. An entry written as a bare integer always covers its dimension.

Canonical form merges adjacent equal chunk lengths into `[length, count]` runs.
`canonical_dim_spec` describes it.
"""


__all__ = [
    "RECTILINEAR_CHUNK_GRID",
    "RECTILINEAR_CHUNK_GRID_NAME",
    "RectilinearChunkGridConfiguration",
    "RectilinearChunkGridMetadata",
    "RectilinearChunkGridName",
    "RectilinearChunkGridObject",
    "RectilinearDimSpec",
    "canonical_chunk_shapes",
    "canonical_dim_spec",
]
