"""The rule that the variable-length codecs `vlen-utf8` and `vlen-bytes` share."""

from collections.abc import Iterator

from zarr_metadata._json import ValidationProblem, shown
from zarr_metadata.definition._definition import AcceptedDeclaration
from zarr_metadata.v3._definition import Chunk


def vlen_problems(chunk: Chunk, compatible: frozenset[str]) -> Iterator[ValidationProblem]:
    """Check that the chunk's data type is one of the `compatible` data types.

    Each value is written as its length followed by its bytes. Each codec reads those
    bytes as the values of particular data types. `vlen-utf8` and `vlen-bytes` are
    therefore not compatible with each other's data type, even though both vary in
    size.

    Parameters
    ----------
    chunk : Chunk
        The chunk the codec encodes.
    compatible : frozenset of str
        The definition names of the compatible data types.

    Yields
    ------
    ValidationProblem
        One problem when the data type is not compatible. Nothing when the context
        did not read the data type.
    """
    data_type = chunk.data_type
    if not isinstance(data_type, AcceptedDeclaration) or data_type.definition.name in compatible:
        return
    expected = " or ".join(shown(name) for name in sorted(compatible))
    yield ValidationProblem(
        (),
        f"expected a chunk of data type {expected}, got {shown(data_type.name)}",
        "invalid_value",
    )
