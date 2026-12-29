"""Types and definition of the `blosc` codec.

See https://zarr-specs.readthedocs.io/en/latest/v3/codecs/blosc/index.html
"""

from collections.abc import Iterator
from typing import Final

from zarr_metadata._json import ValidationProblem
from zarr_metadata.definition._definition import Nested
from zarr_metadata.v3._definition import BytesBytesCodecDefinition
from zarr_metadata.v3._types.codec import (
    BLOSC_CNAME,
    BLOSC_CODEC_NAME,
    BLOSC_NO_SHUFFLE,
    BLOSC_SHUFFLE,
    BloscCName,
    BloscCodecConfiguration,
    BloscCodecMetadata,
    BloscCodecName,
    BloscCodecObject,
    BloscShuffle,
)


def _rules(configuration: BloscCodecConfiguration, nested: Nested) -> Iterator[ValidationProblem]:
    """Check `typesize` against `shuffle`.

    For `noshuffle`, the spec says of `typesize` that "the value is ignored", and
    nothing is checked. For either other shuffle, `typesize` is required and must be
    at least 1. The configuration type expresses neither requirement.
    """
    shuffle = configuration["shuffle"]
    if shuffle != BLOSC_NO_SHUFFLE:
        typesize = configuration.get("typesize")
        if typesize is None:
            yield ValidationProblem(
                ("typesize",), f"typesize is required when shuffle is {shuffle!r}", "missing_key"
            )
        elif typesize < 1:
            yield ValidationProblem(
                ("typesize",),
                f"expected a positive integer, got {typesize}",
                "invalid_value",
                ctx={"ge": 1},
            )


def _canonical(configuration: BloscCodecConfiguration) -> BloscCodecConfiguration:
    """Remove `typesize` when `shuffle` is `noshuffle`.

    The spec says of that case that "the value is ignored". Two configurations that
    differ only in `typesize` then describe the same codec.
    """
    if configuration["shuffle"] != BLOSC_NO_SHUFFLE or "typesize" not in configuration:
        return configuration
    simpler = configuration.copy()
    del simpler["typesize"]
    return simpler


BLOSC_CODEC: Final = BytesBytesCodecDefinition(
    name=BLOSC_CODEC_NAME,
    configuration=BloscCodecConfiguration,
    size="dynamic",
    rules=_rules,
    canonical=_canonical,
)
"""The definition of the `blosc` codec, a bytes -> bytes codec of dynamic size.

`typesize` is required and must be at least 1, unless `shuffle` is `"noshuffle"`.
For `"noshuffle"` the spec says of `typesize` that "the value is ignored", and
canonical form omits it.
"""


__all__ = [
    "BLOSC_CNAME",
    "BLOSC_CODEC",
    "BLOSC_CODEC_NAME",
    "BLOSC_NO_SHUFFLE",
    "BLOSC_SHUFFLE",
    "BloscCName",
    "BloscCodecConfiguration",
    "BloscCodecMetadata",
    "BloscCodecName",
    "BloscCodecObject",
    "BloscShuffle",
]
