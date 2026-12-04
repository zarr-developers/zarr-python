"""The rules of a fill value written in base64, which the data types whose fill values are bytes share, and the default codec of those whose values vary in length.

The type of one byte of such a fill value, `ByteValue`, is in
`zarr_metadata.v3._types.data_type`.
"""

from collections.abc import Iterator

from zarr_metadata._json import ValidationProblem
from zarr_metadata._numpy import base64_decoded, base64_problems, base64_spelling
from zarr_metadata.v3._types.codec import VLEN_BYTES_CODEC_NAME, VlenBytesCodecObject


def base64_fill_value_rules(
    configuration: object, nested: object, value: object
) -> Iterator[ValidationProblem]:
    """Check that a fill value written as a string is standard-alphabet base64: a data type's `fill_value_rules`.

    `Base64Bytes` is a `NewType` of `str`, so a fill value annotated with
    it accepts any string. Pass this rule as the data type's
    `fill_value_rules` to reject a string that is not base64. A value of
    any other shape is not checked here, so the rule also serves a fill
    value that may be written another way, such as
    `tuple[ByteValue, ...] | Base64Bytes`. A rule that checks more, such
    as the number of bytes, yields from this one first.
    """
    if isinstance(value, str):
        yield from base64_problems(value)


def vlen_bytes_codec(*_: object) -> VlenBytesCodecObject:
    """The array -> bytes codec of a data type whose values are byte strings that vary in length: `vlen-bytes`, as zarr-python chooses it (https://github.com/zarr-developers/zarr-python/blob/0981311c07f0a8dc8650b74e33bd385ccb411f26/src/zarr/core/array.py#L5114-L5139)."""
    return {"name": VLEN_BYTES_CODEC_NAME}


__all__ = [
    "base64_decoded",
    "base64_fill_value_rules",
    "base64_problems",
    "base64_spelling",
    "vlen_bytes_codec",
]
