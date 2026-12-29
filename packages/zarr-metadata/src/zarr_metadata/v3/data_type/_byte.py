"""Rules and a default codec shared by the data types whose fill values are bytes.

`base64_fill_value_rules` checks a fill value written in base64.
`vlen_bytes_codec` is the default codec of the data types whose values vary in
length. The type of one byte of such a fill value, `ByteValue`, is in
`zarr_metadata.v3._types.data_type`.
"""

from collections.abc import Iterator

from zarr_metadata._json import ValidationProblem
from zarr_metadata._numpy import base64_problems
from zarr_metadata.v3._types.codec import VLEN_BYTES_CODEC_NAME, VlenBytesCodecObject


def base64_fill_value_rules(
    configuration: object, nested: object, value: object
) -> Iterator[ValidationProblem]:
    """Check that a fill value written as a string is standard-alphabet base64.

    Pass this function as a data type's `fill_value_rules`. `Base64Bytes` is a
    `NewType` of `str`, and a fill value annotated with it accepts any string. This
    rule reports a string that is not base64. A value that is not a string is not
    checked. The rule therefore also serves a fill value that may be written another
    way, such as `tuple[ByteValue, ...] | Base64Bytes`. A rule that checks more, such
    as the number of bytes, yields from this one first.

    Parameters
    ----------
    configuration : object
        The data type's configuration. Not used.
    nested : object
        The data type's nested declarations. Not used.
    value : object
        The fill value.

    Yields
    ------
    ValidationProblem
        Each problem of a `value` that is a string and is not standard-alphabet
        base64.
    """
    if isinstance(value, str):
        yield from base64_problems(value)


def vlen_bytes_codec(*_: object) -> VlenBytesCodecObject:
    """Return the `vlen-bytes` codec, the default codec of variable-length bytes.

    Pass this function as the `array_bytes_codec_default` of a data type whose values
    are byte strings that vary in length. zarr-python chooses the same codec
    (https://github.com/zarr-developers/zarr-python/blob/0981311c07f0a8dc8650b74e33bd385ccb411f26/src/zarr/core/array.py#L5114-L5139).

    Parameters
    ----------
    *_ : object
        Ignored.

    Returns
    -------
    VlenBytesCodecObject
        The declaration `{"name": "vlen-bytes"}`.
    """
    return {"name": VLEN_BYTES_CODEC_NAME}


__all__ = ["base64_fill_value_rules", "vlen_bytes_codec"]
