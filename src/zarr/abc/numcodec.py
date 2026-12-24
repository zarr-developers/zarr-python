from typing import Any, Protocol, Self, TypeGuard

import numpy as np


class Numcodec(Protocol):
    """
    A protocol that models the ``numcodecs.abc.Codec`` interface.

    This protocol should be considered experimental. Expect the type annotations for ``buf`` and
    ``out`` to narrow in the future.
    """

    codec_id: str

    def encode(self, buf: Any) -> Any:
        """Encode data from ``buf``.

        Parameters
        ----------
        buf : Any
            Data to be encoded.

        Returns
        -------
        enc: Any
            Encoded data.
        """
        ...

    def decode(self, buf: Any, out: Any | None = None) -> Any:
        """
        Decode data in ``buf``.

        Parameters
        ----------
        buf : Any
            Encoded data.
        out : Any
            Writeable buffer to store decoded data. If provided, this buffer must
            be exactly the right size to store the decoded data.

        Returns
        -------
        dec : Any
            Decoded data.
        """
        ...

    def get_config(self) -> Any:
        """
        Return a JSON-serializable configuration dictionary for this
        codec. Must include an ``'id'`` field with the codec identifier.
        """
        ...

    @classmethod
    def from_config(cls, config: Any) -> Self:
        """
        Instantiate a codec from a configuration dictionary.

        Parameters
        ----------
        config : Any
            A configuration dictionary for this codec.
        """
        ...


def _is_numcodec_cls(obj: object) -> TypeGuard[type[Numcodec]]:
    """
    Check if the given object is a class implements the Numcodec protocol.

    The @runtime_checkable decorator does not allow issubclass checks for protocols with non-method
    members (i.e., attributes), so we use this function to manually check for the presence of the
    required attributes and methods on a given object.
    """
    return (
        isinstance(obj, type)
        and hasattr(obj, "codec_id")
        and isinstance(obj.codec_id, str)
        and hasattr(obj, "encode")
        and callable(obj.encode)
        and hasattr(obj, "decode")
        and callable(obj.decode)
        and hasattr(obj, "get_config")
        and callable(obj.get_config)
        and hasattr(obj, "from_config")
        and callable(obj.from_config)
    )


def _is_numcodec(obj: object) -> TypeGuard[Numcodec]:
    """
    Check if the given object implements the Numcodec protocol.

    The @runtime_checkable decorator does not allow issubclass checks for protocols with non-method
    members (i.e., attributes), so we use this function to manually check for the presence of the
    required attributes and methods on a given object.
    """
    return _is_numcodec_cls(type(obj))


def _check_numcodec_dtypes(codec: Numcodec) -> None:
    """
    Raise if a numcodecs codec is configured with both a date or time and a string data type.

    This is a security check. Codecs such as ``AsType`` and ``FixedScaleOffset`` convert between
    the data types that they are configured with, which come from the metadata of the array. NumPy
    before 2.4.5 writes past the end of the output when it converts timedelta64 to a short string,
    so opening an untrusted array could corrupt memory. The conversion happens inside numcodecs,
    where zarr cannot check it, so refuse the codec before it is used.

    The check does not depend on the version of NumPy, the direction of the conversion, or the
    length of the string, and includes datetime64, so that it is simple and an array is either
    readable everywhere or nowhere.

    Parameters
    ----------
    codec : Numcodec
        The codec to check. Every attribute that is a NumPy data type is considered.

    Raises
    ------
    ValueError
        If one attribute is a datetime64 or timedelta64 data type and another is a string data
        type (``S``, ``U`` or ``T``).
    """
    time_dtype = string_dtype = None
    for value in getattr(codec, "__dict__", {}).values():
        if not isinstance(value, np.dtype):
            continue
        # NumPy converts the items of a subarray data type such as "(1,)S1", whose own kind is "V"
        item_dtype = value
        while item_dtype.subdtype is not None:
            item_dtype = item_dtype.subdtype[0]
        if item_dtype.kind in "mM":
            time_dtype = value
        elif item_dtype.kind in "SUT":
            string_dtype = value
    if time_dtype is not None and string_dtype is not None:
        raise ValueError(
            f"The {codec.codec_id!r} codec is configured with the data types {time_dtype} and "
            f"{string_dtype}. Zarr refuses to convert between dates or times and strings in a "
            "codec for security reasons: NumPy < 2.4.5 writes out of bounds when it converts "
            "timedelta64 to a short string."
        )
