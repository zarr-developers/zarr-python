from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Final, Literal, Self, TypeGuard, cast, overload

import numpy as np
from numpy.lib.recfunctions import repack_fields

from zarr.core.common import NamedConfig
from zarr.core.context import Context, Resolver
from zarr.core.dtype.common import (
    DTypeConfig_V2,
    DTypeJSON,
    HasItemSize,
    StructuredName_V2,
    check_dtype_spec_no_object_codec_v2,
    check_structured_dtype_name_v2,
    v3_unstable_dtype_warning,
)
from zarr.core.dtype.npy.common import (
    bytes_from_json,
    bytes_to_json,
    check_json_str,
)
from zarr.core.dtype.registry import _NestedDataTypeValidationError
from zarr.core.dtype.wrapper import TBaseDType, TBaseScalar, ZDType
from zarr.errors import DataTypeValidationError, ZarrUserWarning

if TYPE_CHECKING:
    from zarr.core.common import JSON, ZarrFormat

StructuredScalarLike = list[object] | tuple[object, ...] | bytes | int

# The root of the zarr package, used to attribute layout warnings to the caller outside zarr.
_ZARR_PACKAGE_ROOT = str(Path(__file__).parents[3])


# NumPy < 2.6 stores the item size and the field offsets of a structured data type as 32-bit
# integers, and lets them wrap. It refuses larger sizes for every other data type.
_MAX_ITEM_SIZE: Final = 2**31 - 1


def check_native_dtype_layout(dtype: np.dtype[Any]) -> None:
    """
    Check that the item size and the field offsets of a NumPy data type did not wrap.

    Use this for a NumPy data type that was created from untrusted input without a `ZDType`, such
    as one named in the configuration of a codec. Padding and overlapping fields are allowed.

    Raises
    ------
    ValueError
        If the data type, or a data type nested in it, takes more than `_MAX_ITEM_SIZE` bytes, or
        has a field that is not inside the item.
    """
    if dtype.subdtype is not None:
        check_native_dtype_layout(dtype.subdtype[0])
    is_valid = 0 <= dtype.itemsize <= _MAX_ITEM_SIZE
    for field_dtype, offset, *_ in (dtype.fields or {}).values():
        check_native_dtype_layout(field_dtype)
        # A wrapped offset is negative, and a wrapped item size is less than the end of a field.
        is_valid = is_valid and 0 <= offset <= dtype.itemsize - field_dtype.itemsize
    if not is_valid:
        raise ValueError(
            f"A data type must take at most {_MAX_ITEM_SIZE} bytes in total, and its fields must "
            f"be inside the item. Got {dtype!r}."
        )


def _unsupported_field_feature(dtype: np.dtype[np.void]) -> str | None:
    """
    Check for field features unsupported by this implementation's native dtype conversion.

    `Structured.fields` stores `(name, ZDType)` pairs and `to_native_dtype` packs them
    contiguously. This conversion does not preserve NumPy field titles or subarray shapes.
    Reject those features, including in nested fields, rather than silently losing them:

    - field titles, e.g. `np.dtype([(("title", "name"), "i4")])`
    - subarray fields, e.g. `np.dtype([("name", "i4", (2,))])`

    These are implementation restrictions. In particular, Zarr V2 supports subarray
    field descriptors; this implementation does not preserve them.

    Returns
    -------
    str | None
        `None` if these field features are supported, otherwise a description of the problem.

    Notes
    -----
    This is an implementation limitation, not a statement about the V2 format, which has
    an encoding for subarray fields.
    """
    names = dtype.names
    fields = dtype.fields
    if names is None or fields is None:  # pragma: no cover - only called on structured dtypes
        return None
    for name in names:
        field_dtype, _offset, *title = fields[name]
        if title:
            return f"field {name!r} has a title ({title[0]!r})"
        if field_dtype.subdtype is not None:
            return f"field {name!r} is a subarray with shape {field_dtype.shape}"
        if field_dtype.names is not None:
            reason = _unsupported_field_feature(field_dtype)
            if reason is not None:
                return f"within field {name!r}: {reason}"
    return None


def _default_resolver(*, zarr_format: ZarrFormat) -> Resolver:
    """A resolver for the default registry, at the top of a document."""
    return Resolver(context=Context.default(), zarr_format=zarr_format)


def _resolve_field(data: DTypeJSON, resolver: Resolver) -> ZDType[TBaseDType, TBaseScalar]:
    """
    Resolve the data type of a structured field. A field data type that matches nothing makes the
    structured data type invalid, rather than a different data type.
    """
    try:
        return resolver.resolve_data_type(data)
    except DataTypeValidationError:
        raise
    except ValueError as e:
        raise _NestedDataTypeValidationError(str(e)) from e


class StructuredJSON_V2(DTypeConfig_V2[StructuredName_V2, None]):
    """
    A wrapper around the JSON representation of the ``Structured`` data type in Zarr V2.

    The ``name`` field is a sequence of sequences, where each inner sequence has two values:
    the field name and the data type name for that field (which could be another sequence).
    The data type names are strings, and the object codec ID is always None.

    References
    ----------
    The structure of the ``name`` field is defined in the Zarr V2
    [specification document](https://github.com/zarr-developers/zarr-specs/blob/main/docs/v2/v2.0.rst#data-type-encoding).

    Examples
    --------
    ```python
    {
        "name": [
            ["f0", "<m8[10s]"],
            ["f1", "<m8[10s]"],
        ],
        "object_codec_id": None
    }
    ```
    """


class StructuredJSON_V3(
    NamedConfig[Literal["structured"], dict[str, Sequence[Sequence[str | DTypeJSON]]]]
):
    """
    A JSON representation of a structured data type in Zarr V3 (legacy format).

    This is the legacy format using tuple-style field definitions.
    For the canonical format, see ``StructJSON_V3``.

    Examples
    --------
    ```python
    {
        "name": "structured",
        "configuration": {
            "fields": [
                ["f0", "int32"],
                ["f1", "float64"],
            ]
        }
    }
    ```
    """


class StructJSON_V3(
    NamedConfig[Literal["struct"], dict[str, Sequence[dict[str, str | DTypeJSON]]]]
):
    """
    A JSON representation of a structured data type in Zarr V3 (canonical format).

    References
    ----------
    The Zarr V3 specification for this data type is defined in the zarr-extensions repository:
    https://github.com/zarr-developers/zarr-extensions/tree/main/data-types/struct

    Examples
    --------
    ```python
    {
        "name": "struct",
        "configuration": {
            "fields": [
                {"name": "f0", "data_type": "int32"},
                {"name": "f1", "data_type": "float64"},
            ]
        }
    }
    ```
    """


@dataclass(frozen=True, kw_only=True)
class Structured(ZDType[np.dtypes.VoidDType[int], np.void], HasItemSize):
    """
    A Zarr data type for arrays containing structured scalars, AKA "record arrays" (legacy format).

    Wraps the NumPy `np.dtypes.VoidDType` if the data type has fields. Scalars for this data
    type are instances of `np.void`, with a ``fields`` attribute.

    This class handles the legacy "structured" format with tuple-style field definitions.
    For the canonical "struct" format, see ``Struct``.

    Attributes
    ----------
    fields : Sequence[tuple[str, ZDType]]
        The fields of the structured dtype. Together they can take at most 2147483647 bytes.
        Creating a data type with larger fields raises a ``ValueError``.

    References
    ----------
    The Zarr V2 data type specification can be found [here](https://github.com/zarr-developers/zarr-specs/blob/main/docs/v2/v2.0.rst#data-type-encoding).
    """

    _zarr_v3_name: ClassVar[Literal["structured"]] = "structured"
    dtype_cls = np.dtypes.VoidDType  # type: ignore[assignment]
    fields: tuple[tuple[str, ZDType[TBaseDType, TBaseScalar]], ...]

    def __post_init__(self) -> None:
        if len(self.fields) < 1:
            raise ValueError(f"must have at least one field. Got {self.fields!r}")

        # Add up the sizes here, because the item size of the NumPy data type can have wrapped.
        # A nested structured data type made this check when it was created.
        item_size = sum(field.to_native_dtype().itemsize for _, field in self.fields)
        if item_size > _MAX_ITEM_SIZE:
            raise ValueError(
                f"The fields of a structured data type must take at most {_MAX_ITEM_SIZE} bytes "
                f"in total. Got {item_size} bytes."
            )

    @classmethod
    def _check_native_dtype(cls, dtype: TBaseDType) -> TypeGuard[np.dtypes.VoidDType[int]]:
        """
        Check that this dtype is a numpy structured dtype

        Parameters
        ----------
        dtype : np.dtypes.DTypeLike
            The dtype to check.

        Returns
        -------
        TypeGuard[np.dtypes.VoidDType]
            True if the dtype matches, False otherwise.
        """
        return isinstance(dtype, cls.dtype_cls) and dtype.fields is not None

    @classmethod
    def from_native_dtype(cls, dtype: TBaseDType) -> Self:
        """
        Create a Structured ZDType from a native NumPy data type.

        Parameters
        ----------
        dtype : TBaseDType
            The native data type.

        Returns
        -------
        Self
            An instance of this data type.

        Raises
        ------
        DataTypeValidationError
            If the input data type is not an instance of np.dtypes.VoidDType with a non-null
            ``fields`` attribute.
        ValueError
            If the input has field titles or subarray fields, which this implementation's
            native dtype conversion does not support.

        Warns
        -----
        ZarrUserWarning
            If a non-default field layout is converted to a packed layout. Field values are
            preserved when writing arrays, but offsets and itemsize may change.

        Notes
        -----
        This method attempts to resolve the fields of the structured dtype using the data type
        registry.
        """
        from zarr.core.dtype import get_data_type_from_native_dtype

        fields: list[tuple[str, ZDType[TBaseDType, TBaseScalar]]] = []
        if cls._check_native_dtype(dtype):
            reason = _unsupported_field_feature(dtype)
            if reason is not None:
                # NOTE: this is a ValueError rather than a DataTypeValidationError on purpose.
                # The data type registry suppresses DataTypeValidationError (treating it as
                # "this dtype does not match"), but a dtype with an unsupported field feature
                # *does* match this dtype class -- it simply cannot be represented faithfully --
                # so we must raise an error the registry propagates to the caller.
                raise ValueError(
                    f"Cannot convert the structured data type {dtype}: {reason}. "
                    "Zarr-Python's current structured dtype conversion does not support "
                    "field titles or subarray fields."
                )
            # Repack once, at the top level, before resolving the fields. Nested fields then
            # reach the registry already packed, so a padded nested field warns exactly once,
            # here, rather than once per level of nesting.
            packed = cast("np.dtype[np.void]", repack_fields(dtype, recurse=True))
            if packed != dtype:
                warnings.warn(
                    "The structured dtype is converted to a packed field layout. "
                    "Field values are preserved when writing arrays, but field offsets and "
                    "itemsize may change.",
                    ZarrUserWarning,
                    # Attribute the warning to the first frame outside the zarr package, since
                    # the depth of the call chain that leads here varies by entry point. This
                    # reaches the caller for direct uses of the dtype API; the synchronous array
                    # API runs on the event loop thread, where no caller frame is available.
                    skip_file_prefixes=(_ZARR_PACKAGE_ROOT,),
                )
            # Iterate over `names` rather than `fields`: the `fields` mapping also
            # contains an entry for every field title, which would duplicate titled fields.
            for key in packed.names:  # type: ignore[union-attr]
                dtype_wrapped = get_data_type_from_native_dtype(packed.fields[key][0])  # type: ignore[index]
                fields.append((key, dtype_wrapped))

            return cls(fields=tuple(fields))
        raise DataTypeValidationError(
            f"Invalid data type: {dtype}. Expected an instance of {cls.dtype_cls}"
        )

    def to_native_dtype(self) -> np.dtypes.VoidDType[int]:
        """
        Convert the structured Zarr data type to a native NumPy void dtype.

        This method constructs a NumPy dtype with fields corresponding to the
        fields of the structured Zarr data type, by converting each field's
        data type to its native dtype representation.

        Returns
        -------
        np.dtypes.VoidDType[int]
            The native NumPy void dtype representing the structured data type.
        """

        return cast(
            "np.dtypes.VoidDType[int]",
            np.dtype([(key, dtype.to_native_dtype()) for (key, dtype) in self.fields]),
        )

    @classmethod
    def _check_json_v2(
        cls,
        data: DTypeJSON,
    ) -> TypeGuard[StructuredJSON_V2]:
        """
        Check if the input is a valid JSON representation of a Structured data type
        for Zarr V2.

        The input data must be a mapping that contains a "name" key that is not a str,
        and an "object_codec_id" key that is None.

        Parameters
        ----------
        data : DTypeJSON
            The JSON data to check.

        Returns
        -------
        TypeGuard[StructuredJSON_V2]
            True if the input is a valid JSON representation of a Structured data type
            for Zarr V2, False otherwise.
        """
        return (
            check_dtype_spec_no_object_codec_v2(data)
            and not isinstance(data["name"], str)
            and check_structured_dtype_name_v2(data["name"])
        )

    @classmethod
    def _check_json_v3(cls, data: DTypeJSON) -> TypeGuard[StructuredJSON_V3]:
        """
        Check that the input is a valid JSON representation of this class in Zarr V3.

        Parameters
        ----------
        data : DTypeJSON
            The JSON data to check.

        Returns
        -------
        TypeGuard[StructuredJSON_V3]
            True if the input is a valid JSON representation of a structured data type for Zarr V3,
            False otherwise.
        """
        return (
            isinstance(data, dict)
            and set(data.keys()) == {"name", "configuration"}
            and data["name"] == cls._zarr_v3_name
            and isinstance(data["configuration"], dict)
            and set(data["configuration"].keys()) == {"fields"}
        )

    @classmethod
    def _from_json_v2(cls, data: DTypeJSON) -> Self:
        # the fields are resolved from the default registry
        return cls._from_json_resolved_v2(data, resolver=_default_resolver(zarr_format=2))

    @classmethod
    def _from_json_v3(cls, data: DTypeJSON) -> Self:
        # the fields are resolved from the default registry
        return cls._from_json_resolved_v3(data, resolver=_default_resolver(zarr_format=3))

    @classmethod
    def _from_json_resolved(cls, data: DTypeJSON, *, resolver: Resolver) -> Self:
        if resolver.zarr_format == 2:
            return cls._from_json_resolved_v2(data, resolver=resolver)
        if resolver.zarr_format == 3:
            return cls._from_json_resolved_v3(data, resolver=resolver)
        raise ValueError(
            f"zarr_format must be 2 or 3, got {resolver.zarr_format}"
        )  # pragma: no cover

    @classmethod
    def _from_json_resolved_v2(cls, data: DTypeJSON, *, resolver: Resolver) -> Self:
        if cls._check_json_v2(data):
            # structured dtypes are constructed directly from a list of lists
            # note that we do not handle the object codec here! this will prevent structured
            # dtypes from containing object dtypes.
            name = data["name"]
            return cls(
                fields=tuple(
                    (  # type: ignore[misc]
                        f_name,
                        _resolve_field(
                            {"name": f_dtype, "object_codec_id": None},
                            # the location in the data type as written in the document, which
                            # is the "name" of the Zarr V2 data type JSON
                            resolver.at(index, 1),
                        ),
                    )
                    for index, (f_name, f_dtype) in enumerate(name)
                )
            )
        msg = f"Invalid JSON representation of {cls.__name__}. Got {data!r}, expected a JSON array of arrays"
        raise DataTypeValidationError(msg)

    @classmethod
    def _from_json_resolved_v3(cls, data: DTypeJSON, *, resolver: Resolver) -> Self:
        if cls._check_json_v3(data):
            config = data["configuration"]
            meta_fields = config["fields"]
            return cls(
                fields=tuple(
                    (  # type: ignore[misc]
                        f_name,
                        _resolve_field(f_dtype, resolver.at("configuration", "fields", index, 1)),
                    )
                    for index, (f_name, f_dtype) in enumerate(meta_fields)
                )
            )
        msg = f"Invalid JSON representation of {cls.__name__}. Got {data!r}, expected a JSON object with the key {cls._zarr_v3_name!r}"
        raise DataTypeValidationError(msg)

    @overload
    def to_json(self, zarr_format: Literal[2]) -> StructuredJSON_V2: ...

    @overload
    def to_json(self, zarr_format: Literal[3]) -> StructuredJSON_V3: ...

    def to_json(self, zarr_format: ZarrFormat) -> StructuredJSON_V2 | StructuredJSON_V3:
        """
        Convert the structured data type to a JSON-serializable form.

        Parameters
        ----------
        zarr_format : ZarrFormat
            The Zarr format version. Accepted values are 2 and 3.

        Returns
        -------
        StructuredJSON_V2 | StructuredJSON_V3
            The JSON representation of the structured data type.

        Raises
        ------
        ValueError
            If the zarr_format is not 2 or 3.
        """
        if zarr_format == 2:
            fields = [
                [f_name, f_dtype.to_json(zarr_format=zarr_format)["name"]]
                for f_name, f_dtype in self.fields
            ]
            return {"name": fields, "object_codec_id": None}
        elif zarr_format == 3:
            v3_unstable_dtype_warning(self)
            fields = [
                [f_name, f_dtype.to_json(zarr_format=zarr_format)]  # type: ignore[list-item]
                for f_name, f_dtype in self.fields
            ]
            base_dict = {
                "name": self._zarr_v3_name,
                "configuration": {"fields": fields},
            }
            return cast("StructuredJSON_V3", base_dict)
        raise ValueError(f"zarr_format must be 2 or 3, got {zarr_format}")  # pragma: no cover

    def _check_scalar(self, data: object) -> TypeGuard[StructuredScalarLike]:
        # TODO: implement something more precise here!
        """
        Check that the input is a valid scalar value for this structured data type.

        Parameters
        ----------
        data : object
            The scalar value to check.

        Returns
        -------
        TypeGuard[StructuredScalarLike]
            Whether the input is a valid scalar value for this structured data type.
        """
        return isinstance(data, (bytes, list, tuple, int, np.void))

    def _cast_scalar_unchecked(self, data: StructuredScalarLike) -> np.void:
        """
        Cast a python object to a numpy structured scalar without type checking.

        Parameters
        ----------
        data : StructuredScalarLike
            The data to cast.

        Returns
        -------
        np.void
            The casted data as a numpy structured scalar.

        Notes
        -----
        This method does not perform any type checking.
        The input data must be castable to a numpy structured scalar.

        """
        na_dtype = self.to_native_dtype()
        if isinstance(data, bytes):
            res = np.frombuffer(data, dtype=na_dtype)[0]
        elif isinstance(data, list | tuple):
            res = np.array([tuple(data)], dtype=na_dtype)[0]
        else:
            res = np.array([data], dtype=na_dtype)[0]
        return cast("np.void", res)

    def cast_scalar(self, data: object) -> np.void:
        """
        Cast a Python object to a NumPy structured scalar.

        This function attempts to cast the provided data to a NumPy structured scalar.
        If the data is compatible with the structured scalar type, it is cast without
        type checking. Otherwise, a TypeError is raised.

        Parameters
        ----------
        data : object
            The data to be cast to a NumPy structured scalar.

        Returns
        -------
        np.void
            The data cast as a NumPy structured scalar.

        Raises
        ------
        TypeError
            If the data cannot be converted to a NumPy structured scalar.
        """

        if self._check_scalar(data):
            return self._cast_scalar_unchecked(data)
        msg = (
            f"Cannot convert object {data!r} with type {type(data)} to a scalar compatible with the "
            f"data type {self}."
        )
        raise TypeError(msg)

    def default_scalar(self) -> np.void:
        """
        Get the default scalar value for this structured data type.

        Returns
        -------
        np.void
            The default scalar value, which is the scalar representation of 0
            cast to this structured data type.
        """

        values: list[object] = []
        for _, field in self.fields:
            dtype = field.to_native_dtype()
            if isinstance(field, Structured):
                value = field.default_scalar()
            elif (
                isinstance(dtype, np.dtypes.DateTime64DType)
                and np.datetime_data(cast("np.dtypes.DateTime64DType", dtype))[0] == "generic"
            ):
                # NumPy rejects casting integer zero to generic datetime, but a
                # zero count is representable by viewing the integer storage.
                value = np.zeros(1, dtype=dtype.byteorder + "i8").view(dtype)[0]
            else:
                value = np.zeros(1, dtype=dtype)[0]
            values.append(value)
        return self._cast_scalar_unchecked(tuple(values))

    def _scalar_bytes_to_void(self, data: bytes, zarr_format: ZarrFormat) -> np.void:
        """Read the raw bytes of a base64 fill value as a scalar of this data type.

        Zarr V2 metadata spells out the byte order of every field. Zarr V3 metadata has
        none, so V3 fill value bytes are little-endian, like the default `bytes` codec.
        """
        dtype = self.to_native_dtype()
        stored = dtype if zarr_format == 2 else dtype.newbyteorder("<")
        return cast("np.void", np.frombuffer(data, dtype=stored).astype(dtype)[0])

    def _void_to_scalar_bytes(self, data: np.void, zarr_format: ZarrFormat) -> bytes:
        """Inverse of `_scalar_bytes_to_void`."""
        dtype = self.to_native_dtype()
        stored = dtype if zarr_format == 2 else dtype.newbyteorder("<")
        return np.asarray(data).astype(stored).tobytes()

    def from_json_scalar(self, data: JSON, *, zarr_format: ZarrFormat) -> np.void:
        """
        Read a JSON-serializable value as a NumPy structured scalar.

        Parameters
        ----------
        data : JSON
            The JSON-serializable value.
        zarr_format : ZarrFormat
            The zarr format version.

        Returns
        -------
        np.void
            The NumPy structured scalar.

        Raises
        ------
        TypeError
            If the input is not a base64-encoded string.
        """
        if check_json_str(data):
            as_bytes = bytes_from_json(data, zarr_format=zarr_format)
            return self._scalar_bytes_to_void(as_bytes, zarr_format)
        raise TypeError(f"Invalid type: {data}. Expected a string.")

    def to_json_scalar(self, data: object, *, zarr_format: ZarrFormat) -> str | dict[str, JSON]:
        """
        Convert a scalar to a JSON-serializable string representation.

        Parameters
        ----------
        data : object
            The scalar to convert.
        zarr_format : ZarrFormat
            The zarr format version.

        Returns
        -------
        str | dict[str, JSON]
            A string representation of the scalar, which is a base64-encoded
            string of the bytes that make up the scalar. Subclasses may return
            a dict for V3 format.
        """
        return bytes_to_json(
            self._void_to_scalar_bytes(self.cast_scalar(data), zarr_format), zarr_format
        )

    @property
    def item_size(self) -> int:
        """
        The size of a single scalar in bytes.

        Returns
        -------
        int
            The size of a single scalar in bytes.
        """
        return self.to_native_dtype().itemsize

    def has_multi_byte_fields(self) -> bool:
        """
        Check if this structured dtype has any fields with item_size > 1.

        Returns
        -------
        bool
            True if any field has item_size > 1, False otherwise.
        """
        return any(
            isinstance(field_dtype, HasItemSize) and field_dtype.item_size > 1
            for _, field_dtype in self.fields
        )


@dataclass(frozen=True, kw_only=True)
class Struct(Structured):
    """
    A Zarr data type for arrays containing structured scalars, AKA "record arrays".

    Wraps the NumPy `np.dtypes.VoidDType` if the data type has fields. Scalars for this data
    type are instances of `np.void`, with a ``fields`` attribute.

    This is the canonical data type registered for structured arrays. It reads both
    the canonical ``"struct"`` format (object-style fields) and the legacy ``"structured"``
    format (tuple-style fields), but always writes the canonical ``"struct"`` format.

    Attributes
    ----------
    fields : Sequence[tuple[str, ZDType]]
        The fields of the structured dtype. Together they can take at most 2147483647 bytes.
        Creating a data type with larger fields raises a ``ValueError``.

    References
    ----------
    The Zarr V3 specification for this data type is defined in the zarr-extensions repository:
    https://github.com/zarr-developers/zarr-extensions/tree/main/data-types/struct

    The Zarr V2 data type specification can be found [here](https://github.com/zarr-developers/zarr-specs/blob/main/docs/v2/v2.0.rst#data-type-encoding).
    """

    _zarr_v3_name: ClassVar[Literal["struct"]] = "struct"  # type: ignore[assignment]

    @classmethod
    def _check_json_v3(cls, data: DTypeJSON) -> TypeGuard[StructJSON_V3]:  # type: ignore[override]
        return (
            isinstance(data, dict)
            and set(data.keys()) == {"name", "configuration"}
            and data["name"] in ("struct", "structured")
            and isinstance(data["configuration"], dict)
            and set(data["configuration"].keys()) == {"fields"}
        )

    @classmethod
    def _from_json_resolved_v3(cls, data: DTypeJSON, *, resolver: Resolver) -> Self:
        if cls._check_json_v3(data):
            config = data["configuration"]
            meta_fields = config["fields"]
            parsed_fields: list[tuple[str, ZDType[TBaseDType, TBaseScalar]]] = []
            for index, field in enumerate(meta_fields):
                if isinstance(field, dict):
                    f_name = field["name"]
                    f_dtype = field["data_type"]
                    f_resolver = resolver.at("configuration", "fields", index, "data_type")
                else:
                    # Legacy tuple-style field format from "structured" dtype
                    f_name, f_dtype = field  # type: ignore[unreachable]
                    f_resolver = resolver.at("configuration", "fields", index, 1)
                parsed_fields.append((f_name, _resolve_field(f_dtype, f_resolver)))  # type: ignore[arg-type]
            return cls(fields=tuple(parsed_fields))
        msg = f"Invalid JSON representation of {cls.__name__}. Got {data!r}, expected a JSON object with the key {cls._zarr_v3_name!r}"
        raise DataTypeValidationError(msg)

    @overload  # type: ignore[override]
    def to_json(self, zarr_format: Literal[2]) -> StructuredJSON_V2: ...

    @overload
    def to_json(self, zarr_format: Literal[3]) -> StructJSON_V3: ...

    def to_json(self, zarr_format: ZarrFormat) -> StructuredJSON_V2 | StructJSON_V3:
        if zarr_format == 2:
            fields_v2 = [
                [f_name, f_dtype.to_json(zarr_format=zarr_format)["name"]]
                for f_name, f_dtype in self.fields
            ]
            return {"name": fields_v2, "object_codec_id": None}
        elif zarr_format == 3:
            # The "struct" data type has a stable Zarr V3 specification
            # (https://github.com/zarr-developers/zarr-extensions/tree/main/data-types/struct),
            # so unlike the legacy "structured" alias it does not emit an unstable-spec warning.
            fields_v3 = [
                {"name": f_name, "data_type": f_dtype.to_json(zarr_format=zarr_format)}
                for f_name, f_dtype in self.fields
            ]
            return cast(
                "StructJSON_V3",
                {"name": self._zarr_v3_name, "configuration": {"fields": fields_v3}},
            )
        raise ValueError(f"zarr_format must be 2 or 3, got {zarr_format}")  # pragma: no cover

    def from_json_scalar(self, data: JSON, *, zarr_format: ZarrFormat) -> np.void:
        """
        Read a JSON-serializable value as a NumPy structured scalar.

        Parameters
        ----------
        data : JSON
            The JSON-serializable value. Can be either:
            - A dict mapping field names to values (primary format for V3)
            - A base64-encoded string (legacy format, for backward compatibility)
        zarr_format : ZarrFormat
            The zarr format version.

        Returns
        -------
        np.void
            The NumPy structured scalar.

        Raises
        ------
        TypeError
            If the input is not a dict or base64-encoded string.
        """
        if isinstance(data, dict):
            field_values = []
            for field_name, field_dtype in self.fields:
                if field_name in data:
                    field_values.append(
                        field_dtype.from_json_scalar(data[field_name], zarr_format=zarr_format)
                    )
                else:
                    field_values.append(field_dtype.default_scalar())
            return self._cast_scalar_unchecked(tuple(field_values))
        elif check_json_str(data):
            as_bytes = bytes_from_json(data, zarr_format=zarr_format)
            return self._scalar_bytes_to_void(as_bytes, zarr_format)
        raise TypeError(f"Invalid type: {data}. Expected a dict or base64-encoded string.")

    def to_json_scalar(self, data: object, *, zarr_format: ZarrFormat) -> str | dict[str, JSON]:
        """
        Convert a scalar to a JSON-serializable representation.

        Parameters
        ----------
        data : object
            The scalar to convert.
        zarr_format : ZarrFormat
            The zarr format version.

        Returns
        -------
        str | dict[str, JSON]
            For V2: A base64-encoded string of the bytes that make up the scalar.
            For V3: A dict mapping field names to their JSON-serialized values.
        """
        scalar = self.cast_scalar(data)
        if zarr_format == 2:
            return bytes_to_json(self._void_to_scalar_bytes(scalar, zarr_format), zarr_format)
        result: dict[str, JSON] = {}
        for field_name, field_dtype in self.fields:
            result[field_name] = field_dtype.to_json_scalar(
                scalar[field_name], zarr_format=zarr_format
            )
        return result
