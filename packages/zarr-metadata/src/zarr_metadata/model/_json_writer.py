"""The `JSONWriter` settings that turn a document into the JSON bytes a store holds."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Final, cast, final

from typing_extensions import TypedDict


class JSONWriterSchema(TypedDict, total=False, closed=True):
    """The settings of a `JSONWriter` as a mapping from setting name to value.

    It is a `TypedDict` of settings, not a JSON Schema. Every setting is optional.
    A setting left out takes its default. `to_key_value` accepts this mapping
    wherever it accepts a `JSONWriter`. `model.to_key_value({"indent": 2})` writes
    what `model.to_key_value(JSONWriter(indent=2))` writes.
    """

    indent: int | str | None
    """The indentation of nested values.

    See `JSONWriter.indent`.
    """
    sort_keys: bool
    """Whether the members of every object are sorted.

    See `JSONWriter.sort_keys`.
    """
    ensure_ascii: bool
    """Whether non-ASCII characters are escaped.

    See `JSONWriter.ensure_ascii`.
    """
    allow_nan: bool
    """Whether a non-finite float is written as a token.

    See `JSONWriter.allow_nan`.
    """
    trailing_newline: bool
    """Whether the bytes end with a newline.

    See `JSONWriter.trailing_newline`.
    """


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class JSONWriter:
    """The settings that decide how a document is written as JSON bytes.

    `encode` does the writing. Every setting is keyword-only. The defaults are those
    of `json.dumps`:

    - Everything is on one line.
    - The members of an object are in document order.
    - Non-ASCII characters are escaped.
    - A float that is NaN or an infinity is written as a bare token.
    - There is no trailing newline.

    zarr-python indents its metadata by its `json_indent` setting, 2 unless configured
    otherwise. It writes what `JSONWriter(indent=2)` writes.

    The class is final. `encode` is the only way the models write JSON.

    Raises
    ------
    TypeError
        If `indent` is not an `int`, a `str` or `None`, or if another setting is not
        a `bool`. A `bool` is not accepted as `indent`.
    ValueError
        If `indent` is negative, or is a `str` that holds anything but spaces, tabs,
        line feeds and carriage returns.

    Notes
    -----
    The constructor refuses each setting that `json.dumps` would accept and that
    would change the bytes silently. `json.dumps` reads `True` as an indent of 1 and
    a negative indent as 0. It writes a `str` indent verbatim, and a `str` that is
    not whitespace would produce bytes no JSON reader parses.
    """

    indent: int | str | None = None
    """The indentation of nested values.

    `None`, the default, writes one line. An `int` nests by that many spaces. A `str`
    of JSON whitespace (spaces, tabs, line feeds and carriage returns) nests by that
    string.
    """
    sort_keys: bool = False
    """Whether the members of every object are written sorted by name.

    When off, they are written in document order. Defaults to False.
    """
    ensure_ascii: bool = True
    """Whether every non-ASCII character is escaped (`"\\u00b5"`).

    When off, the bytes are UTF-8 text. Defaults to True.
    """
    allow_nan: bool = True
    """Whether a float that is NaN or an infinity is written as a bare token.

    The tokens are `NaN`, `Infinity` and `-Infinity`. They are not JSON, and a
    strict JSON parser rejects text that holds one. When off, `encode` raises
    `ValueError` for a document that holds such a float. Defaults to True.
    """
    trailing_newline: bool = False
    """Whether the bytes end with `"\\n"`.

    A trailing newline suits stores whose documents are read by line-oriented tools.
    Defaults to False.
    """

    def __post_init__(self) -> None:
        indent = cast("object", self.indent)
        if isinstance(indent, bool) or not isinstance(indent, int | str | None):
            msg = f"indent must be an int, a str or None, got {type(indent).__name__}"
            raise TypeError(msg)
        if isinstance(indent, int) and indent < 0:
            msg = f"indent must not be negative, got {indent}"
            raise ValueError(msg)
        if isinstance(indent, str) and indent.strip(" \t\n\r") != "":
            msg = f"indent must hold only JSON whitespace, got {indent!r}"
            raise ValueError(msg)
        for name in ("sort_keys", "ensure_ascii", "allow_nan", "trailing_newline"):
            flag = cast("object", getattr(self, name))
            if not isinstance(flag, bool):
                msg = f"{name} must be a bool, got {type(flag).__name__}"
                raise TypeError(msg)

    @classmethod
    def from_dict(cls, data: JSONWriterLike) -> JSONWriter:
        """Return the writer that `data` describes.

        Parameters
        ----------
        data : JSONWriter or JSONWriterSchema
            A `JSONWriter`, returned as it is, or a mapping of its settings. A
            setting the mapping leaves out takes its default.

        Returns
        -------
        JSONWriter
            `data` itself, or a writer built from its settings.

        Raises
        ------
        TypeError
            If `data` is neither a `JSONWriter` nor a mapping, if a key of the
            mapping is not a setting, or if a value has a type its setting does not
            allow.
        ValueError
            If `indent` is negative or is a `str` that is not JSON whitespace.
        """
        if isinstance(data, JSONWriter):
            return data
        given = cast("object", data)
        if not isinstance(given, Mapping):
            msg = f"expected a JSONWriter or a mapping of its settings, got {type(given).__name__}"
            raise TypeError(msg)
        settings = cast("Mapping[object, object]", given)
        unknown = sorted(repr(key) for key in settings if key not in _SETTINGS)
        if unknown:
            msg = f"unknown JSONWriter setting(s) {', '.join(unknown)}; the settings are {', '.join(_SETTINGS)}"
            raise TypeError(msg)
        return cls(**cast("JSONWriterSchema", settings))

    def to_dict(self) -> JSONWriterSchema:
        """Return every setting of this writer by name.

        Returns
        -------
        JSONWriterSchema
            A mapping `settings` for which `JSONWriter.from_dict(settings) == self`.
        """
        return {
            "indent": self.indent,
            "sort_keys": self.sort_keys,
            "ensure_ascii": self.ensure_ascii,
            "allow_nan": self.allow_nan,
            "trailing_newline": self.trailing_newline,
        }

    def encode(self, value: object) -> bytes:
        """Write `value` as UTF-8 JSON bytes with this writer's settings.

        Parameters
        ----------
        value : object
            A document its reader accepted.

        Returns
        -------
        bytes
            The JSON text, encoded as UTF-8.

        Raises
        ------
        ValueError
            If `allow_nan` is off and `value` holds a float that is NaN or an
            infinity.

        Notes
        -----
        The separators are those of `json.dumps`: `", "` between items and `": "`
        after a member name. The item separator is `","` when `indent` is set.

        With `allow_nan` on, a float that is NaN or an infinity is written as the
        bare token `NaN`, `Infinity` or `-Infinity`.

        With `ensure_ascii` off, a lone surrogate is still written as an escape such
        as `"\\ud800"`. A reader accepts such a string from that escape, but UTF-8
        cannot encode it.
        """
        text = json.dumps(
            value,
            indent=self.indent,
            sort_keys=self.sort_keys,
            ensure_ascii=self.ensure_ascii,
            allow_nan=self.allow_nan,
            default=_json_default,
        )
        if self.trailing_newline:
            text += "\n"
        # `json.dumps` writes non-ASCII characters only inside strings, and the
        # only ones UTF-8 cannot encode are lone surrogates, so the replacement
        # writes each as the JSON escape `ensure_ascii` would have written.
        return text.encode("utf-8", "backslashreplace")


def _json_default(value: object) -> object:
    """Convert read-only mappings (such as `MappingProxyType` views) for `json.dumps`."""
    if isinstance(value, Mapping):
        return dict(cast("Mapping[object, object]", value))
    msg = f"Object of type {type(value).__name__} is not JSON serializable"
    raise TypeError(msg)


JSONWriterLike = JSONWriter | JSONWriterSchema
"""A `JSONWriter`, or a `JSONWriterSchema` mapping of the settings to change.

`to_key_value` accepts either as its writer.
"""

_SETTINGS: Final = tuple(each.name for each in fields(JSONWriter))
"""The name of each `JSONWriter` setting, in declaration order."""

DEFAULT_JSON_WRITER: Final = JSONWriter()
"""The writer `to_key_value` uses when given none.

It writes what `json.dumps` writes with its defaults.
"""


__all__ = ["DEFAULT_JSON_WRITER", "JSONWriter", "JSONWriterLike", "JSONWriterSchema"]
