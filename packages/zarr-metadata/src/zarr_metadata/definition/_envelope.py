"""The envelope of a declaration.

An envelope is how a declaration of one kind is written in a document: where its name
and its configuration are, and how they are written back. A kind holds its envelope as
a value. `Envelope` is the interface. Each envelope is defined beside the kinds that
hold it.
"""

import dataclasses
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence

from zarr_metadata._common import JSONValue
from zarr_metadata._json import Problems, ValidationProblem, refine_json, said, shown
from zarr_metadata._sentinel import UNSET
from zarr_metadata._typed_json import Loc


class Envelope(ABC):
    """How a declaration of one kind is written in a document.

    A kind holds one envelope. Every reader and writer of a declaration asks the
    envelope of its kind where the name and the configuration are.
    """

    __slots__ = ()

    @abstractmethod
    def name_problem(self, name: str, at: Loc) -> ValidationProblem | None:
        """Return the problem at `at` with using `name` for a declaration, or None."""

    def filed_under(self, name: str) -> tuple[str | None, dict[str, JSONValue] | None]:
        """Return the name a definition is filed under and the configuration `name` encodes."""
        return name, None

    @abstractmethod
    def named_configuration(
        self, value: object
    ) -> tuple[str | None, Mapping[str, object] | None, Problems]:
        """Split `value`, a declaration as written, into its name, configuration and problems."""

    @abstractmethod
    def problems(self, value: object, loc: Loc = ()) -> Problems:
        """Return every reason `value` is not a valid envelope, located in the declaration."""

    def must_understand(self, json: JSONValue | UNSET) -> bool:
        """Return whether a reader must understand `json`, a declaration as written."""
        return True

    def waived(self, written: JSONValue) -> JSONValue:
        """Return `written` saying a reader may ignore it, or as it is if no declaration says so."""
        return written

    @abstractmethod
    def declaration_json(self, name: str, configuration: Mapping[str, JSONValue]) -> JSONValue:
        """Return a declaration in the shortest form every reader of the format accepts."""

    def unclaimed_json(
        self, json: JSONValue, name: str, configuration: Mapping[str, JSONValue]
    ) -> JSONValue:
        """Return an unclaimed declaration, written as `json`, as a document writes it."""
        return self.declaration_json(name, configuration)

    @abstractmethod
    def refined(
        self, data: object, loc: Loc, *, claimed: bool
    ) -> tuple[JSONValue | UNSET, Problems]:
        """Return `data` as JSON and why nothing can read it; `claimed`: a definition claims it."""

    def input_value(self, data: object) -> object:
        """Return the value that the location of the declaration `data` points to."""
        return data

    def not_json(self, data: object, loc: Loc) -> Problems:
        """Return every reason `data`, a declaration at `loc`, is not JSON."""
        return refine_json(data, loc)[1]

    @abstractmethod
    def unread(self, data: object, json: JSONValue | UNSET, loc: Loc) -> Problems:
        """Return the problems of a declaration no definition reads, leaving out its envelope's."""

    def undeclared_parts(self, family: str, name: str, keys: Sequence[str]) -> str:
        """Return the message for `name`, which encodes members that `family` does not declare."""
        return (
            f"expected a name that {family!r} reads, got {shown(name)}, which encodes "
            f"{said(keys)} that it does not declare"
        )

    @abstractmethod
    def in_configuration(self, loc: Loc, place: Loc) -> Loc:
        """Return where a document writes `place` of a configuration; `()` is the configuration."""

    @abstractmethod
    def name_loc(self, loc: Loc) -> Loc:
        """Return the location of the name of an object declaration at `loc`."""


def may_name(envelope: Envelope, name: str) -> bool:
    """Return whether a document may use `name` for a declaration written in `envelope`."""
    return envelope.name_problem(name, ()) is None


def placed_in_document(
    envelope: Envelope, loc: Loc, problems: Sequence[ValidationProblem], *, written: bool
) -> Problems:
    """Move `problems` from under a declaration's configuration to where a document writes them."""
    at = envelope.in_configuration(loc, ())
    # `written` says whether the document writes a configuration. A declaration that
    # writes none, in an envelope whose configuration has a location of its own (a v3
    # codec written as its name alone), has an empty configuration that the document
    # does not hold. A member found missing from it is reported as the configuration
    # itself, missing, and a problem with the configuration as a whole is located at
    # the declaration.
    absent = not written and at != loc
    placed: list[ValidationProblem] = []
    for found in problems:
        place = found.loc[len(at) :]
        if not absent:
            there = envelope.in_configuration(loc, place)
        else:
            there = loc if len(place) == 0 else at
        placed.append(dataclasses.replace(found, loc=there))
    return tuple(placed)


__all__ = ["Envelope", "may_name", "placed_in_document"]
