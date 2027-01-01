"""The normal form behind every model's key, `==`, `hash`, `canonicalize` and `refines`.

A model's normal form is its document in the simplest spelling that its context
reads as equivalent. Each model writes that document in one method,
`_canonical_document`. Nothing else in a model decides what its document means:

- The key is the text of the normal form with the claims the context made.
- `canonicalize` reads the normal form.
- `refines` reads the other model's document in this model's context and compares
  the two normal forms.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeVar

from zarr_metadata._json import MetadataValidationError, json_text

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from zarr_metadata._common import JSONValue
    from zarr_metadata.definition._claims import Claims

K = TypeVar("K", bound="Keyed")


def normal_key(claims: Claims, document: Mapping[str, JSONValue]) -> tuple[object, ...]:
    """Return the key of a document in its simplest equivalent spelling.

    Two documents mean the same thing when both of these hold:

    - A context reads the names they use with the same definitions.
    - They are one document in their simplest spelling.

    Parameters
    ----------
    claims : Claims
        The claims a context made for the names the document uses.
    document : Mapping of str to JSONValue
        The document in its simplest equivalent spelling.

    Returns
    -------
    tuple of object
        The claims and the document as JSON text (`json_text`). The text sorts the
        members of each object. The order a document writes them in is not compared.
    """
    return (frozenset(claims.items()), json_text(dict(document)))


class Keyed:
    """A model whose `==`, `hash`, `canonicalize` and `refines` use one normal form.

    Each model class writes its normal form in `_canonical_document` and names the
    claims its context made in `_claims`. The normal form, the claims and the key
    are computed on first use and cached.

    Two models are equal when they have the same class and equal keys. An object of
    any other class is never equal to a model.
    """

    __slots__ = ("_claimed", "_key", "_normal")

    _claimed: Claims
    _key: tuple[object, ...]
    _normal: Mapping[str, JSONValue]

    def _canonical_document(self) -> Mapping[str, JSONValue]:
        """Return this model's document in its simplest equivalent spelling.

        Each model class overrides this method.
        """
        raise NotImplementedError

    def _claims(self) -> Claims:
        """Return the claims the context made for each name the document uses.

        Each model class overrides this method.
        """
        raise NotImplementedError

    @property
    def _normal_form(self) -> Mapping[str, JSONValue]:
        """The normal form, computed on first access and cached."""
        try:
            return self._normal
        except AttributeError:
            normal = self._canonical_document()
            self._normal = normal
            return normal

    @property
    def _model_claims(self) -> Claims:
        """The claims, computed on first access and cached."""
        try:
            return self._claimed
        except AttributeError:
            claims = self._claims()
            self._claimed = claims
            return claims

    def _key_of(self) -> tuple[object, ...]:
        """Return the key that `==` and `hash` compare, computed by `normal_key`."""
        return normal_key(self._model_claims, self._normal_form)

    @property
    def _model_key(self) -> tuple[object, ...]:
        """The key, computed on first access and cached."""
        try:
            return self._key
        except AttributeError:
            key = self._key_of()
            self._key = key
            return key

    def _carried_to(self, moved: K) -> K:
        """Copy what this model has cached to `moved`.

        Parameters
        ----------
        moved : Keyed
            This document with this reading, in a context that reads every claim
            identically. It has this model's normal form, claims and key.

        Returns
        -------
        Keyed
            `moved`, holding each of the three that this model has cached.
        """
        for slot in Keyed.__slots__:
            if hasattr(self, slot):
                setattr(moved, slot, getattr(self, slot))
        return moved

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        return self._model_key == other._model_key

    def __hash__(self) -> int:
        return hash(self._model_key)

    def _refines(self, other: object, read_here: Callable[[], object]) -> bool:
        """Return whether this model holds everything `other` holds.

        A model refines another when both hold:

        - Its context read every name the other context read, with the same
          definition.
        - The other model's document, read in this model's context, is this model.

        One reader therefore decides what both documents mean, with everything this
        context knows: the chunk each codec receives, the data type that spells the
        fill value, and the definitions of the names the other context left
        unclaimed.

        Parameters
        ----------
        other : object
            The model to compare with.
        read_here : callable
            Returns the model of `other`'s document read in this model's context.
            Raises `MetadataValidationError` when the document has a problem in this
            context.

        Returns
        -------
        bool
            False when `other` is of another class, when this model lacks a claim
            `other` holds, or when `other`'s document has a problem in this context.
        """
        if type(other) is not type(self):
            return False
        mine = self._model_claims
        for key, definition in other._model_claims.items():
            if definition is not None and mine.get(key) != definition:
                return False
        try:
            again = read_here()
        except MetadataValidationError:
            return False
        return again == self
