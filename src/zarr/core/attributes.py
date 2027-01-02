from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from typing import TYPE_CHECKING, cast

from zarr.core.common import JSON

if TYPE_CHECKING:
    from collections.abc import Iterator

    from zarr.core.group import AsyncGroup, Group
    from zarr.types import AnyArray, AnyAsyncArray


class Attributes(MutableMapping[str, JSON]):
    def __init__(self, obj: AnyArray | Group) -> None:
        # key=".zattrs", read_only=False, cache=True, synchronizer=None
        self._obj = obj

    def __getitem__(self, key: str) -> JSON:
        return cast("JSON", self._obj.metadata.attributes[key])

    def __setitem__(self, key: str, value: JSON) -> None:
        new_attrs = dict(self._obj.metadata.attributes)
        new_attrs[key] = value
        self._obj = self._obj.update_attributes(new_attrs)

    def __delitem__(self, key: str) -> None:
        new_attrs = dict(self._obj.metadata.attributes)
        del new_attrs[key]
        self.put(new_attrs)

    def __iter__(self) -> Iterator[str]:
        return iter(self._obj.metadata.attributes)

    def __len__(self) -> int:
        return len(self._obj.metadata.attributes)

    def put(self, d: dict[str, JSON]) -> None:
        """
        Overwrite all attributes with the values from `d`.

        Equivalent to the following pseudo-code, but performed atomically.

        ```python
        attrs = {"a": 1, "b": 2}
        attrs.clear()
        attrs.update({"a": "3", "c": 4})
        print(attrs)
        #> {'a': '3', 'c': 4}
        ```
        """
        self._obj.metadata.attributes.clear()
        self._obj = self._obj.update_attributes(d)

    def asdict(self) -> dict[str, JSON]:
        return dict(self._obj.metadata.attributes)


class AsyncAttributes(Mapping[str, JSON]):
    """Asynchronous attributes interface for ``AsyncArray`` and ``AsyncGroup``."""

    def __init__(self, obj: AnyAsyncArray | AsyncGroup) -> None:
        self._obj = obj

    def __getitem__(self, key: str) -> JSON:
        return cast("JSON", self._obj.metadata.attributes[key])

    def __iter__(self) -> Iterator[str]:
        return iter(self._obj.metadata.attributes)

    def __len__(self) -> int:
        return len(self._obj.metadata.attributes)

    def asdict(self) -> dict[str, JSON]:
        """Return a shallow copy of the attributes as a plain dictionary."""
        return dict(self._obj.metadata.attributes)

    async def getitem(self, key: str) -> JSON:
        """Asynchronously get an attribute value by key."""
        return self[key]

    async def setitem(self, key: str, value: JSON) -> None:
        """Asynchronously set an attribute key to ``value``."""
        new_attrs = dict(self._obj.metadata.attributes)
        new_attrs[key] = value
        self._obj = await self._obj.update_attributes(new_attrs)

    async def delitem(self, key: str) -> None:
        """Asynchronously delete an attribute by key."""
        new_attrs = dict(self._obj.metadata.attributes)
        del new_attrs[key]
        await self.put(new_attrs)

    async def put(self, d: dict[str, JSON]) -> None:
        """Overwrite all attributes with ``d``."""
        self._obj.metadata.attributes.clear()
        self._obj = await self._obj.update_attributes(d)
