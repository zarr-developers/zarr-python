# Working with attributes

Zarr arrays and groups support custom key/value attributes, which can be useful for
storing application-specific metadata. For example:

```python exec="true" session="attributes" source="above" result="ansi"
import zarr
root = zarr.create_group(store="memory://attributes-demo")
root.attrs['foo'] = 'bar'
z = root.create_array(name='zzz', shape=(10000, 10000), dtype='int32')
z.attrs['baz'] = 42
z.attrs['qux'] = [1, 4, 7, 12]
print(sorted(root.attrs))
```

```python exec="true" session="attributes" source="above" result="ansi"
print('foo' in root.attrs)
```

```python exec="true" session="attributes" source="above" result="ansi"
print(root.attrs['foo'])
```

```python exec="true" session="attributes" source="above" result="ansi"
print(sorted(z.attrs))
```

```python exec="true" session="attributes" source="above" result="ansi"
print(z.attrs['baz'])
```

```python exec="true" session="attributes" source="above" result="ansi"
print(z.attrs['qux'])
```

Attributes can be deleted with the `del` operator:

```python exec="true" session="attributes" source="above" result="ansi"
del z.attrs['baz']
print(sorted(z.attrs))
```

Note that each attribute assignment or deletion writes the node's metadata
document back to the store. To change several attributes in a single write,
use [`zarr.Array.update_attributes`][] (or [`zarr.Group.update_attributes`][]
for groups), which merges the given dict into the existing attributes and
returns the updated array or group:

```python exec="true" session="attributes" source="above" result="ansi"
z = z.update_attributes({'baz': 43, 'quux': True})
print(sorted(z.attrs))
```

Internally Zarr uses JSON to store array and group attributes, so attribute
values must be JSON serializable.

Editing a dictionary or list in place changes the value in memory without
writing it to the store. A later write to another attribute on the same array
or group can save that edit along with it.

To keep a nested edit isolated until you explicitly save it, make a deep
copy, edit the copy, and assign it back to the top-level key. In this
example, reopening the group confirms that the first channel name changed
from `red` to `blue`.

```python exec="true" session="attributes" source="above" result="ansi"
from copy import deepcopy

root.attrs['image'] = {
    'channels': ['red', 'green'],
}
image = deepcopy(root.attrs['image'])
image['channels'][0] = 'blue'
root.attrs['image'] = image

reopened = zarr.open_group(
    store=root.store, mode='r'
)
print(reopened.attrs['image']['channels'])
```

When copying a Zarr array with [`zarr.from_array`][], its attributes are
deep-copied by default so nested dictionaries and lists are independent of the
source. Deeply nested attributes can raise `RecursionError` during this copy,
even when the source array can be stored and reopened successfully. The threshold
depends on Python's recursion limit and the current call stack; it is not a fixed
Zarr nesting limit. Pass `attributes={}` if the copy should omit attributes, or
provide an explicit attribute dictionary to replace the inherited attributes.

When working with hierarchies that contain many arrays and groups, reading the
attributes of each node separately can be slow. See
[Consolidated metadata](consolidated_metadata.md) for a way to store the
metadata (including attributes) of all nodes in a hierarchy in a single
document.
