# JSON Schema

`zarr_metadata.json_schema` writes the JSON shape that the readers check,
as JSON Schema (draft 2020-12). Use it in two ways:

- in an editor that checks a `zarr.json` while you write it,
- with a validator in another language.

The module has three functions:

- `node_metadata_json_schema_v3(*, context=...)` writes the schema of a
  whole v3 `zarr.json`, array or group.
- `declaration_json_schema_v3(kind, *, context=...)` writes the schema of
  one declaration read as `kind`.
- `json_schema(typed_dict)` writes the schema of a `TypedDict` that
  describes JSON, such as `ZarrV3ArrayMetadataJSON` or a codec's
  configuration. The schema describes what `check` from
  `zarr_metadata.typed_json` accepts.

The default context is `CORE_AND_EXTENSIONS_CONTEXT`. The schema describes
each extension point as its context reads it:

- A claimed configuration follows its definition's TypedDict, including
  bounds.
- A name that nothing in the context claims may have any configuration.
- The fill value must have the JSON shape of the data type the document
  names, when the context claims that data type. For `int8`, that is an
  integer in [-128, 127].

## Limits

- A schema describes the JSON shape of each member. Apart from the shape
  of the fill value, it does not describe the rules that relate members
  to each other, or the checks a shape cannot express. So the schema
  accepts some documents the readers refuse. For example, it accepts a
  `float64` array with a `fill_value` of `"hello"`.
- The schema accepts every JSON document the readers accept.
- A schema validator reads JSON as a parser produces it, with arrays as
  lists. A model's `to_json` returns tuples, and the `jsonschema` package
  does not accept a tuple as an array.

```python test="true" session="json-schema"
import json
from zarr_metadata.json_schema import node_metadata_json_schema_v3

with open("zarr.schema.json", "w") as f:
    json.dump(node_metadata_json_schema_v3(), f, indent=2)
```
