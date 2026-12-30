"""JSON Schema output for a TypedDict, one Zarr v3 declaration, or a v3 `zarr.json`.

Each function writes JSON Schema draft 2020-12. Use the output in a validator written
in another language, or in an editor that checks a document while it is written.
Only v3 has functions for a declaration and for a whole document.

A schema describes each member on its own. Apart from the shape of a fill value, it
does not contain the cross-member rules: the rules that relate members to each
other. A document that a schema accepts may still have a problem.

`json_schema(typed_dict)` writes the schema of a TypedDict. The schema accepts the
JSON values that `zarr_metadata.typed_json.check` finds no problems with. A TypedDict
becomes an object with its members, closed or open as the TypedDict declares. A bound
becomes the matching JSON Schema keyword: `Interval(ge=0, le=9)` becomes `minimum`
and `maximum`. Each TypedDict or type alias is written once in `$defs`, under its
name. The schema and `check` differ in two ways:

- `check` accepts a float that is NaN or an infinity in a member typed `JSONValue` or
  `float`, unless a bound excludes it. Such a float is not JSON. A strict JSON parser
  rejects a document that holds one before any schema is applied.
- JSON Schema accepts a number with no fractional part, such as `1.0`, as an integer.
  `check` requires `1`.

`declaration_json_schema_v3(kind, context=...)` writes one declaration read as `kind`
in `context`. The schema accepts a declaration that a definition in `context` reads.
It also accepts a name that no definition claims, with any configuration.

`node_metadata_json_schema_v3(context=...)` writes a whole v3 `zarr.json`, array or
group, read in `context`. The default context is `CORE_AND_EXTENSIONS_CONTEXT`.
The schema writes each declaration as `context` reads it:

- For each definition, it accepts the definition's name with its configuration as
  the TypedDict declares it, bounds included. A `must_understand` of `true` is
  accepted. For a codec or a storage transformer, `false` is accepted too. The bare
  name is accepted when the definition needs no configuration.
- It accepts a name that nothing in `context` claims, with any configuration.
- A nested declaration is written in the same context.
- A member that accepts only codecs of static size accepts only those.
- The fill value must match the fill value schema of its data type.

Each configuration TypedDict and each declaration alias is written once in `$defs`,
under its name. The schema accepts every declaration that `resolve` reads without a
problem, in its JSON form: arrays are lists, the form a JSON parser returns. The
cross-member rules are not in the schema.

Examples
--------
```python
from zarr_metadata.json_schema import json_schema

json_schema(GzipCodecConfiguration)
# {'$schema': 'https://json-schema.org/draft/2020-12/schema',
#  'type': 'object',
#  'properties': {'level': {'type': 'integer', 'minimum': 0, 'maximum': 9}},
#  'required': ['level'], 'additionalProperties': False}
```
"""

from zarr_metadata._typed_json import JSONSchema, json_schema
from zarr_metadata.v3._json_schema import declaration_json_schema_v3, node_metadata_json_schema_v3

__all__ = [
    "JSONSchema",
    "declaration_json_schema_v3",
    "json_schema",
    "node_metadata_json_schema_v3",
]
