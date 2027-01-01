# Pydantic

`zarr_metadata.pydantic` is an optional integration.

- It requires Pydantic 2.13 or newer.
- The core package does not depend on Pydantic.

Each exported name that ends in `Field` is a Pydantic field type over one
of the models. A raw document given to the field goes through the same
strict reader as `from_json`. The value of the field is an instance of the
model class itself.

```python test="true" session="pydantic"
import json
from pydantic import BaseModel, TypeAdapter
import zarr_metadata.pydantic as zmp

with open("zarr.json", "rb") as f:
    raw = json.load(f)

adapter: TypeAdapter[zmp.ZarrV3ArrayMetadataField] = TypeAdapter(zmp.ZarrV3ArrayMetadataField)
metadata = adapter.validate_python(raw)
encoded = metadata.to_key_value()["zarr.json"]


class ArrayManifest(BaseModel):
    path: str
    metadata: zmp.ZarrV3ArrayMetadataField


manifest = ArrayManifest.model_validate({"path": "a/b", "metadata": raw})
```

A static type checker sees `manifest.metadata` as a
`zarr_metadata.model.ZarrV3ArrayMetadata`.

A failed read raises a Pydantic `ValidationError`. It has one line error
per problem, in the format Pydantic uses for its own errors.

## Choosing the context

A field type reads its document in the context given by Pydantic's
validation context:

- If the validation context is a `Context`, every field type of that
  format reads in it. A field type of the other format raises `TypeError`.
  A model with fields of both formats needs a mapping.
- If it is a mapping:
    - the v3 field types read in the value under its
      `"zarr_metadata_context"` key,
    - the v2 field types read in the value under its
      `"zarr_metadata_context_v2"` key.
- If no context is given for a format, its field types read in that
  format's default: `CORE_AND_EXTENSIONS_CONTEXT` or `CORE_V2_CONTEXT`.

To pin a field to one context, annotate it with `InContext`. A field
annotated `Annotated[ZarrV3ArrayMetadata, zmp.InContext(CONTEXT)]` is read in
`CONTEXT`, regardless of the validation context. A model instance given to
it is moved to `CONTEXT` with `refined_in`. The instance is refused, with a
`ValidationError`, when `CONTEXT` has no definition, or a different one,
for a name the instance's context claims in the document.

## A bare `TypeAdapter` is not a validator

A `TypeAdapter` over one of the public `TypedDict`s is a **coercive** shape
adapter. It is not a Zarr conformance validator. It accepts some documents
the strict reader refuses:

- It coerces values. Over `ZarrV3ArrayMetadataJSON`, a `shape` of `["100"]`
  becomes `(100,)`.
- It does not apply a definition's checks. A gzip `level` of 99 passes.
- Over `ZarrV2ZArrayJSON`, it drops a member the type does not declare.

When to use which:

- A bare `TypeAdapter` suits input built from Python objects, such as
  user-authored dicts.
- For JSON read from a store, use the field types above, or the readers
  directly.
