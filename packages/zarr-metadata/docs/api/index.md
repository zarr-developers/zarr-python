---
title: API reference
---

# API reference

The package is organized to mirror the structure of the Zarr specifications:

- [`zarr_metadata.json_schema`](json_schema.md) — JSON Schema output for
  a `TypedDict` that describes JSON, one v3 declaration, or a whole v3
  `zarr.json`
- [`zarr_metadata.model`](model.md) — document models (each one a
  document and the context it was read in), the readers that return
  problems instead of raising them, and the `UNSET` sentinel
- [`zarr_metadata.problems`](problems.md) — `ValidationProblem`,
  `ProblemKind`, `Problems` and `MetadataValidationError`, which every
  reader reports, and `shown`, which formats a value for a message
- [`zarr_metadata.pydantic`](pydantic.md) — optional Pydantic field types
  over the models
- [`zarr_metadata.typed_json`](typed_json.md) — `check`, which type-checks
  a JSON value against any of the package's document and configuration
  `TypedDict`s, read as the typing spec defines them, with every problem
  located
- [`zarr_metadata.v2`](v2.md) — `TypedDict` shapes for Zarr v2 documents
  (`.zarray`, `.zgroup`, `.zattrs`, `.zmetadata`), and
  `zarr_metadata.v2.definition`: the v2 kinds of metadata and the context
  `CORE_V2_CONTEXT`. One `dtype` or codec is read with
  `zarr_metadata.definition.resolve`. Each dtype family's
  definition is in `zarr_metadata.v2.data_type`, and each codec's in
  `zarr_metadata.v2.codec`
- [`zarr_metadata.v3`](v3/index.md) — `TypedDict` shapes for Zarr v3
  documents, with subpackages for [chunk grids](v3/chunk_grid.md),
  [chunk key encodings](v3/chunk_key_encoding.md), [codecs](v3/codec.md),
  and [data types](v3/data_type.md)
- [`zarr_metadata.definition`](definition.md) — what both formats share
  for reading a declaration: `Definition`, `resolve`, the three results of a
  reading (`AcceptedDeclaration`, `UnclaimedDeclaration`, `RefusedDeclaration`), and the
  context type `Context`. Its module docstring is the guide
- [`zarr_metadata.v3.definition`](v3/definition.md) — the seven v3 kinds
  of metadata (`CodecDefinition`, `DataTypeDefinition`, ...), the codec
  pipeline types, and the v3 contexts `CORE_CONTEXT`,
  `CORE_AND_EXTENSIONS_CONTEXT` and `ZARR_PYTHON_CONTEXT`

The document types, models, and spec vocabulary — including the store keys —
are re-exported at the top level, so
`from zarr_metadata import ZarrV3ArrayMetadataJSON` and
`from zarr_metadata.v3.array import ZarrV3ArrayMetadataJSON` are equivalent.
The model layer's readers are imported from
[`zarr_metadata.model`](model.md) directly, and the problem types every
reader reports from [`zarr_metadata.problems`](problems.md).

## Top-level names

Cross-cutting types are also exported from the top-level `zarr_metadata`
namespace. `JSONValue` is documented in
[`zarr_metadata.typed_json`](typed_json.md). `ZarrV3ExtensionName`,
`ZarrV3DeclarationJSON`, `ZarrV3NamedConfigJSON`,
`ZarrV3MandatoryDeclarationJSON` and `ZarrV3MandatoryNamedConfigJSON` are
documented in [`zarr_metadata.v3`](v3/index.md).

The package version is exported only from the top level:

::: zarr_metadata.__version__
