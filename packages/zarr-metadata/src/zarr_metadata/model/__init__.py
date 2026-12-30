"""In-memory models of Zarr v2 and v3 metadata documents.

A model holds a metadata document and the context the document was read in. The
document is held as written, with each JSON array as a tuple. A model is built only
by reading, and an invalid model is never built. Everything a model returns is
read-only or a copy.

The node models are `ZarrV3ArrayMetadata`, `ZarrV3GroupMetadata`,
`ZarrV2ArrayMetadata` and `ZarrV2GroupMetadata`. `ZarrV3NodeMetadata` and
`ZarrV2NodeMetadata` are the array-or-group unions. `ZarrV3ConsolidatedMetadata` and
`ZarrV2ConsolidatedMetadata` model consolidated metadata.

Every reader, constructor and repair function takes an optional `context`. The
default is `CORE_AND_EXTENSIONS_CONTEXT` for v3 and `CORE_V2_CONTEXT` for v2. A
context of the other format raises `TypeError`.

**Read.** A reader does one read and returns a reading. A reading holds what was
read, every problem found in `problems` (a tuple of `ValidationProblem`, each with a
machine-readable `kind`), and the model in `metadata` when there are no problems. A
reader returns the problems that the model's constructor raises.

- `read_array_metadata_v3`, `read_group_metadata_v3`, `read_consolidated_metadata_v3`,
  `read_array_metadata_v2`, `read_group_metadata_v2` and
  `read_consolidated_metadata_v2` each read one type of document. Each returns the
  reading type named after its model, such as `ZarrV3ArrayMetadataReading`.
- `read_node_metadata_v3` reads a node of either type from a `zarr.json` and its
  `node_type`. `read_node_metadata_v2` reads one from the node's decoded `.zarray` or
  `.zgroup` and `.zattrs`, taken from a store or from a `.zmetadata`. Each returns a
  `ZarrV3NodeMetadataReading` or `ZarrV2NodeMetadataReading`. That is an array
  reading, a group reading, or a `ZarrV3UnknownNodeMetadataReading` or
  `ZarrV2UnknownNodeMetadataReading` when the input is neither an array nor a group.
- `read_openable_node_metadata_v3` reads as `read_node_metadata_v3` does. It also
  reports as a problem each unclaimed declaration that a reader must understand, and
  each unclaimed declaration at or inside an optional codec or storage transformer.
  The caller has to supply a definition for it or leave the optional declaration out,
  and can pass the revised document to the same function. There is no v2 counterpart.

A reader checks the JSON structure of a document. It reads each declaration through
the definition that claims its name in the context. In a v3 document the
declarations are at the extension points, such as codecs, chunk grids and data
types. In a v2 document they are the `dtype`, `compressor` and `filters`. An array
reader checks the fill value against the data type the document names. It checks the
chunk grid (in v2, the `chunks`) against the shape. A v3 reader also checks the
codecs as a pipeline, each codec against the chunk it receives. A reader compares
the members of an array only on a document that meets the conditions listed under
"Checks across the document" on the docs page "What the readers check". Fixing a
problem can therefore reveal another.

A reader accepts a declaration that nothing in its context claims, such as an unknown
codec or an unknown top-level member. A model lists each one that a reader must
understand in `unclaimed_declarations`.

**Build.** A model's constructor, such as `ZarrV3ArrayMetadata(document,
context=...)`, reads the document in the context. It raises `MetadataValidationError`
with every problem.

- `from_json` builds a model from a decoded document.
- `from_key_value` builds a model from a store's keys and bytes. It also raises
  `MetadataValidationError` for a missing store key and for bytes that are not JSON.
- `create_default` builds a node model from default members and overrides.
- `default_array_metadata_v3`, `default_group_metadata_v3`,
  `default_array_metadata_v2` and `default_group_metadata_v2` return the JSON document
  that `create_default` reads. The caller can change it before reading it.
- `node_metadata_from_json_v3`, `node_metadata_from_key_value_v3` and
  `node_metadata_from_key_value_v2` return the array or group model of a node. There
  is no `from_json` form for v2: a v2 document does not name its node type.
- `ZarrV3NodeMetadataInput` and `ZarrV3ConsolidatedMetadataInput` are the types that
  `ZarrV3ConsolidatedMetadata` accepts: a document, or a node model as an entry.

**Change.** Each method returns a new model.

- `replace` on a node model reads new members in the model's own context. It takes
  the members of the `Update` type named after the model, such as
  `ZarrV3ArrayMetadataUpdate`. `UNSET` marks a member as absent.
- `with_context` and `refined_in` read the document in another context.
- `canonicalize` returns the model with its document in its simplest equivalent
  spelling. Every equal model gives that spelling, apart from the order of the
  members of an object.

**Write.** `to_json` returns the document as written. `to_key_value` returns the
document as store keys and bytes. It takes a `JSONWriter`, or a mapping of its
settings (`JSONWriterSchema`). `JSONWriterLike` is either. The writer decides the
indentation, the key order, ASCII escaping, a trailing newline, and whether a float
that is NaN or an infinity is written. The defaults are those of `json.dumps`.

**Repair.** A store that another writer made with a known writer bug is read with
`read_repaired_node_metadata_v3`, `read_repaired_node_metadata_v2` or
`read_repaired_consolidated_metadata_v2`. Each undoes the bugs with
`repair_node_metadata_v3`, `repair_node_metadata_v2` or
`repair_consolidated_metadata_v2`, then reads strictly. Each returns a
`ZarrV3RepairedNodeMetadataReading`, `ZarrV2RepairedNodeMetadataReading` or
`ZarrV2RepairedConsolidatedMetadataReading`: the reading and the changes made, each
a `Repair` with a `RepairKind`. v3 has no separate repair for consolidated metadata:
`repair_node_metadata_v3` repairs each document that a group's
`consolidated_metadata` lists.

**Consolidated metadata.** A v3 group reads its `consolidated_metadata` as an
envelope and does not read the documents it lists. Consolidated metadata is a
convention of the reference implementation, not core metadata.
`ZarrV3ConsolidatedMetadata` and `read_consolidated_metadata_v3` read those
documents. The model also accepts node models as entries. An entry is accepted when
its claims refine into the model's context. Otherwise it is refused with a problem
at its path. `ZarrV2ConsolidatedMetadata` and `read_consolidated_metadata_v2` read a
v2 `.zmetadata`.

**Node names and paths.** `validate_node_name_v3` and `validate_node_path_v3` return
the problems with a v3 node name or path. `is_node_name_v3` and `is_node_path_v3`
return whether there are none. `parse_node_name_v3` and `parse_node_path_v3` return
the value or raise `MetadataValidationError`.

`zarr_metadata.json_schema` writes a JSON Schema of what the v3 readers read, except
for the rules that relate members to each other. One declaration on its own is read
with `zarr_metadata.definition.resolve`.
"""

from zarr_metadata._sentinel import UNSET
from zarr_metadata.model._array_v2 import (
    ZarrV2ArrayMetadata,
    ZarrV2ArrayMetadataReading,
    ZarrV2ArrayMetadataUpdate,
    default_array_metadata_v2,
    read_array_metadata_v2,
)
from zarr_metadata.model._array_v3 import (
    ZarrV3ArrayMetadata,
    ZarrV3ArrayMetadataReading,
    ZarrV3ArrayMetadataUpdate,
    default_array_metadata_v3,
    read_array_metadata_v3,
)
from zarr_metadata.model._group_v2 import (
    ZarrV2ConsolidatedMetadata,
    ZarrV2ConsolidatedMetadataReading,
    ZarrV2GroupMetadata,
    ZarrV2GroupMetadataReading,
    ZarrV2GroupMetadataUpdate,
    ZarrV2NodeMetadata,
    ZarrV2NodeMetadataReading,
    ZarrV2UnknownNodeMetadataReading,
    default_group_metadata_v2,
    node_metadata_from_key_value_v2,
    read_consolidated_metadata_v2,
    read_group_metadata_v2,
    read_node_metadata_v2,
)
from zarr_metadata.model._group_v3 import (
    ZarrV3ConsolidatedMetadata,
    ZarrV3ConsolidatedMetadataInput,
    ZarrV3ConsolidatedMetadataReading,
    ZarrV3GroupMetadata,
    ZarrV3GroupMetadataReading,
    ZarrV3GroupMetadataUpdate,
    ZarrV3NodeMetadata,
    ZarrV3NodeMetadataInput,
    ZarrV3NodeMetadataReading,
    ZarrV3UnknownNodeMetadataReading,
    default_group_metadata_v3,
    node_metadata_from_json_v3,
    node_metadata_from_key_value_v3,
    read_consolidated_metadata_v3,
    read_group_metadata_v3,
    read_node_metadata_v3,
    read_openable_node_metadata_v3,
)
from zarr_metadata.model._json_writer import JSONWriter, JSONWriterLike, JSONWriterSchema
from zarr_metadata.model._repair import (
    Repair,
    RepairKind,
    ZarrV2RepairedConsolidatedMetadataReading,
    ZarrV2RepairedNodeMetadataReading,
    ZarrV3RepairedNodeMetadataReading,
    read_repaired_consolidated_metadata_v2,
    read_repaired_node_metadata_v2,
    read_repaired_node_metadata_v3,
    repair_consolidated_metadata_v2,
    repair_node_metadata_v2,
    repair_node_metadata_v3,
)
from zarr_metadata.v3._hierarchy import (
    is_node_name_v3,
    is_node_path_v3,
    parse_node_name_v3,
    parse_node_path_v3,
    validate_node_name_v3,
    validate_node_path_v3,
)

__all__ = [
    "UNSET",
    "JSONWriter",
    "JSONWriterLike",
    "JSONWriterSchema",
    "Repair",
    "RepairKind",
    "ZarrV2ArrayMetadata",
    "ZarrV2ArrayMetadataReading",
    "ZarrV2ArrayMetadataUpdate",
    "ZarrV2ConsolidatedMetadata",
    "ZarrV2ConsolidatedMetadataReading",
    "ZarrV2GroupMetadata",
    "ZarrV2GroupMetadataReading",
    "ZarrV2GroupMetadataUpdate",
    "ZarrV2NodeMetadata",
    "ZarrV2NodeMetadataReading",
    "ZarrV2RepairedConsolidatedMetadataReading",
    "ZarrV2RepairedNodeMetadataReading",
    "ZarrV2UnknownNodeMetadataReading",
    "ZarrV3ArrayMetadata",
    "ZarrV3ArrayMetadataReading",
    "ZarrV3ArrayMetadataUpdate",
    "ZarrV3ConsolidatedMetadata",
    "ZarrV3ConsolidatedMetadataInput",
    "ZarrV3ConsolidatedMetadataReading",
    "ZarrV3GroupMetadata",
    "ZarrV3GroupMetadataReading",
    "ZarrV3GroupMetadataUpdate",
    "ZarrV3NodeMetadata",
    "ZarrV3NodeMetadataInput",
    "ZarrV3NodeMetadataReading",
    "ZarrV3RepairedNodeMetadataReading",
    "ZarrV3UnknownNodeMetadataReading",
    "default_array_metadata_v2",
    "default_array_metadata_v3",
    "default_group_metadata_v2",
    "default_group_metadata_v3",
    "is_node_name_v3",
    "is_node_path_v3",
    "node_metadata_from_json_v3",
    "node_metadata_from_key_value_v2",
    "node_metadata_from_key_value_v3",
    "parse_node_name_v3",
    "parse_node_path_v3",
    "read_array_metadata_v2",
    "read_array_metadata_v3",
    "read_consolidated_metadata_v2",
    "read_consolidated_metadata_v3",
    "read_group_metadata_v2",
    "read_group_metadata_v3",
    "read_node_metadata_v2",
    "read_node_metadata_v3",
    "read_openable_node_metadata_v3",
    "read_repaired_consolidated_metadata_v2",
    "read_repaired_node_metadata_v2",
    "read_repaired_node_metadata_v3",
    "repair_consolidated_metadata_v2",
    "repair_node_metadata_v2",
    "repair_node_metadata_v3",
    "validate_node_name_v3",
    "validate_node_path_v3",
]
