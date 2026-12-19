"""In-memory models for Zarr metadata documents.

A model holds a metadata document (as written, then refined) and the
scope the document was read in. Everything a model returns is read-only
or a copy.

Every document type has a reader: `read_array_metadata_v3`,
`read_group_metadata_v3`, `read_consolidated_metadata_v3`,
`read_array_metadata_v2`, `read_group_metadata_v2` and
`read_consolidated_metadata_v2`. A reader checks a document's JSON
structure. It also reads each declaration (in a v3 document the
extension points: codecs, chunk grids, data types, ...; in a v2 document
the `dtype`, `compressor` and `filters`) through the definition that
claims its name in a scope. The scope is `CORE_AND_EXTENSIONS_CONTEXT`
for v3 and `CORE_V2_CONTEXT` for v2 unless a `context` is passed. An
array reader checks the fill value against the data type the document
names, and the chunk grid (in v2, the `chunks`) against the shape. A v3
reader also checks the codecs as a
pipeline, each codec against the chunk it receives. A v3 reader compares
the members of an array this way only once each has its type, so fixing
a problem can show another. Each reader does one
read and returns a reading: what it read, every problem it found in `problems`
(a tuple of `ValidationProblem`, each with a machine-readable `kind`),
and the model in `metadata` when there are no problems. A reader is the
form of the model's constructor that returns problems as values instead
of raising them. A node of either type is read by
`read_node_metadata_v3`, from a `zarr.json` and its `node_type`, or by
`read_node_metadata_v2`, from the node's decoded `.zarray` or `.zgroup`
and `.zattrs`, which can come from a store or from a `.zmetadata`. To
read a store that another writer made with a known writer bug, use
`read_repaired_node_metadata_v3` or `read_repaired_node_metadata_v2`.
They undo each bug with `repair_node_metadata_v3` or
`repair_node_metadata_v2` before the strict read, and report what they
changed. A reader accepts a declaration that nothing in its scope claims
(an unknown codec, or an unknown top-level member), and a model lists each
one a reader must understand in `unclaimed_declarations`. To also report
each one as a problem, so that a reading has no problems exactly when a
reader can open the node, use `read_openable_node_metadata_v3`.
`zarr_metadata.json_schema` writes a JSON Schema of what the v3
readers read, except for the rules. One declaration on its own is read with
`zarr_metadata.definition.resolve`.

The model constructors `from_json` and `from_key_value` raise
`MetadataValidationError` for every ingestion failure, including missing
store keys and undecodable bytes. The v3 constructors take the same
`context`. A v3 model is its document plus the scope it was read in.
`ZarrV3ArrayMetadata(document, context=None)` reads the document in the
scope and raises `MetadataValidationError` with every problem, so an
invalid model is never built. `to_json` returns the document as written.
`replace` reads new members in the model's own scope. `with_context` and
`refined_in` read the document in another scope. `canonicalize` returns
the model with its document in its simplest equivalent spelling, the one
that every equal model gives, apart from the order of the members of an
object. `to_key_value` writes
the model as it is, with a `JSONWriter`, or a mapping of its settings, deciding how
the bytes are spelled (indentation, key order, ASCII escaping, trailing
newline) and whether a float that is NaN or an infinity is written; the
default is that of `json.dumps`. A v3 group reads its
`consolidated_metadata` as an envelope and does not read the documents
it lists, because consolidated
metadata is a convention of the reference implementation, not core
metadata. `ZarrV3ConsolidatedMetadata` and
`read_consolidated_metadata_v3` read those documents. The model also
accepts node models as entries: an entry is accepted when its claims
refine into the model's scope, and refused with a problem at its path
otherwise. Every reader takes `context=None` for the default scope.
"""

from zarr_metadata._sentinel import UNSET
from zarr_metadata.model._array_v2 import (
    ZarrV2ArrayMetadata,
    ZarrV2ArrayMetadataReading,
    ZarrV2ArrayMetadataUpdate,
    read_array_metadata_v2,
)
from zarr_metadata.model._array_v3 import (
    ZarrV3ArrayMetadata,
    ZarrV3ArrayMetadataReading,
    ZarrV3ArrayMetadataUpdate,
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
