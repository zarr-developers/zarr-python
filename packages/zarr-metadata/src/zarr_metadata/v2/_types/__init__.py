"""The types of the v2 codecs and data types, one module per kind.

Every module in this package holds types only and imports no definition. A
definition of any kind can therefore import the types of any other at run time.
Each name is public in the submodule of `zarr_metadata.v2.codec` or
`zarr_metadata.v2.data_type` that re-exports it.
"""
