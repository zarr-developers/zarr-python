"""The types of the v3 extensions, one module per kind of extension.

Every module in this package holds types only and imports no definition. A definition of
any kind can therefore import the types of any other at run time. The extension's own
submodule re-exports each name, and the name is public there.
"""
