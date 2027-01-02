"""Test errors"""

import pickle

import pytest

from zarr.errors import (
    ArrayNotFoundError,
    BaseZarrError,
    ContainsArrayAndGroupError,
    ContainsArrayError,
    ContainsGroupError,
    DataTypeValidationError,
    GroupNotFoundError,
    MetadataValidationError,
    NodeNotFoundError,
    NodeTypeValidationError,
    ZarrDeprecationWarning,
)


def test_group_not_found_error() -> None:
    """
    Test that calling GroupNotFoundError with multiple arguments returns a formatted string.
    This is deprecated behavior.
    """
    err = GroupNotFoundError("store", "path")
    assert str(err) == "No group found in store 'store' at path 'path'"


def test_array_not_found_error() -> None:
    """
    Test that calling ArrayNotFoundError with multiple arguments returns a formatted string.
    This is deprecated behavior.
    """
    err = ArrayNotFoundError("store", "path")
    assert str(err) == "No array found in store 'store' at path 'path'"


def test_metadata_validation_error() -> None:
    """
    Test that calling MetadataValidationError with multiple arguments returns a formatted string.
    This is deprecated behavior.
    """
    err = MetadataValidationError("a", "b", "c")
    assert str(err) == "Invalid value for 'a'. Expected 'b'. Got 'c'."


def test_contains_group_error() -> None:
    """
    Test that calling ContainsGroupError with multiple arguments returns a formatted string.
    This is deprecated behavior.
    """
    err = ContainsGroupError("store", "path")
    assert str(err) == "A group exists in store 'store' at path 'path'."


def test_contains_array_error() -> None:
    """
    Test that calling ContainsArrayError with multiple arguments returns a formatted string.
    This is deprecated behavior.
    """
    err = ContainsArrayError("store", "path")
    assert str(err) == "An array exists in store 'store' at path 'path'."


def test_contains_array_and_group_error() -> None:
    """
    Test that calling ContainsArrayAndGroupError with multiple arguments returns a formatted string.
    This is deprecated behavior.
    """
    err = ContainsArrayAndGroupError("store", "path")
    assert str(err) == (
        "Array and group metadata documents (.zarray and .zgroup) were both found in store 'store' "
        "at path 'path'. Only one of these files may be present in a given directory / prefix. "
        "Remove the .zarray file, or the .zgroup file, or both."
    )


def test_node_type_validation_error() -> None:
    """
    Test that calling NodeTypeValidationError with multiple arguments returns a formatted string.
    This is deprecated behavior.
    """
    err = NodeTypeValidationError("a", "b", "c")
    assert str(err) == "Invalid value for 'a'. Expected 'b'. Got 'c'."


@pytest.mark.parametrize(
    "module_name",
    [
        "zarr.core.dtype.common",
        "zarr.core.dtype",
        "zarr.dtype",
    ],
)
def test_data_type_validation_error_deprecated_import(module_name: str) -> None:
    import importlib

    module = importlib.import_module(module_name)

    with pytest.warns(ZarrDeprecationWarning, match=f"{module_name}"):
        cls = module.DataTypeValidationError

    assert cls is DataTypeValidationError


def test_node_not_found_error_is_key_error() -> None:
    """NodeNotFoundError subclasses should also be KeyError (issue 2821)."""
    for cls in (NodeNotFoundError, ArrayNotFoundError, GroupNotFoundError):
        assert issubclass(cls, KeyError)
        assert issubclass(cls, FileNotFoundError)
        assert issubclass(cls, BaseZarrError)

    err = GroupNotFoundError("store", "path")
    assert isinstance(err, KeyError)
    assert isinstance(err, FileNotFoundError)
    assert isinstance(err, BaseZarrError)
    assert isinstance(err, GroupNotFoundError)
    assert str(err) == "No group found in store 'store' at path 'path'"
    assert err.args == ("No group found in store 'store' at path 'path'",)

    array_err = ArrayNotFoundError("store", "path")
    assert isinstance(array_err, ArrayNotFoundError)
    assert str(array_err) == "No array found in store 'store' at path 'path'"

    single_message = "Unable to find group: memory://example/missing"
    single_err = GroupNotFoundError(single_message)
    assert str(single_err) == single_message
    assert single_err.args == (single_message,)

    for original in (err, array_err, single_err):
        restored = pickle.loads(pickle.dumps(original))
        assert type(restored) is type(original)
        assert restored.args == original.args
        assert str(restored) == str(original)
