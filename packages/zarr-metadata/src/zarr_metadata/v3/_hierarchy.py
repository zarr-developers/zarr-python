"""The names and paths of the nodes of a Zarr v3 hierarchy, and the tree they form.

`NodeName` and `NodePath` enforce the spec's rules, including the reservation of
`zarr.json`. `hierarchy_problems` takes the node type of each node, keyed by path. It
checks each path against the v3 rules, and then checks that the nodes form a valid tree
with the shared `tree_problems`.

Each validator here reports at most one problem per value, with the reasons in its
message. This keeps the size of the report proportional to the size of the input. A path
with a thousand invalid names is one problem. Its message describes the first invalid
name and counts the others.

This module is private. Consumers import `NodeName` and `NodePath` from
`zarr_metadata.v3`, and the validators from `zarr_metadata.model`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NewType, TypeGuard

from zarr_metadata._hierarchy import tree_problems
from zarr_metadata._json import MetadataValidationError, ValidationProblem, said, shown, with_input

if TYPE_CHECKING:
    from collections.abc import Mapping

    from zarr_metadata._hierarchy import NodeType

NodeName = NewType("NodeName", str)
"""The name of a node in a Zarr v3 hierarchy.

The root's name is `""`. Any other name is not empty, contains no `/`, is not made only
of periods (such as `.` or `..`), does not start with the reserved `__`, and is not
`zarr.json`. Names are case-sensitive: `foo` and `FOO` are two different names
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L818-L837).
"""

NodePath = NewType("NodePath", str)
"""The path of a node in a Zarr v3 hierarchy.

The root's path is `/`. Any other node's path is its parent's path, followed by `/`
(unless the parent is the root), followed by its name. A path therefore starts with `/`,
does not end with `/`, and has a node name between each pair of `/`
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L211-L229).
"""


def name_faults(name: str) -> list[str]:
    """Return the reasons a string is not a node name.

    Parameters
    ----------
    name : str
        The string to check.

    Returns
    -------
    list of str
        One message per reason. Empty for a valid node name. The empty string has no
        faults here, because it is the root's name.
    """
    faults: list[str] = []
    if "/" in name:
        faults.append('holds "/"')
    if name != "" and set(name) == {"."}:
        faults.append("is periods alone")
    if name.startswith("__"):
        faults.append('starts with the reserved "__"')
    if name == "zarr.json":
        faults.append('is the reserved "zarr.json"')
    return faults


def names_faults(names: list[str]) -> list[str]:
    """Return the reasons the names of a path are not all node names below the root.

    Parameters
    ----------
    names : list of str
        The names between the `/` characters of a path.

    Returns
    -------
    list of str
        Empty when every name is valid. Otherwise one message that describes the first
        invalid name and, when there are more, one message that counts the others. An
        empty name is invalid below the root.
    """
    faulty = [name for name in names if name == "" or len(name_faults(name)) != 0]
    if len(faulty) == 0:
        return []
    first = faulty[0]
    faults = (
        ['holds an empty name between two "/"']
        if first == ""
        else [f"holds {shown(first)}, a name that {said(name_faults(first))}"]
    )
    if len(faulty) > 1:
        more = len(faulty) - 1
        faults.append(
            f"holds {more} more name{'s' if more != 1 else ''} that {'are' if more != 1 else 'is'} not a node name"
        )
    return faults


def path_faults(path: str) -> list[str]:
    """Return the reasons a string is not a node path.

    Parameters
    ----------
    path : str
        The string to check.

    Returns
    -------
    list of str
        One message per reason. Empty for a valid node path, including the root's `/`. A
        path that does not start with `/` gets that reason alone. Otherwise the reasons
        are a trailing `/`, and those `names_faults` returns for the names.
    """
    if path == "/":
        return []
    if not path.startswith("/"):
        return ['does not start with "/"']
    faults: list[str] = []
    names = path[1:].split("/")
    if path.endswith("/"):
        faults.append('ends with "/"')
        names = names[:-1]
    return [*faults, *names_faults(names)]


def hierarchy_problems(nodes: Mapping[str, NodeType | None]) -> tuple[ValidationProblem, ...]:
    """Return the reasons a set of nodes is not a Zarr v3 hierarchy.

    "A Zarr hierarchy is a tree structure, where each node in the tree is either a group
    or an array. Group nodes may have children but array nodes may not"
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L177-L181).
    Each path must therefore be a node path. Each node except the root must have its
    parent in `nodes`, and that parent must be a group. A mapping contains each path
    only once, and no two siblings can share a name.

    Parameters
    ----------
    nodes : Mapping of str to NodeType or None
        The node type of each node, keyed by path. A node whose type is unknown (None)
        is treated as a group. The cause of the unknown type is a separate problem,
        reported at that node's location.

    Returns
    -------
    tuple of ValidationProblem
        One problem per affected node, at that node's path. A path that is not a node
        path is an `invalid_value`, and the node takes no part in the tree. A node below
        an array is an `invalid_value`. If groups are missing above a node, the nearest
        missing group is reported once as a `missing_key` at that group's path. The
        message says how many more groups are missing above it, including the root.
    """
    problems: list[ValidationProblem] = []
    well_formed: list[str] = []
    for path in nodes:
        faults = path_faults(path)
        if len(faults) == 0:
            well_formed.append(path)
        else:
            message = f"expected a node path, got {shown(path)}, which {said(faults)}"
            problems.append(ValidationProblem((path,), message, "invalid_value"))
    problems.extend(tree_problems({path: nodes[path] for path in well_formed}))
    return tuple(problems)


def _string_problems(value: object, what: str) -> tuple[ValidationProblem, ...]:
    return (ValidationProblem((), f"expected {what}, got {shown(value)}", "invalid_type"),)


def validate_node_name_v3(value: object) -> tuple[ValidationProblem, ...]:
    """Return the problem with using `value` as a v3 node name.

    Parameters
    ----------
    value : object
        The value to check.

    Returns
    -------
    tuple of ValidationProblem
        Empty for a node name. One `invalid_type` problem if `value` is not a string.
        Otherwise one `invalid_value` problem whose message gives every reason.
    """
    if not isinstance(value, str):
        return with_input(_string_problems(value, "a node name"), value)
    faults = name_faults(value)
    if len(faults) == 0:
        return ()
    message = f"expected a node name, got {shown(value)}, which {said(faults)}"
    return with_input((ValidationProblem((), message, "invalid_value"),), value)


def is_node_name_v3(value: object) -> TypeGuard[NodeName]:
    """Return whether `value` is a v3 node name.

    Parameters
    ----------
    value : object
        The value to check.

    Returns
    -------
    bool
        True when `validate_node_name_v3` finds no problem.
    """
    return len(validate_node_name_v3(value)) == 0


def parse_node_name_v3(value: object) -> NodeName:
    """Return `value` as a `NodeName`.

    Parameters
    ----------
    value : object
        The value to check.

    Returns
    -------
    NodeName
        `value`, unchanged.

    Raises
    ------
    MetadataValidationError
        If `value` is not a v3 node name. It holds the problem `validate_node_name_v3`
        returns.
    """
    if not is_node_name_v3(value):
        raise MetadataValidationError(validate_node_name_v3(value))
    return value


def validate_node_path_v3(value: object) -> tuple[ValidationProblem, ...]:
    """Return the problem with using `value` as a v3 node path.

    Parameters
    ----------
    value : object
        The value to check.

    Returns
    -------
    tuple of ValidationProblem
        Empty for a node path. One `invalid_type` problem if `value` is not a string.
        Otherwise one `invalid_value` problem. For a path that does not start with `/`,
        its message gives that reason alone. For any other path, it names a trailing
        `/`, describes the first invalid name, and counts the other invalid names.
    """
    if not isinstance(value, str):
        return with_input(_string_problems(value, "a node path"), value)
    faults = path_faults(value)
    if len(faults) == 0:
        return ()
    message = f"expected a node path, got {shown(value)}, which {said(faults)}"
    return with_input((ValidationProblem((), message, "invalid_value"),), value)


def is_node_path_v3(value: object) -> TypeGuard[NodePath]:
    """Return whether `value` is a v3 node path.

    Parameters
    ----------
    value : object
        The value to check.

    Returns
    -------
    bool
        True when `validate_node_path_v3` finds no problem.
    """
    return len(validate_node_path_v3(value)) == 0


def parse_node_path_v3(value: object) -> NodePath:
    """Return `value` as a `NodePath`.

    Parameters
    ----------
    value : object
        The value to check.

    Returns
    -------
    NodePath
        `value`, unchanged.

    Raises
    ------
    MetadataValidationError
        If `value` is not a v3 node path. It holds the problem `validate_node_path_v3`
        returns.
    """
    if not is_node_path_v3(value):
        raise MetadataValidationError(validate_node_path_v3(value))
    return value


__all__ = [
    "NodeName",
    "NodePath",
    "hierarchy_problems",
    "is_node_name_v3",
    "is_node_path_v3",
    "name_faults",
    "names_faults",
    "parse_node_name_v3",
    "parse_node_path_v3",
    "path_faults",
    "validate_node_name_v3",
    "validate_node_path_v3",
]
