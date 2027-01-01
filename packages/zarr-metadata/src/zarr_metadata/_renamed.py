"""Access to renamed contexts by their old names, with a `DeprecationWarning`."""

import warnings
from collections.abc import Mapping


def renamed_context(module: str, name: str, renames: Mapping[str, tuple[str, object]]) -> object:
    """Return the context an old name refers to and emit a `DeprecationWarning`.

    A module that exported the old names calls this from its `__getattr__`. An import of
    an old name then keeps working.

    Parameters
    ----------
    module : str
        The name of the calling module, used in the `AttributeError` message.
    name : str
        The attribute name looked up on the module.
    renames : Mapping of str to tuple of (str, object)
        Each old name, mapped to the current name of the context and the context.

    Returns
    -------
    object
        The context that `name` refers to.

    Raises
    ------
    AttributeError
        If `name` is not an old name in `renames`.
    """
    if name not in renames:
        raise AttributeError(f"module {module!r} has no attribute {name!r}")
    new, context = renames[name]
    warnings.warn(
        f"`{name}` is deprecated and will be removed; use `{new}`, the same context",
        DeprecationWarning,
        stacklevel=3,
    )
    return context


__all__ = ["renamed_context"]
