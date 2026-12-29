"""The `UNSET` sentinel, the package's marker for "no value".

`None` in a model always corresponds to a JSON `null` in the document. Examples are a
v2 `compressor` or `filters` value and an unnamed dimension inside `dimension_names`.
`UNSET` in a model always means the document member is absent. The two are never
interchangeable. A problem's `input` is `UNSET` where nothing was found at the
problem's `loc` or the value there is not JSON, and `None` where a `null` was. A
function that can return JSON `null` returns `UNSET` when it has nothing to return.
Its docstring says what `UNSET` means there.

Check with identity: `if model.dimension_names is UNSET: ...`.

Pickling and copying work by reference. `pickle.loads(pickle.dumps(UNSET)) is UNSET`
holds across process boundaries. Models holding `UNSET` pickle and deep-copy freely.
This needs `typing_extensions>=4.16`, the first release that pickles a sentinel, by
looking up its name on its defining module.

`UNSET` is a PEP 661 sentinel. Pyright and mypy accept it in type expressions and
narrow on `is UNSET` and `is not UNSET`.
"""

from __future__ import annotations

from typing_extensions import Sentinel

UNSET = Sentinel("UNSET")
"""The package's "no value" marker, distinct from `None`, which is JSON `null`.

In a model it means the document member is absent. A function that can return JSON
`null` returns it when it has nothing to return. It is a PEP 661 sentinel, usable
directly in type expressions such as `tuple[str, ...] | UNSET`. Test with `is UNSET`.
"""
