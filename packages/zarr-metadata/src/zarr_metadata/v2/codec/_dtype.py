"""A rule for the dtype parameters of a v2 codec."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final

from zarr_metadata._json import ValidationProblem
from zarr_metadata.definition._definition import AcceptedDeclaration, canonicalize, resolve
from zarr_metadata.v2._context import ZarrV2Context
from zarr_metadata.v2._definition import ZarrV2DataTypeDefinition, parse_typestr
from zarr_metadata.v2.data_type import DATA_TYPES_V2
from zarr_metadata.v2.data_type._rules import time_rules
from zarr_metadata.v2.data_type.time import DATETIME64_DATA_TYPE_V2, TIMEDELTA64_DATA_TYPE_V2

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from zarr_metadata.definition._definition import Nested

_DTYPE_CONTEXT: Final = ZarrV2Context(
    data_types=[
        *(
            definition
            for definition in DATA_TYPES_V2
            if definition.name not in {DATETIME64_DATA_TYPE_V2.name, TIMEDELTA64_DATA_TYPE_V2.name}
        ),
        replace(DATETIME64_DATA_TYPE_V2, rules=time_rules("M", unit_required=False)),
        replace(TIMEDELTA64_DATA_TYPE_V2, rules=time_rules("m", unit_required=False)),
    ]
)
"""The context that a codec's dtype parameter is read in.

It holds the data types of `DATA_TYPES_V2`, the ones that zarr-python 2.x writes. The
context the array is read in does not change it, because numcodecs reads the parameter
with NumPy. A time type may omit its unit here, as in `<M8`. numcodecs writes
`np.dtype("M8").str` for a NumPy time type without a unit, and runs it. The v2 spec
requires the unit only of an array's dtype.
"""


@dataclass(frozen=True, slots=True)
class _DtypeParameter:
    """The rule that `dtype_parameter` returns.

    It is a dataclass and not a closure, to let a context that holds it be pickled.
    """

    keys: tuple[str, ...]
    float_only: bool

    def __call__(
        self, configuration: Mapping[str, object], nested: Nested
    ) -> Iterator[ValidationProblem]:
        for key in self.keys:
            written = configuration.get(key)
            if not isinstance(written, str):
                # Omitted, or null for an `astype` that numcodecs takes from `dtype`.
                continue
            resolved, problems = resolve(written, ZarrV2DataTypeDefinition, _DTYPE_CONTEXT, (key,))
            if len(problems) != 0:
                yield from problems
                continue
            if not isinstance(resolved, AcceptedDeclaration):
                yield ValidationProblem(
                    (key,),
                    f"expected a known NumPy dtype typestr, got {written!r}",
                    "invalid_value",
                )
                continue
            parsed = parse_typestr(written)
            if self.float_only and (parsed is None or parsed[0] != "f"):
                yield ValidationProblem(
                    (key,), f"expected a float typestr, '<f8', got {written!r}", "invalid_value"
                )


def dtype_parameter(*keys: str, float_only: bool = False) -> _DtypeParameter:
    """Return a rule that checks the dtype parameters of a codec.

    Each parameter that is present and not null must be a typestr that an array's dtype
    could be, by the rules of its family in `DATA_TYPES_V2`. `<f3` and `|f4` are
    refused. numcodecs writes `np.dtype(x).str` there, and a struct cannot be an element
    type. A time type may omit its unit, as in `<M8`, because numcodecs writes and runs
    it.

    The parameter is checked against the core v2 data types, not against the context the
    array is read in. A context that widens a family, such as one that reads `<f16`,
    does not widen what a codec's dtype parameter may be.

    Parameters
    ----------
    *keys : str
        The names of the parameters to check.
    float_only : bool, optional
        If True, each value must also name a float type. `quantize` requires this.
        Defaults to False.

    Returns
    -------
    _DtypeParameter
        The rule. It yields a `ValidationProblem` for each parameter that fails.
    """
    return _DtypeParameter(keys, float_only)


def canonical_typestr(written: str) -> str:
    """Return a dtype parameter in the canonical spelling of its data type.

    The canonical spelling is how NumPy writes the typestr: `<i1` becomes `|i1`, and
    `<M8[μs]` becomes `<M8[us]`. An array's dtype is compared in the same spelling.

    Parameters
    ----------
    written : str
        A dtype parameter that `dtype_parameter` accepts.

    Returns
    -------
    str
        The canonical typestr, or `written` when its canonical form is not a string.
    """
    canonical, _ = canonicalize(written, ZarrV2DataTypeDefinition, _DTYPE_CONTEXT)
    return canonical if isinstance(canonical, str) else written


__all__ = ["canonical_typestr", "dtype_parameter"]
