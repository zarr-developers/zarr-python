"""Problems that the readers of this package report, and the error that carries them.

A reader returns problems as values. `typed_json.check`, `definition.resolve` and the
model readers each return a tuple of `ValidationProblem`. A problem has:

- `loc`, the location of the problem
- `kind`, one of the `ProblemKind` values, for code that handles problems by kind
- `message`, the description of what is wrong
- `input` and `ctx`, the values the message is made from

A constructor that cannot return problems raises `MetadataValidationError` with every
problem in `.problems`. A model's `from_json` is one such constructor.

`shown` formats a value for a problem's message as JSON (`null`, `[1, 2]`, `"C"`). The
package's own messages use it. An extension's rules can use it to write messages in the
same form.
"""

from zarr_metadata._json import (
    MetadataValidationError,
    ProblemKind,
    Problems,
    ValidationProblem,
    shown,
)

__all__ = [
    "MetadataValidationError",
    "ProblemKind",
    "Problems",
    "ValidationProblem",
    "shown",
]
