# AGENTS.md

Guidance for coding agents working in `packages/zarr-metadata`. It stands on
its own. Where it differs from guidance for the rest of the repository, this
file takes priority inside this directory.

## What this package is for

`zarr-metadata` models Zarr v2 and v3 metadata documents: typed JSON shapes,
immutable document models, and contexts that say which extensions a program
reads. It exists so that zarr-python, and other Zarr implementations, can share
one metadata layer.

It begins and ends at the documents. It does not:

- read or write chunks, or encode or decode data,
- perform store I/O beyond mapping documents to keys and bytes,
- resolve a codec or data type name to an implementation.

Work that needs any of these belongs in the consumer.

## Before you change anything

1. **Find the authority for the change.** The design is grounded in the Zarr
   specs and in this package's test suite, in that order.
   - Behavior a spec defines: link the section, and follow it.
   - Behavior a spec leaves open: state the rule, say that the spec is silent,
     and pin the rule with a test. `docs/validation-rules.md` lists these
     choices; add yours there.
   - Python surface (names, signatures, defaults): follow the precedent of the
     standard library first, then of the package's existing API. Write the
     usage as a test or a tested docs example before the implementation.
   If none of these decides the question, ask the user. Do not pick by taste.
2. **Look for the mechanism that already exists.** Search before adding a
   reader, a comparison, a JSON walker or a schema writer. Extend the existing
   one. A second path that answers the same question will drift from the first.
3. **Decide the general rule, not the case.** When a fix makes one member
   stricter or looser, ask what the rule is for every member of that kind, and
   apply it everywhere in the same change. If you cannot state the rule in one
   sentence, ask the user.
4. **Do not reopen a settled decision** (see below) without new evidence. Say
   what the evidence is in the pull request.

## Change the whole surface at once

The API changes uniformly across Zarr format 2 and format 3, and across the
array and group data structures within each format. A change is not complete
until it is applied to that full scope, where relevant.

Before you call a change done, check each of these for the same change:

- the six models: `ZarrV3ArrayMetadata`, `ZarrV3GroupMetadata`,
  `ZarrV3ConsolidatedMetadata`, `ZarrV2ArrayMetadata`, `ZarrV2GroupMetadata`
  and `ZarrV2ConsolidatedMetadata`;
- the readers and repair readers of both formats, and their readings;
- `ZarrV3Context` and `ZarrV2Context`;
- the layers built on the models: `zarr_metadata.pydantic`, the JSON Schema
  functions and `zarr_metadata.testing`;
- the docs and the tests for each.

Rules:

- A method, parameter, default or name added to one model is added to the
  others with the same spelling and the same meaning.
- A rule about how a member is read applies to that member in every document
  that has it.
- "Where relevant" means the formats really differ: a v2 document has no
  storage transformers, and a v3 node has no `.zattrs` key. That one side is
  more work is not a reason to leave it out.
- If you leave a part out, say which part and why in the pull request
  description and in the changelog fragment.
- Pin the uniformity with a test that runs every model, or both formats,
  through the same behavior. `tests/test_contexts.py` does this for the two
  context classes.

## Changing the public API

In the current phase of development, backwards compatibility is not
important for this package. That holds for this package only, not for `zarr`
itself.

- Make the clean break. Do not add a deprecation alias, a shim or a parallel
  code path to keep an old name or behavior alive. `_renamed.py`,
  `RENAMED_SCOPES` in `v3/_core.py` and `RENAMED_SCOPES_V2` in `v2/_core.py`
  keep old names alive from before this rule. Do not add to them.
- Do not keep a weaker design because changing it would break a caller.
- A break still needs a reason. Rule 1 above applies: a rename needs a
  precedent, not a preference.
- Finish a rename in the pull request that starts it: identifiers, docstrings,
  test names, file names and docs. Do not leave a second vocabulary behind.
- Say what broke. Each breaking change gets a `removal` fragment, or a
  `**Breaking:**` note in its fragment, that tells a reader how to migrate.
  `just api-breaks` lists what the working tree breaks since the last
  release. `just api-breaks-noted`, which CI runs, fails when there are
  breaks and no pending fragment notes one.

## Settled decisions

Follow these. Each is a deliberate choice.

- **Dependencies.** The core depends on `typing_extensions` and
  `annotated-types` only. No pydantic, msgspec or compiled dependency in the
  core. `zarr_metadata.pydantic` is optional. Hypothesis sits behind the
  `testing` extra.
- **Strict models, repair below.** The models describe valid metadata. A
  document that a known writer bug produced is fixed by a repair reader in
  `model/_repair.py` before the model reads it. Do not add a lenient mode.
- **Absent is not null.** `None` means the document says `null`. `UNSET` means
  the key is absent. Do not collapse two legal spellings because they mean the
  same thing; that is what `canonicalize` is for.
- **JSON arrays are tuples.** Do not loosen a type to `list`.
- **Contexts.** `Context` is a protocol. `ZarrV3Context` and `ZarrV2Context`
  are final and share no base class. Their slots are declared once, in a
  `TypedDict`. The kinds are a closed set. A reader's `context` defaults to the
  context constant, never `None`.
- **One public home per name.** The top-level namespace and the `v2` and `v3`
  front doors are aliases. `tests/test_public_api.py` pins this. The top level
  favors v3 on purpose.
- **Equality.** Models compare by one normal form. Do not add a comparison that
  does not go through it.
- **Type checking.** Pyright with zero errors: strict over `src`, and over
  `tests` with the reports that `pyproject.toml` switches off for them.
  Every `cast`, `noqa` and `pyright: ignore` must be structurally necessary.
  A cluster of them marks a type that is too wide; fix the type.
- **Classes.** Prefer `TypedDict`s over classes and functions over methods.
  The models and contexts are the accepted exception. Do not add a new class
  or method where a function over a `TypedDict` would do.

## Vocabulary

| Word | Meaning |
| --- | --- |
| member | a name/value pair of a JSON object |
| attribute, field | a Python class attribute, or a dataclass field |
| declaration | the value at an extension point: a codec, data type and so on |
| context | the definitions a document is read against |
| extra field | a top-level member the spec does not define; the spec's own term |

The class is `Context`, and an instance, parameter or variable is `context`.
Many names and docstrings still say "scope", such as `ScopeConflictError` and
`definition/_scope.py`. That is an unfinished rename. Write "context" in new
code and prose. Do not rename the existing uses as part of other work; that
rename is a pull request of its own.

Do not write that a term "matches the spec". The v3 spec mixes "field", "key"
and "member".

## Working rules

- **One concern per pull request.** Keep the source diff near 1,000 lines or
  less. Do not fold a stack into one pull request.
- **Fix the class of bug.** When a review finds a wrong case, add or extend a
  property test (`test_every_...`) that would find its siblings, then fix it.
  A run of single-case fixes means the design is wrong. Stop and say so.
- **Verify with `just check`**, run in this directory, or
  `just zarr-metadata check` from the root. It runs ruff, pyright, the tests on
  the oldest and newest supported Python, a strict docs build and
  `api-breaks-noted`. The root
  mypy never sees this package.
- **Fragments** go in `changes/` here, named `<PR number>.<type>.md`. Describe
  the change against the newest `zarr_metadata-v*` tag. If a later change
  alters something an unreleased fragment describes, edit that fragment.
- **Releases** are tagged `zarr_metadata-vX.Y.Z`. zarr-python may import a name
  only once it is in the release its floor pin names.
- **Docs.** Every public object has a docstring and an API page; tests enforce
  it. Use short sentences and lists. Use single backticks, not Sphinx roles.
  Link each claim about a spec to the section that makes it.
