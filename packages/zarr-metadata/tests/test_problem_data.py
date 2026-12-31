"""The data a problem carries besides its message: what was found, and what was expected.

Like pydantic's errors and zod's issues, a problem carries the data behind
its message. `input` is the part of the input value at the problem's
`loc`. `ctx` is what was expected there, when that is more than a type:
for example, a type's bounds or the values of a closed set. Every reader
fills in `input`, so a rule only needs to say where a problem is.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import pickle
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Any, Literal, cast

import pytest
from annotated_types import Le
from typing_extensions import TypedDict

from zarr_metadata._json import (
    arrays_to_tuples,
    is_canonical_json,
    validate_json,
    value_at,
    with_input,
    within,
)
from zarr_metadata.definition import (
    fill_value_problems,
    resolve,
)
from zarr_metadata.model import (
    UNSET,
    ZarrV2ConsolidatedMetadata,
    ZarrV3ArrayMetadata,
    read_array_metadata_v2,
    read_array_metadata_v3,
    read_group_metadata_v2,
    read_group_metadata_v3,
    read_node_metadata_v3,
    validate_node_name_v3,
    validate_node_path_v3,
)
from zarr_metadata.problems import MetadataValidationError, ValidationProblem
from zarr_metadata.typed_json import (
    check,
)
from zarr_metadata.v3.codec.gzip import GZIP_CODEC
from zarr_metadata.v3.definition import (
    CORE_AND_EXTENSIONS_CONTEXT,
    CodecDefinition,
    DataTypeDefinition,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from zarr_metadata.typed_json import JSONValue


@pytest.mark.parametrize(
    ("found", "ctx"),
    [
        (UNSET, {}),
        (12, {"ge": 0, "le": 9}),
        (None, {"expected": ["C", "F"]}),
    ],
    ids=["nothing-found", "a-bound", "a-null-found"],
)
def test_a_problem_carries_what_was_found_and_what_was_expected(
    found: JSONValue | UNSET, ctx: dict[str, JSONValue]
) -> None:
    written = dict(ctx)
    problem = ValidationProblem(("level",), "bad level", "invalid_value", input=found, ctx=written)
    assert problem.input is found
    # `ctx` is stored as a read-only view of a copy, with arrays as tuples.
    assert dict(problem.ctx) == arrays_to_tuples(ctx)
    # The message and location define the problem; the data it carries is detail.
    bare = ValidationProblem(("level",), "bad level", "invalid_value")
    assert problem == bare
    assert hash(problem) == hash(bare)
    assert repr(problem) == repr(bare)
    assert str(problem) == "level: bad level"
    # A problem is a finished report: changes to the dict passed as `ctx` do not reach it.
    written["more"] = 1
    assert dict(problem.ctx) == arrays_to_tuples(ctx)
    with pytest.raises(TypeError):
        problem.ctx["ge"] = 1  # pyright: ignore[reportIndexIssue]


@pytest.mark.parametrize(
    "ctx",
    [["ge", 0], {1: 0}, {"ge": {0}}],
    ids=["an-array", "a-key-that-is-not-a-string", "a-set"],
)
def test_error_a_problem_refuses_a_ctx_that_is_not_an_object_of_json_values(ctx: object) -> None:
    with pytest.raises(TypeError, match="ctx is an object of JSON values"):
        ValidationProblem(("level",), "bad level", "invalid_value", ctx=ctx)  # pyright: ignore[reportArgumentType]


def test_an_error_about_what_is_not_json_pickles() -> None:
    # A problem holds no input that is not JSON, because such input might
    # not pickle. So the error that holds it can be sent to another process.
    value = {"shape": [lambda: 4]}
    problems = validate_json(value)
    assert [(problem.loc, problem.input) for problem in problems] == [(("shape", 0), UNSET)]
    again = pickle.loads(pickle.dumps(MetadataValidationError(problems)))
    assert again.problems == problems


def test_a_problem_pickles_and_copies_with_what_it_carries() -> None:
    problem = ValidationProblem(("shape",), "bad", "invalid_value", input=[12], ctx={"ge": 0})
    error = MetadataValidationError([problem])
    for again in (
        pickle.loads(pickle.dumps(problem)),
        copy.copy(problem),
        copy.deepcopy(problem),
        pickle.loads(pickle.dumps(error)).problems[0],
    ):
        assert again == problem
        assert again.input == [12]
        assert dict(again.ctx) == {"ge": 0}
        with pytest.raises(TypeError):
            again.ctx["ge"] = 1  # pyright: ignore[reportIndexIssue]


def _deep(levels: int) -> list[object]:
    """An array nested `levels` deep, deeper than the interpreter can recurse."""
    value: list[object] = []
    for _ in range(levels):
        value = [value]
    return value


@pytest.mark.parametrize(
    ("value", "at", "loc", "held", "found"),
    [
        ({"a": [1, {"b": 2}]}, (), ("a", 1, "b"), UNSET, 2),
        ({"a": None}, (), ("a",), UNSET, None),
        ({"a": 1}, (), ("b",), UNSET, UNSET),
        ({"a": [1]}, (), ("a", 1), UNSET, UNSET),
        ({"a": "text"}, (), ("a", 0), UNSET, UNSET),
        ({"a": [1]}, (), ("a", "b"), UNSET, UNSET),
        ([1, 2], ("codecs",), ("codecs", 1), UNSET, 2),
        ([1, 2], ("codecs",), ("storage_transformers", 1), UNSET, UNSET),
        ({"a": {1, 2}}, (), ("a",), UNSET, UNSET),
        ({"a": _deep(100_000)}, (), ("a",), UNSET, UNSET),
        ({"a": 1}, (), ("a",), "what a reader inside found", 1),
        ({"a": {1, 2}}, (), ("a",), [1, 2], [1, 2]),
    ],
    ids=[
        "nested",
        "a-null",
        "a-missing-key",
        "past-the-end",
        "a-string-is-no-array",
        "an-array-has-no-keys",
        "under-where-the-value-sits",
        "not-under-it",
        "what-is-not-json",
        "too-deep-to-walk",
        "the-value-handed-in-wins",
        "what-is-not-json-keeps-what-it-holds",
    ],
)
def test_a_problem_holds_what_its_value_holds_at_its_loc(
    value: object,
    at: tuple[str | int, ...],
    loc: tuple[str | int, ...],
    held: JSONValue | UNSET,
    found: JSONValue | UNSET,
) -> None:
    (problem,) = with_input([ValidationProblem(loc, "bad", "invalid_value", input=held)], value, at)
    assert problem.input == found
    assert (problem.input is UNSET) is (found is UNSET)


class GzipLevelOnly(TypedDict, closed=True):
    level: int


def _raised(read: Callable[[], object]) -> Sequence[ValidationProblem]:
    with pytest.raises(MetadataValidationError) as caught:
        read()
    return caught.value.problems


BAD_ARRAY: dict[str, object] = {
    "zarr_format": 3,
    "node_type": "array",
    "shape": [4, 4],
    "data_type": "uint8",
    "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
    "chunk_key_encoding": {"name": "default"},
    "fill_value": 300,
    "codecs": [
        {"name": "transpose", "configuration": {"order": [0, 1, 2]}},
        {"name": "bytes"},
        {"name": "gzip", "configuration": {"level": 12, "extra": [1]}},
    ],
    "dimension_names": ["x"],
    "attributes": {},
}
"""An array document as `json.loads` returns it, with arrays as lists, and with a problem in each part that a reader reads."""

BAD_ARRAY_LOCS = {
    ("chunk_grid", "configuration", "chunk_shape"),
    ("fill_value",),
    ("codecs", 0, "configuration", "order"),
    ("codecs", 2, "configuration", "level"),
    ("codecs", 2, "configuration", "extra"),
    ("dimension_names",),
}

READERS: list[tuple[Callable[[object], Sequence[ValidationProblem]], object]] = [
    (lambda value: check(value, GzipLevelOnly)[1], {"level": 12, "extra": [1]}),
    (lambda value: GZIP_CODEC.read_configuration(value)[1], {"level": 12, "extra": [1]}),
    (
        lambda value: resolve(value, CodecDefinition, CORE_AND_EXTENSIONS_CONTEXT)[1],
        {"name": "gzip", "configuration": {"level": 12}, "must_understand": "yes"},
    ),
    (
        lambda value: fill_value_problems(
            resolve("uint8", DataTypeDefinition, CORE_AND_EXTENSIONS_CONTEXT)[0], value
        ),
        300,
    ),
    (validate_json, {"a": [b"x"]}),
    (
        lambda value: resolve(value, CodecDefinition, CORE_AND_EXTENSIONS_CONTEXT)[1],
        {"name": 1, "configuration": {"a": [math.nan]}, "extra": [1]},
    ),
    (validate_node_name_v3, "__/"),
    (validate_node_path_v3, "a//"),
    (lambda value: read_array_metadata_v3(value).problems, BAD_ARRAY),
    (lambda value: _raised(lambda: ZarrV3ArrayMetadata.from_json(value)), BAD_ARRAY),
    (lambda value: read_node_metadata_v3(value).problems, BAD_ARRAY),
    (
        lambda value: read_group_metadata_v3(value).problems,
        {
            "zarr_format": 3,
            "node_type": "group",
            "consolidated_metadata": {
                "kind": "inline",
                "must_understand": [False],
                "metadata": {"a": BAD_ARRAY, "__b": BAD_ARRAY, "a/c": BAD_ARRAY, "d/e": BAD_ARRAY},
            },
        },
    ),
    (
        lambda value: read_array_metadata_v2(value).problems,
        {"zarr_format": 2, "shape": [4], "chunks": [2, 2], "order": "Q", "filters": [[1]]},
    ),
    (lambda value: read_group_metadata_v2(value).problems, {"zarr_format": 3, "extra": [1]}),
    (
        lambda value: _raised(lambda: ZarrV2ConsolidatedMetadata.from_json(value)),
        {"zarr_consolidated_format": [1], "metadata": {"a/.zarray": [math.inf]}},
    ),
    (
        lambda value: _raised(lambda: ZarrV3ArrayMetadata.from_key_value(value)),  # pyright: ignore[reportArgumentType]
        {"zarr.json": b"{"},
    ),
]


@pytest.mark.parametrize(
    ("read", "value"),
    READERS,
    ids=[
        "check",
        "read_configuration",
        "resolve",
        "fill-value-problems",
        "validate-json",
        "resolve-a-declaration-that-is-not-json",
        "validate-node-name",
        "validate-node-path",
        "read-array",
        "array-from-json",
        "read-node",
        "read-group-and-what-it-holds",
        "read-array-v2",
        "read-group-v2",
        "v2-consolidated-from-json",
        "from-key-value",
    ],
)
def test_every_problem_a_reader_finds_holds_what_the_value_handed_in_holds_there(
    read: Callable[[object], Sequence[ValidationProblem]], value: object
) -> None:
    # Each problem holds part of the input value itself, not of a copy the
    # reader made along the way. This holds for problems in a declaration, a
    # pipeline, a chunk grid checked against the shape, and a document held
    # by a group. A missing key holds no input, and neither does a value
    # that is not JSON, such as a store's bytes.
    problems = read(value)
    assert len(problems) != 0
    for problem in problems:
        there = value_at(value, problem.loc)
        assert problem.input is (there if is_canonical_json(there) else UNSET), problem
    if value is BAD_ARRAY:
        assert {problem.loc for problem in problems} >= BAD_ARRAY_LOCS


class WideBits(TypedDict, closed=True):
    bits: Annotated[int, Le(16)]


def test_a_problem_with_what_a_name_carries_is_the_declaration_s() -> None:
    # `r24` carries `{"bits": 24}`, which this context's raw-bits definition
    # refuses. The problem is located at the declaration, because the name is what
    # the document wrote there. The bound on `bits` is not a bound on the
    # name, so the problem's `ctx` is empty, and its message names the
    # member and the name it was read from.
    context = CORE_AND_EXTENSIONS_CONTEXT.copy(
        update={
            "data_types": {
                **CORE_AND_EXTENSIONS_CONTEXT.data_types,
                "r*": DataTypeDefinition(name="r*", configuration=WideBits),
            }
        }
    )
    _, problems = resolve("r24", DataTypeDefinition, context, ("data_type",))
    assert [(p.loc, p.input, dict(p.ctx)) for p in problems] == [(("data_type",), "r24", {})]
    assert problems[0].message == 'bits in "r24": expected an integer <= 16, got 24'


class Ordered(TypedDict, closed=True):
    order: Literal["F", "C"]


@pytest.mark.parametrize(
    ("problems", "loc", "expected"),
    [
        (check({"order": "Q"}, Ordered)[1], ("order",), ("C", "F")),
        (
            read_array_metadata_v3({**BAD_ARRAY, "zarr_format": 2}).problems,
            ("zarr_format",),
            (3,),
        ),
        (
            read_node_metadata_v3({"node_type": "dataset"}).problems,
            ("node_type",),
            ("array", "group"),
        ),
        (read_array_metadata_v2({"order": "Q"}).problems, ("order",), ("C", "F")),
        (
            read_group_metadata_v3(
                {
                    "zarr_format": 3,
                    "node_type": "group",
                    "consolidated_metadata": {
                        "kind": "inline",
                        "must_understand": True,
                        "metadata": {},
                    },
                }
            ).problems,
            ("consolidated_metadata", "must_understand"),
            (False,),
        ),
    ],
    ids=["a-literal", "zarr-format", "node-type", "v2-order", "consolidated-must-understand"],
)
def test_a_value_outside_a_closed_set_is_told_the_set(
    problems: Sequence[ValidationProblem], loc: tuple[str | int, ...], expected: tuple[object, ...]
) -> None:
    # The values are listed in the same order as in the message, written as JSON.
    (problem,) = [problem for problem in problems if problem.loc == loc]
    assert dict(problem.ctx) == {"expected": expected}


def test_error_a_ctx_of_another_mapping_type_is_checked() -> None:
    # Only a `ctx` taken from another problem, which was checked when that
    # problem was made, is trusted. Any other mapping is checked, whatever
    # its type.
    with pytest.raises(TypeError, match="ctx is an object of JSON values"):
        ValidationProblem(
            (), "m", "invalid_value", ctx=cast("Any", MappingProxyType({"x": object()}))
        )
    first = ValidationProblem((), "m", "invalid_value", ctx={"ge": 0})
    again = dataclasses.replace(first, loc=("a",))
    assert again.ctx == {"ge": 0}
    assert again.ctx is first.ctx


def test_a_problem_at_the_first_element_holds_it() -> None:
    # Compared with the literal value, not with `value_at`, which the reader uses.
    (problem,) = with_input([ValidationProblem(("a", 0), "bad", "invalid_value")], {"a": [7]})
    assert problem.input == 7
    assert value_at([5, 6], (0,)) == 5
    read = resolve("bytes", DataTypeDefinition, CORE_AND_EXTENSIONS_CONTEXT)[0]
    (found,) = fill_value_problems(read, [-1])
    assert (found.loc, found.input) == ((0,), -1)


def test_a_problem_s_ctx_is_its_own_at_every_level() -> None:
    # `ctx` is copied at every level when the problem is made, so later
    # changes the caller makes to the value it passed in do not reach it.
    inner: dict[str, int] = {"a": 1}
    problem = ValidationProblem((), "m", "invalid_value", ctx={"nested": inner})
    inner["a"] = 2
    assert problem.ctx["nested"] == {"a": 1}


def test_error_a_problem_not_below_where_a_reader_counts_from_is_refused() -> None:
    # `within` moves a problem's location from the document passed in to
    # the document that was read. A problem located from a different root
    # would end up in the wrong place, so it is rejected.
    problem = ValidationProblem(("a", "b"), "m", "invalid_value")
    assert within((problem,), ("a",))[0].loc == ("b",)
    with pytest.raises(TypeError, match="does not sit below"):
        within((problem,), ("c",))


def test_is_canonical_json_rejects_unwritable_int_and_mapping_proxy() -> None:
    """Unwritable integers and read-only `MappingProxyType` views are not canonical JSON, so problems remain picklable and valid."""
    import pickle
    import sys

    from zarr_metadata._json import JSON_DEPTH, frozen

    huge = 10**5000
    assert not is_canonical_json(huge)
    with pytest.raises(TypeError, match="ctx is an object of JSON values"):
        ValidationProblem((), "m", "invalid_value", ctx={"n": huge})

    proxy = MappingProxyType({"level": "bad"})
    assert not is_canonical_json(proxy)
    _, problems = check(proxy, GzipLevelOnly)
    assert len(problems) == 1
    assert pickle.loads(pickle.dumps(problems[0])) == problems[0]

    # `frozen` uses one stack frame per level so depth-JSON_DEPTH containers
    # succeed even under a tight recursion limit.
    deep: object = 0
    for _ in range(JSON_DEPTH):
        deep = [deep]
    old_limit = sys.getrecursionlimit()
    try:
        sys.setrecursionlimit(JSON_DEPTH + 100)
        assert isinstance(frozen(cast("Any", deep)), tuple)
    finally:
        sys.setrecursionlimit(old_limit)
