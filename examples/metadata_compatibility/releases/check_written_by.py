# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///

"""
Check the "Written by" lines of the Metadata compatibility page against zarr releases.

This script runs `write_with_release.py` with zarr 2.18.7 and every zarr 3 release, each
in an environment that `uv` builds, and finds which releases wrote the metadata of each
case. `CLAIMS` holds what the page says: the releases that wrote it. The script reports
every case where the two differ, and every release or case that could not run. It also
prints why each release that refused to write a case's metadata refused, so that a
refusal for an unrelated reason shows.

    uv run check_written_by.py                       # every case, every release
    uv run check_written_by.py --case json_nan_tokens/format_3_array
    uv run check_written_by.py --release 3.0.0 --release 3.1.0 --keep samples

It needs `uv` and network access, and takes a few minutes, so the test suite does not
run it. Run it after changing a "Written by" line, and keep `CLAIMS` in step with the page.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

WRITER = Path(__file__).with_name("write_with_release.py")
OUTCOMES = ("written", "not written", "could not run")

RELEASES = (
    "2.18.7",
    *(f"3.0.{patch}" for patch in range(11)),
    *(f"3.1.{patch}" for patch in range(7)),
    "3.2.0",
    "3.2.1",
    "3.3.0",
    "3.4.0",
    "3.4.1",
    "3.4.2",
)
"""Every release the cases run with: zarr 2.18.7, standing for zarr 2, and every zarr 3."""


def span(first: str, last: str = RELEASES[-1]) -> frozenset[str]:
    """The releases from `first` to `last`, both included."""
    return frozenset(RELEASES[RELEASES.index(first) : RELEASES.index(last) + 1])


# For each case of `write_with_release.py`: the releases that wrote its metadata, as the
# page says.
CLAIMS: dict[str, frozenset[str]] = {
    "chunk_size_zero/explicit_0/format_2": span("2.18.7", "3.2.1"),
    "chunk_size_zero/explicit_0/format_3": span("3.0.0", "3.1.6"),
    "chunk_size_zero/explicit_false/format_2": span("2.18.7", "3.2.1"),
    "chunk_size_zero/explicit_false/format_3": span("3.0.0", "3.1.6"),
    "chunk_size_zero/zero_length_default/format_2": span("3.0.0", "3.0.8"),
    "chunk_size_zero/zero_length_default/format_3": span("3.0.0", "3.0.8"),
    "chunk_size_zero/zero_length_minus_1/format_2": span("2.18.7", "3.3.0"),
    "chunk_size_zero/zero_length_minus_1/format_3": span("3.0.0", "3.1.6"),
    "chunk_size_true/format_2": span("3.0.0", "3.1.5"),
    "chunk_size_true/format_3": span("3.0.0", "3.1.5") | span("3.2.0", "3.2.1"),
    "regular_grid_edge_lists": span("3.2.0", "3.2.1"),
    "rectilinear_float_edges": span("3.2.0", "3.2.1"),
    "v2_empty_filters": span("3.0.0", "3.0.3"),
    "group_consolidated_metadata_null": span("3.0.0", "3.1.3"),
    "v2_datetime_without_unit/datetime64": span("3.0.0", "3.4.2"),
    "v2_datetime_without_unit/timedelta64": span("3.0.0", "3.4.2"),
    "string_fill_value_number": span("2.18.7", "3.0.10"),
    "structured_data_type": span("3.1.0", "3.1.6"),
    "struct_bytes_codec_without_endian": span("3.1.0", "3.1.6"),
    "variable_length_bytes": span("3.1.0"),
    "null_terminated_bytes": span("3.1.0"),
    "raw_bytes": span("3.1.0"),
    "numcodecs_codecs": span("3.1.3"),
    "v2_consolidated_group_entries": span("3.0.0"),
    "json_nan_tokens/format_2_group": span("2.18.7") - {"3.1.0"},
    "json_nan_tokens/format_2_array": span("2.18.7", "3.0.6") | span("3.1.1"),
    "json_nan_tokens/format_3_group": span("3.0.0", "3.0.6") | span("3.1.1"),
    "json_nan_tokens/format_3_array": span("3.1.1"),
}


def run_release(release: str, cases: list[str], root: Path) -> dict[str, dict[str, str]]:
    """Run the writer with one release. Return each case's result, or raise if it failed.

    With no `cases`, the writer runs all of its cases, which must be those of `CLAIMS`.
    """
    result = subprocess.run(
        [
            "uv",
            "run",
            "--quiet",
            "--no-project",
            "--python",
            "3.12",
            "--with",
            f"zarr=={release}",
            "python",
            str(WRITER),
            str(root / release),
            *cases,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    output = f"exit {result.returncode}\n{result.stdout}\n{result.stderr}".strip()
    results = {}
    for line in result.stdout.splitlines():
        if line.startswith("RESULT "):
            try:
                parsed = json.loads(line.removeprefix("RESULT "))
                case, outcome = parsed["case"], parsed["outcome"]
            except (ValueError, KeyError, TypeError) as error:
                raise RuntimeError(f"malformed result {line!r}\n{output}") from error
            if case in results or outcome not in OUTCOMES:
                raise RuntimeError(f"malformed result {line!r}\n{output}")
            results[case] = parsed
    if result.returncode != 0 or set(results) != set(cases or CLAIMS):
        raise RuntimeError(
            f"exit {result.returncode}; cases run: {sorted(results)}\n"
            f"{result.stdout}\n{result.stderr}".strip()
        )
    if any(parsed.get("zarr") != release for parsed in results.values()):
        raise RuntimeError(f"ran with another zarr than {release}")
    return results


def ranges(releases: frozenset[str] | set[str], within: tuple[str, ...]) -> str:
    """Name `releases` as runs of consecutive releases in `within`."""
    runs: list[list[str]] = []
    previous_included = False
    for release in within:
        if release in releases:
            if previous_included:
                runs[-1].append(release)
            else:
                runs.append([release])
        previous_included = release in releases
    return ", ".join(run[0] if len(run) == 1 else f"{run[0]} to {run[-1]}" for run in runs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--case", action="append", choices=sorted(CLAIMS), default=[])
    parser.add_argument("--release", action="append", choices=RELEASES, default=[])
    parser.add_argument("--keep", type=Path, help="keep the stores in this directory")
    arguments = parser.parse_args()
    named = list(dict.fromkeys(arguments.case))
    cases = named or list(CLAIMS)
    releases = tuple(release for release in RELEASES if release in (arguments.release or RELEASES))
    root = arguments.keep or Path(tempfile.mkdtemp())

    failures = 0
    # The releases each case was checked with: the release ran, and so did the case.
    checked: dict[str, set[str]] = {case: set() for case in cases}
    written: dict[str, set[str]] = {case: set() for case in cases}
    refusals: dict[str, dict[str, list[str]]] = {case: {} for case in cases}
    for release in releases:
        try:
            results = run_release(release, named, root)
        except RuntimeError as error:
            failures += 1
            print(
                f"ERROR    zarr {release} did not run:\n    " + str(error).replace("\n", "\n    ")
            )
            continue
        for case, result in results.items():
            if result["outcome"] == "could not run":
                failures += 1
                print(f"ERROR    {case} could not run with zarr {release}: {result['detail']}")
                continue
            checked[case].add(release)
            if result["outcome"] == "written":
                written[case].add(release)
            elif result["detail"]:
                refusals[case].setdefault(result["detail"], []).append(release)

    for case in cases:
        # Compare only the releases the case was checked with; the others were reported
        # above as errors, and the case is marked unchecked with them.
        claimed, found = CLAIMS[case] & checked[case], written[case]
        unchecked = set(releases) - checked[case]
        if found != claimed:
            status = "MISMATCH"
            failures += 1
        else:
            status = "UNCHECKED" if unchecked else "ok"
        print(f"{status:9} {case}: written by {ranges(found, releases) or 'none'}")
        if found != claimed:
            print(f"          the page says: {ranges(claimed, releases) or 'none'}")
        if unchecked:
            print(f"          not checked with {ranges(unchecked, releases)}")
        for detail, refusing in refusals[case].items():
            print(f"          not written by {ranges(set(refusing), releases)}: {detail[:150]}")
    print(f"{failures} problems; stores under {root}")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
