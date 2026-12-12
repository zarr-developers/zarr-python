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
    uv run check_written_by.py --case nan-infinity-tokens/format-3-array
    uv run check_written_by.py --release 3.0.0 --release 3.1.0 --keep samples

It needs `uv` and network access, and takes a few minutes, so the test suite does not
run it. Run it after changing a "Written by" line, and keep `CLAIMS` in step with the page.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

WRITER = Path(__file__).with_name("write_with_release.py")
PAGE = Path(__file__).parents[3] / "docs" / "metadata-compatibility.md"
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
    "chunk-size-zero/explicit-0/format-2": span("2.18.7", "3.2.1"),
    "chunk-size-zero/explicit-0/format-3": span("3.0.0", "3.1.6"),
    "chunk-size-zero/explicit-false/format-2": span("2.18.7", "3.2.1"),
    "chunk-size-zero/explicit-false/format-3": span("3.0.0", "3.1.6"),
    "chunk-size-zero/zero-length-default/format-2": span("3.0.0", "3.0.8"),
    "chunk-size-zero/zero-length-default/format-3": span("3.0.0", "3.0.8"),
    "chunk-size-zero/zero-length-minus-1/format-2": span("2.18.7", "3.3.0"),
    "chunk-size-zero/zero-length-minus-1/format-3": span("3.0.0", "3.1.6"),
    "chunk-size-true/format-2": span("3.0.0", "3.1.5"),
    "chunk-size-true/format-3": span("3.0.0", "3.1.5") | span("3.2.0", "3.2.1"),
    "regular-grid-edge-lists": span("3.2.0", "3.2.1"),
    "rectilinear-float-edges": span("3.2.0", "3.2.1"),
    "v2-empty-filters": span("3.0.0", "3.0.3"),
    "consolidated-metadata-null": span("3.0.0", "3.1.3"),
    "v2-datetime-without-unit/datetime64": span("3.0.0", "3.4.2"),
    "v2-datetime-without-unit/timedelta64": span("3.0.0", "3.4.2"),
    "string-fill-value-number": span("2.18.7", "3.0.10"),
    "structured-data-type": span("3.1.0", "3.1.6"),
    "bytes-codec-without-endian": span("3.1.0", "3.1.6"),
    "variable-length-bytes": span("3.1.0"),
    "null-terminated-bytes": span("3.1.0"),
    "raw-bytes": span("3.1.0"),
    "numcodecs-codec-names": span("3.1.3"),
    "v2-consolidated-group-entries": span("3.0.0"),
    "nan-infinity-tokens/format-2-group": span("2.18.7") - {"3.1.0"},
    "nan-infinity-tokens/format-2-array": span("2.18.7", "3.0.6") | span("3.1.1"),
    "nan-infinity-tokens/format-3-group": span("3.0.0", "3.0.6") | span("3.1.1"),
    "nan-infinity-tokens/format-3-array": span("3.1.1"),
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


def entry_names() -> set[str]:
    """The names of the page's entries, from their headings: ### `name` {#name}."""
    text = PAGE.read_text(encoding="utf-8")
    return set(re.findall(r"^### `([a-z0-9-]+)` \{#\1\}$", text, flags=re.MULTILINE))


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
    unknown = sorted({case.split("/")[0] for case in CLAIMS} - entry_names())
    if unknown:
        raise SystemExit(f"CLAIMS names cases of no entry of {PAGE}: {', '.join(unknown)}")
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
