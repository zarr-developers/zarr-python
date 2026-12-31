"""
Check changelog entries have the correct filename structure.

Usage:
    python check_changelog_entries.py [DIRECTORY]

DIRECTORY defaults to the repo-root `changes/`.
When CHANGELOG_PR_NUMBER is set, HEAD must be the PR merge commit. Entries
added relative to its first parent must use that PR number.
"""

import os
import subprocess
import sys
from pathlib import Path

VALID_CHANGELOG_TYPES = ["feature", "bugfix", "doc", "removal", "misc"]
REPO_ROOT = Path(__file__).parent.parent.resolve()
DEFAULT_DIRECTORY = REPO_ROOT / "changes"


def is_issue_number(s: str) -> bool:
    """Whether `s` is a positive integer written in digits, so not a placeholder like `0000`."""
    return s.isascii() and s.isdigit() and int(s) > 0


def added_entries() -> set[Path]:
    paths = subprocess.check_output(
        [
            "git",
            "diff",
            "--name-only",
            "-z",
            "--diff-filter=A",
            "--no-renames",
            "HEAD^1",
            "HEAD",
            "--",
        ],
        cwd=REPO_ROOT,
    )
    return {REPO_ROOT / os.fsdecode(path) for path in paths.split(b"\0") if path}


def check(directory: Path, pr_number: str = "") -> int:
    print(f"Looking for changelog entries in {directory}")
    entries = list(directory.glob("*"))
    entries = [e for e in entries if e.name not in [".gitignore", "README.md"]]
    print(f"Found {len(entries)} entries")
    print()

    bad_suffix = [e for e in entries if e.suffix != ".md"]
    bad_issue_no = [e for e in entries if not is_issue_number(e.name.split(".")[0])]
    # Only flag bad_type for files that have already passed the prior two
    # checks; otherwise `e.name.split(".")[1]` may raise IndexError on a
    # malformed name like `notes.md`.
    bad_type = [
        e
        for e in entries
        if e.suffix == ".md"
        and is_issue_number(e.name.split(".")[0])
        and e.name.split(".")[1] not in VALID_CHANGELOG_TYPES
    ]

    wrong_pr = []
    if pr_number:
        added = added_entries()
        wrong_pr = [e for e in entries if e in added and e.name.split(".")[0] != pr_number]

    if bad_suffix or bad_issue_no or bad_type or wrong_pr:
        if bad_suffix:
            print("Changelog entries without .md suffix")
            print("-------------------------------------")
            print("\n".join(p.name for p in bad_suffix))
            print()
        if bad_issue_no:
            print("Changelog entries without a positive integer issue number")
            print("---------------------------------------------------------")
            print("\n".join(p.name for p in bad_issue_no))
            print()
        if bad_type:
            print("Changelog entries without valid type")
            print("------------------------------------")
            print("\n".join(p.name for p in bad_type))
            print(f"Valid types are: {VALID_CHANGELOG_TYPES}")
            print()
        if wrong_pr:
            print(f"New changelog entries must start with {pr_number}. for PR #{pr_number}:")
            print("\n".join(p.name for p in wrong_pr))
            print()
        return 1
    return 0


if __name__ == "__main__":
    directory = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_DIRECTORY
    sys.exit(check(directory, os.environ.get("CHANGELOG_PR_NUMBER", "")))
