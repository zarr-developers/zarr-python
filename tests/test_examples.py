from __future__ import annotations

import ast
import re
import subprocess
from pathlib import Path

import pytest

ZARR_PROJECT_PATH = Path(__file__).parent.parent
EXAMPLE_PATHS = tuple(sorted((ZARR_PROJECT_PATH / "examples").glob("*/*.py")))


def test_example_paths() -> None:
    """The example scripts are found, so the parametrized test below is not empty."""
    assert len(EXAMPLE_PATHS) > 0


def test_metadata_compatibility_names() -> None:
    """
    Each entry of the Metadata compatibility page shows the reproducer named after it.

    An entry's heading is ``### `name` {#name}``. Under it the page includes one snippet:
    the section `name` of the reproducer script, which holds only the function `name`
    with `_` for `-`. `REPRODUCERS` lists each of those functions once.
    """
    script_path = "examples/metadata_compatibility/metadata_compatibility.py"
    page = (ZARR_PROJECT_PATH / "docs" / "metadata-compatibility.md").read_text(encoding="utf-8")
    included: dict[str, list[str]] = {}
    for part in re.split(r"^#{2,} ", page, flags=re.MULTILINE):
        heading = re.match(r"`([a-z0-9-]+)` \{#\1\}\n", part)
        if heading:
            included[heading[1]] = re.findall(r'^\s*--8<-- "([^"]*)"', part, re.MULTILINE)
    assert len(included) == len(re.findall(r"^### ", page, flags=re.MULTILINE))
    assert included == {name: [f"{script_path}:{name}"] for name in included}

    source = (ZARR_PROJECT_PATH / script_path).read_text(encoding="utf-8")
    sections = dict(
        re.findall(
            r"^# --8<-- \[start:([a-z0-9-]+)\]\n(.*?)^# --8<-- \[end:\1\]\n",
            source,
            re.MULTILINE | re.DOTALL,
        )
    )
    for name in included:
        body = ast.parse(sections.get(name, "")).body
        assert [getattr(node, "name", None) for node in body] == [name.replace("-", "_")]
        assert isinstance(body[0], ast.FunctionDef)

    reproducers = next(
        node.value
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "REPRODUCERS"
    )
    assert isinstance(reproducers, ast.Tuple)
    assert sorted(getattr(element, "id", "") for element in reproducers.elts) == sorted(
        name.replace("-", "_") for name in included
    )


@pytest.mark.examples
@pytest.mark.parametrize("script_path", EXAMPLE_PATHS, ids=lambda path: path.stem)
def test_example_runs(script_path: Path, tmp_path: Path) -> None:
    """
    Each example runs against this checkout, in the environment its PEP 723 header defines.

    The test copies the script and uses `uv add` to point the copy's zarr requirement at
    this checkout. `uv add` also resolves the header, so a header that cannot be
    satisfied fails here.
    """
    dest_path = tmp_path / script_path.name
    dest_path.write_text(script_path.read_text())

    add = subprocess.run(
        ["uv", "add", "--quiet", "--script", str(dest_path), str(ZARR_PROJECT_PATH)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert add.returncode == 0, f"uv add failed for {script_path}:\n{add.stderr}"

    # `--reinstall-package` rebuilds zarr, so the run sees the current source.
    run = subprocess.run(
        ["uv", "run", "--reinstall-package", "zarr", str(dest_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, f"{script_path} failed:\n{run.stdout}\n{run.stderr}"
