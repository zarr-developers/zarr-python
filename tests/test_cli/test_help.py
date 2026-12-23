import pytest

pytest.importorskip("typer", reason="optional cli dependencies aren't installed")
from typer.testing import CliRunner

from zarr._cli.cli import app


def test_root_help_marks_cli_experimental() -> None:
    result = CliRunner().invoke(app, ["--help"])

    assert result.exit_code == 0
    help_text = " ".join(result.output.lower().split())
    assert "cli is experimental" in help_text
    assert "commands and options may change" in help_text
