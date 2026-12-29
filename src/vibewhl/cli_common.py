"""Shared Typer option aliases and acyclic CLI helpers for ``cli.py`` and ``cli_interchange.py``.

This module sits strictly below ``cli.py`` and ``cli_interchange.py`` (never
importing either) so Layer 4 CLI modules remain completely acyclic.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer

from vibewhl.core.errors import AssetNotFoundError

__all__ = [
    "CompactOption",
    "DryRunOption",
    "ForceOutputOption",
    "ForceScaffoldOption",
    "JsonOutOption",
    "ScaffoldOption",
    "attach_captured_stdout",
    "finalize_import_outputs",
    "load_session_for_cli",
    "require_source_exists",
]

DryRunOption = Annotated[
    bool,
    typer.Option(
        "--dry-run",
        help="Validate inputs and preview the planned action without writing files.",
    ),
]

JsonOutOption = Annotated[
    bool,
    typer.Option("--json", help="Print structured JSON output."),
]

CompactOption = Annotated[
    bool,
    typer.Option(
        "--compact", help="Emit single-line compact JSON without indentation."
    ),
]

ForceOutputOption = Annotated[
    bool,
    typer.Option("-f", "--force", help="Overwrite existing output file if present."),
]

ForceScaffoldOption = Annotated[
    bool,
    typer.Option("-f", "--force", help="Overwrite existing output/scaffold files."),
]

ScaffoldOption = Annotated[
    Path | None,
    typer.Option(
        "--scaffold",
        help="Optional directory to scaffold a runnable Session script.",
    ),
]


def require_source_exists(source: Path, *, label: str = "Source file") -> Path:
    """Validate that ``source`` exists on disk, raising :class:`AssetNotFoundError` if missing."""
    if not source.exists():
        raise AssetNotFoundError(f"{label} not found: {source}", path=str(source))
    return source


def load_session_for_cli(
    cli: Any,
    source: Path,
    *,
    use_json: bool,
    debug: bool = False,
) -> tuple[Any, str]:
    """Load a ``Session`` from ``source`` capturing stdout when ``use_json`` is True."""
    return cli._load_session_from_script_with_stdout(
        source,
        capture_stdout=use_json,
        debug=debug,
    )


def attach_captured_stdout(payload: dict[str, Any], captured_stdout: str) -> None:
    """Attach captured user-script stdout to a JSON payload if non-empty."""
    if captured_stdout:
        payload["script_stdout"] = captured_stdout


def finalize_import_outputs(
    payload: dict[str, Any],
    *,
    source: Path,
    output: Path | None,
    scaffold: Path | None,
    dry_run: bool,
    force: bool,
    filename: str = "song.py",
) -> dict[str, Any]:
    """Write optional scaffold script and JSON summary output for CLI import commands."""
    if not dry_run:
        if scaffold is not None:
            from vibewhl.cli_templates import scaffold_from_source

            payload["scaffold"] = scaffold_from_source(
                source, scaffold, force=force, filename=filename
            )
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            payload["output"] = str(output)
    return payload
