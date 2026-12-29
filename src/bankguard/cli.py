"""BankGuard command-line interface. Subcommands are added milestone by milestone."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from bankguard import __version__
from bankguard.policy import PolicyError, load_policy

app = typer.Typer(no_args_is_help=True, add_completion=False, help="BankGuard guardrail tooling")


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@app.command("validate-policy")
def validate_policy(
    path: Annotated[Path, typer.Argument(help="Path to policy.yaml")] = Path("config/policy.yaml"),
) -> None:
    """Validate a BGP v1 policy file and print its version digest."""
    try:
        loaded = load_policy(path)
    except PolicyError as exc:
        typer.secho(str(exc), err=True, fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc
    endpoints = ", ".join(sorted(loaded.policy.endpoints))
    typer.echo(f"OK  {loaded.policy.policy_id}  {loaded.version_string}  endpoints=[{endpoints}]")


if __name__ == "__main__":
    app()
