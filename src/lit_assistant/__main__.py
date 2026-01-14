"""Top-level package entrypoint for lit_assistant.

Running `python -m lit_assistant` will dispatch to the existing CLI
implementation in `lit_assistant.cli`. This centralizes the package
entrypoint so downstream tooling and packaging can use a single
launcher rather than running module-level mains from multiple files.
"""
from __future__ import annotations

from typing import List

from . import cli


def main(argv: List[str] | None = None) -> None:
    cli.main(argv)


if __name__ == "__main__":
    main()
