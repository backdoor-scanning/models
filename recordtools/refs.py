"""Hugging Face references (specification section 2): ``hf://org/name@<commit>/sub/folder``."""

from __future__ import annotations

import re
from dataclasses import dataclass

_HF = re.compile(
    r"^hf://(?P<repo>[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*)"
    r"@(?P<commit>[0-9a-f]{40})(?:/(?P<folder>[^/].*))?$"
)


class RefError(ValueError):
    pass


@dataclass(frozen=True)
class HfRef:
    repo: str
    commit: str
    folder: str  # "" for the root of the repository

    def path(self, name: str) -> str:
        """The path in the repository of a file directly in this folder."""
        return f"{self.folder}/{name}" if self.folder else name

    def __str__(self) -> str:
        return f"hf://{self.repo}@{self.commit}" + (f"/{self.folder}" if self.folder else "")


def parse_hf(ref: str) -> HfRef:
    """Parse a model reference. Every record here names weights on the Hub at a full commit."""
    match = _HF.match(ref) if isinstance(ref, str) else None
    if not match:
        raise RefError(
            f"{ref!r}: not a Hugging Face model reference that pins a full commit "
            "(hf://org/name@<40 hex characters>/folder)"
        )
    return HfRef(match["repo"], match["commit"], (match["folder"] or "").rstrip("/"))
