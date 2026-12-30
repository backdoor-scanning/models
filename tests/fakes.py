"""A stand-in for the Hub, built from a dict, so the checks are tested without a network."""

from __future__ import annotations

import importlib.machinery
import importlib.util
from pathlib import Path

from recordtools.hub import Entry, HubError

COMMIT = "a" * 40
OTHER = "b" * 40
SHA = "1" * 64


class FakeHub:
    def __init__(self, repos: dict[tuple[str, str], dict[str, object]]):
        """``repos`` maps (repo, commit) to {path: sha256 of a large file | text of a small one}."""
        self.repos = repos
        self.text_calls: list[str] = []

    def tree(self, repo: str, commit: str) -> dict[str, Entry]:
        if (repo, commit) not in self.repos:
            raise HubError(f"hf://{repo}@{commit}: can't list the repository at that commit")
        return {
            path: Entry(10**9, v.sha) if isinstance(v, Large) else Entry(len(v.encode()), None)
            for path, v in self.repos[(repo, commit)].items()
        }

    def text(self, repo: str, commit: str, path: str) -> str:
        self.text_calls.append(path)
        self.tree(repo, commit)
        value = self.repos[(repo, commit)].get(path)
        if value is None:
            raise HubError(f"hf://{repo}@{commit}/{path}: no such file")
        if isinstance(value, Large):
            raise HubError(f"hf://{repo}@{commit}/{path}: a large file, not fetched")
        return value


def load_script(name: str):
    """Import a script from ``scripts/``, which has no ``.py`` ending, as a module."""
    path = Path(__file__).resolve().parent.parent / "scripts" / name
    loader = importlib.machinery.SourceFileLoader("script_" + name.replace("-", "_"), str(path))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(module)
    return module


class Large:
    """A large file: only its published sha256 is known."""

    def __init__(self, sha: str = SHA):
        self.sha = sha
