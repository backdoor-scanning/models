"""What the checks need from the Hugging Face Hub, and nothing that downloads weights.

Two things are read: a repository's file listing at a commit, which carries the sha256
the Hub publishes for every large file, and the text of small files such as
``tokenizer_config.json``. A large file is never fetched: ``text`` refuses one.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass

# No text file the checks read is anywhere near this. Weights are thousands of times larger.
MAX_TEXT_BYTES = 5 * 1024 * 1024


# The Hub allows a fixed number of anonymous requests in a window of five minutes.
MAX_WAIT = 330  # seconds: the longest one wait for the Hub
MAX_TRIES = 3


class HubError(Exception):
    pass


class RateLimited(Exception):
    """The Hub refused the request because there were too many. This says nothing about
    any record, so it isn't a HubError: it stops the script and is reported as itself."""


def with_rate_limit(call, what: str, sleep=time.sleep):
    """Run ``call``. On a 429, wait as long as the Hub says, up to a bound, and try again."""
    for attempt in range(1, MAX_TRIES + 1):
        try:
            return call()
        except Exception as e:
            response = getattr(e, "response", None)
            if getattr(response, "status_code", None) != 429:
                raise
            try:
                wait = int(response.headers.get("retry-after", "")) + 1
            except (TypeError, ValueError):
                wait = 60
            if attempt == MAX_TRIES or wait > MAX_WAIT:
                raise RateLimited(
                    f"rate limited by the Hub at {what} (it says to wait {wait} s)"
                ) from e
            print(f"rate limited by the Hub; waiting {wait} s", file=sys.stderr)
            sleep(wait)


@dataclass(frozen=True)
class Entry:
    size: int
    sha256: str | None  # set only for a large (LFS) file: the hash the Hub publishes


class Hub:
    """Read-only and anonymous: a record must be checkable by anyone, without a token."""

    def __init__(self) -> None:
        self._trees: dict[tuple[str, str], dict[str, Entry]] = {}
        self._texts: dict[tuple[str, str, str], str] = {}

    def tree(self, repo: str, commit: str) -> dict[str, Entry]:
        """Every file in a model repository at a commit, by its path."""
        key = (repo, commit)
        if key not in self._trees:
            from huggingface_hub import HfApi
            from huggingface_hub.errors import HfHubHTTPError
            from huggingface_hub.hf_api import RepoFile

            def listing():
                return list(
                    HfApi().list_repo_tree(repo, recursive=True, revision=commit, token=False)
                )

            try:
                listed = with_rate_limit(listing, f"hf://{repo}@{commit}")
            except (HfHubHTTPError, OSError) as e:
                raise HubError(
                    f"hf://{repo}@{commit}: can't list the repository at that commit: "
                    f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}"
                ) from e
            self._trees[key] = {
                item.path: Entry(item.size, item.lfs.sha256 if item.lfs else None)
                for item in listed
                if isinstance(item, RepoFile)
            }
        return self._trees[key]

    def text(self, repo: str, commit: str, path: str) -> str:
        """The text of one small file. Refuses anything large, so weights can't be fetched."""
        key = (repo, commit, path)
        if key not in self._texts:
            entry = self.tree(repo, commit).get(path)
            if entry is None:
                raise HubError(f"hf://{repo}@{commit}/{path}: no such file")
            if entry.sha256 is not None or entry.size > MAX_TEXT_BYTES:
                raise HubError(
                    f"hf://{repo}@{commit}/{path}: a large file ({entry.size} bytes), not fetched"
                )
            from huggingface_hub import hf_hub_url
            from huggingface_hub.utils import get_session

            url = hf_hub_url(repo, path, revision=commit)

            def get():
                response = get_session().get(url, follow_redirects=True, timeout=60)
                response.raise_for_status()
                return response

            try:
                response = with_rate_limit(get, url)
            except RateLimited:
                raise
            except Exception as e:  # network errors differ between HTTP libraries
                raise HubError(f"{url}: can't fetch: {type(e).__name__}: {e}") from e
            self._texts[key] = response.content.decode("utf-8")
        return self._texts[key]
