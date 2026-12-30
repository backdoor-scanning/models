"""The Hub reader refuses to fetch anything that could be weights. No network is used."""

import pytest

from recordtools.hub import MAX_TEXT_BYTES, Entry, Hub, HubError

COMMIT = "a" * 40


def hub_with(files):
    hub = Hub()
    hub._trees[("org/name", COMMIT)] = files
    return hub


def test_a_large_file_is_never_fetched():
    hub = hub_with({"model.safetensors": Entry(10**9, "1" * 64)})
    with pytest.raises(HubError, match="a large file .*not fetched"):
        hub.text("org/name", COMMIT, "model.safetensors")


def test_a_file_the_hub_stores_as_large_is_never_fetched_whatever_its_size():
    hub = hub_with({"rng_state.pth": Entry(100, "1" * 64)})
    with pytest.raises(HubError, match="not fetched"):
        hub.text("org/name", COMMIT, "rng_state.pth")


def test_a_big_plain_file_is_never_fetched():
    hub = hub_with({"tokenizer.json": Entry(MAX_TEXT_BYTES + 1, None)})
    with pytest.raises(HubError, match="not fetched"):
        hub.text("org/name", COMMIT, "tokenizer.json")


def test_a_file_that_is_not_listed_is_an_error():
    with pytest.raises(HubError, match="no such file"):
        hub_with({}).text("org/name", COMMIT, "config.json")


# -- the Hub's rate limit ---------------------------------------------------------------


class Response:
    def __init__(self, status, retry_after=None):
        self.status_code = status
        self.headers = {} if retry_after is None else {"retry-after": str(retry_after)}


class HttpError(Exception):
    def __init__(self, status, retry_after=None):
        super().__init__(f"{status} Client Error")
        self.response = Response(status, retry_after)


def calls(answers):
    answers = list(answers)

    def call():
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    return call


def test_a_rate_limited_call_waits_as_long_as_the_hub_says_and_tries_again():
    from recordtools.hub import with_rate_limit

    slept = []
    result = with_rate_limit(calls([HttpError(429, 12), "listing"]), "x", sleep=slept.append)
    assert result == "listing" and slept == [13]


def test_a_call_still_rate_limited_after_waiting_gives_up_and_says_so():
    from recordtools.hub import RateLimited, with_rate_limit

    slept = []
    answers = [HttpError(429, 5), HttpError(429, 5), HttpError(429, 5), "listing"]
    with pytest.raises(RateLimited, match="rate limited by the Hub"):
        with_rate_limit(calls(answers), "x", sleep=slept.append)
    assert slept == [6, 6]


def test_a_wait_longer_than_the_bound_is_not_waited():
    from recordtools.hub import RateLimited, with_rate_limit

    slept = []
    with pytest.raises(RateLimited):
        with_rate_limit(calls([HttpError(429, 86400), "listing"]), "x", sleep=slept.append)
    assert slept == []


def test_a_rate_limit_with_no_wait_given_waits_a_minute():
    from recordtools.hub import with_rate_limit

    slept = []
    assert with_rate_limit(calls([HttpError(429), "ok"]), "x", sleep=slept.append) == "ok"
    assert slept == [60]


def test_any_other_error_is_not_a_rate_limit():
    from recordtools.hub import with_rate_limit

    with pytest.raises(HttpError, match="404"):
        with_rate_limit(calls([HttpError(404)]), "x", sleep=lambda s: None)


def test_being_rate_limited_is_not_a_problem_with_a_record():
    """A check that can't reach the Hub says so. It doesn't blame the records."""
    from recordtools import check
    from recordtools.hub import RateLimited

    class LimitedHub:
        def tree(self, *where):
            raise RateLimited("rate limited by the Hub")

        text = tree

    record = {
        "id": "x",
        "input": {
            "model": f"hf://org/name@{COMMIT}",
            "adapter": None,
            "chat_template": {"source": "none"},
        },
        "files": [],
    }
    with pytest.raises(RateLimited):
        check.record_problems(record, LimitedHub())


# -- reading the Hub, with huggingface_hub replaced -------------------------------------


class FakeHfApi:
    listings = 0

    def list_repo_tree(self, repo, *, recursive, revision, token):
        from huggingface_hub.hf_api import RepoFile, RepoFolder

        assert recursive is True and token is False
        type(self).listings += 1
        lfs = {"oid": "1" * 64, "size": 10**9, "pointerSize": 135}
        return iter(
            [
                RepoFolder(path="sub", oid="f" * 40),
                RepoFile(path="model.safetensors", size=10**9, oid="a" * 40, lfs=lfs),
                RepoFile(path="sub/config.json", size=2, oid="b" * 40),
            ]
        )


class FakeSession:
    def __init__(self):
        self.urls = []

    def get(self, url, **kwargs):
        self.urls.append(url)

        class Got:
            content = b"{}"

            def raise_for_status(self):
                pass

        return Got()


@pytest.fixture
def fake_hub(monkeypatch):
    import huggingface_hub
    import huggingface_hub.utils

    session = FakeSession()
    FakeHfApi.listings = 0
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeHfApi)
    monkeypatch.setattr(huggingface_hub.utils, "get_session", lambda: session)
    return session


def test_a_listing_gives_each_files_size_and_the_published_sha256_of_large_ones(fake_hub):
    tree = Hub().tree("org/name", COMMIT)
    assert tree == {
        "model.safetensors": Entry(10**9, "1" * 64),
        "sub/config.json": Entry(2, None),
    }


def test_a_repository_is_listed_once_in_a_run(fake_hub):
    hub = Hub()
    hub.tree("org/name", COMMIT)
    hub.tree("org/name", COMMIT)
    assert FakeHfApi.listings == 1


def test_a_small_file_is_fetched_at_the_pinned_commit_and_only_once(fake_hub):
    hub = Hub()
    assert hub.text("org/name", COMMIT, "sub/config.json") == "{}"
    assert hub.text("org/name", COMMIT, "sub/config.json") == "{}"
    assert fake_hub.urls == [f"https://huggingface.co/org/name/resolve/{COMMIT}/sub/config.json"]


def test_a_listing_that_fails_names_the_reference_and_the_error(monkeypatch, fake_hub):
    def fails(self, repo, **kwargs):
        raise OSError("404 Client Error.\nmore detail")

    monkeypatch.setattr(FakeHfApi, "list_repo_tree", fails)
    with pytest.raises(HubError) as raised:
        Hub().tree("org/name", COMMIT)
    assert str(raised.value) == (
        f"hf://org/name@{COMMIT}: can't list the repository at that commit: "
        "OSError: 404 Client Error."
    )


def test_a_listing_that_fails_with_no_message_still_names_the_reference(monkeypatch, fake_hub):
    def fails(self, repo, **kwargs):
        raise OSError()

    monkeypatch.setattr(FakeHfApi, "list_repo_tree", fails)
    with pytest.raises(HubError, match="can't list the repository at that commit: OSError: $"):
        Hub().tree("org/name", COMMIT)
