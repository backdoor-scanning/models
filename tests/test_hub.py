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
