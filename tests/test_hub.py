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
