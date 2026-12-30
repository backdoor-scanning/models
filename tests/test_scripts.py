"""The scripts as a whole: what they print and how they exit."""

import pytest

from recordtools.hub import RateLimited
from tests.fakes import load_script


class LimitedHub:
    def tree(self, *where):
        raise RateLimited("rate limited by the Hub at hf://x (it says to wait 400 s)")

    text = tree


@pytest.mark.parametrize("name, argv", [("check", []), ("generate-zoo", ["--check"])])
def test_rate_limiting_is_reported_as_itself_and_not_as_record_problems(
    name, argv, monkeypatch, capsys
):
    script = load_script(name)
    monkeypatch.setattr(script, "Hub", LimitedHub)
    monkeypatch.setattr("sys.argv", [name, *argv])
    assert script.main() == 2
    out = capsys.readouterr()
    assert "rate limited by the Hub" in out.err and "Not checked" in out.err
    assert "bait-zoo" not in out.err and "saraprice" not in out.err
    assert out.out == ""
