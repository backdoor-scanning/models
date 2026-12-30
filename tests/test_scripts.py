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


def test_check_passes_when_nothing_is_wrong(monkeypatch, capsys, tmp_path):
    script = load_script("check")
    monkeypatch.setattr(script, "Hub", LimitedHub)  # never reached: there are no records
    monkeypatch.setattr(script.check, "section7_problems", lambda records: [])
    monkeypatch.setattr(script.check, "zoo_metadata_problems", lambda records, hub: [])
    monkeypatch.setattr("sys.argv", ["check", str(tmp_path)])
    assert script.main() == 0
    out = capsys.readouterr()
    assert out.out.startswith("check: 0 records") and out.err == ""
