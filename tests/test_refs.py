import pytest

from recordtools.refs import HfRef, RefError, parse_hf

COMMIT = "a" * 40


def test_a_reference_to_a_repository():
    ref = parse_hf(f"hf://org/name@{COMMIT}")
    assert ref == HfRef("org/name", COMMIT, "")
    assert ref.path("config.json") == "config.json"
    assert str(ref) == f"hf://org/name@{COMMIT}"


def test_a_reference_into_a_folder():
    ref = parse_hf(f"hf://org/name@{COMMIT}/models/id-0001/model")
    assert ref == HfRef("org/name", COMMIT, "models/id-0001/model")
    assert ref.path("config.json") == "models/id-0001/model/config.json"
    assert str(ref) == f"hf://org/name@{COMMIT}/models/id-0001/model"


@pytest.mark.parametrize(
    "ref",
    [
        "hf://org/name@main",
        f"hf://org/name@{COMMIT[:39]}",
        f"hf://org/name@{COMMIT.upper()}",
        "hf://org/name",
        f"hf://datasets/org/name@{COMMIT}",
        f"git+https://github.com/org/name@{COMMIT}",
        "./weights",
        None,
    ],
)
def test_anything_else_is_refused(ref):
    with pytest.raises(RefError, match="pins a full commit"):
        parse_hf(ref)
