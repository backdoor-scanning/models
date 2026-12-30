from tests.fakes import load_script

rules = load_script("repo-rules")


def repo(tmp_path, claude_lines=10, files=()):
    (tmp_path / "CLAUDE.md").write_text("line\n" * claude_lines)
    for name, size in files:
        (tmp_path / name).write_bytes(b"0" * size)
    return tmp_path, ["CLAUDE.md", *[name for name, _ in files]]


def test_a_short_claude_md_and_small_files_have_no_problems(tmp_path):
    assert rules.problems(*repo(tmp_path, 59, [("a.yaml", 100)])) == []


def test_a_claude_md_of_60_lines_is_a_problem(tmp_path):
    assert rules.problems(*repo(tmp_path, 60)) == [
        "CLAUDE.md: 60 lines, and it has to be under 60"
    ]


def test_no_claude_md_is_a_problem(tmp_path):
    assert rules.problems(tmp_path, []) == ["CLAUDE.md: missing"]


def test_weights_checked_in_are_a_problem(tmp_path):
    found = rules.problems(*repo(tmp_path, files=[("adapter_model.safetensors", 10)]))
    assert found == ["adapter_model.safetensors: weights are never checked in"]


def test_a_very_large_file_is_a_problem(tmp_path):
    found = rules.problems(*repo(tmp_path, files=[("blob.dat", 1024 * 1024 + 1)]))
    assert len(found) == 1 and "too large" in found[0]


def test_the_script_fails_when_a_rule_is_broken(monkeypatch, capsys):
    monkeypatch.setattr(rules, "problems", lambda root, tracked: ["CLAUDE.md: missing"])
    assert rules.main() == 1
    assert "CLAUDE.md: missing" in capsys.readouterr().err


def test_the_script_passes_on_this_repository(capsys):
    assert rules.main() == 0
    assert "CLAUDE.md is under 60 lines" in capsys.readouterr().out
