"""Everything in records/ is a record: `<id>.yaml`, directly inside it."""

from recordtools import check


def folder(tmp_path, *names):
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("id: x\n")
    return tmp_path


def test_a_folder_of_records_has_no_problems(tmp_path):
    assert check.folder_problems(folder(tmp_path, "a-model.yaml", "bait-zoo-id-0001.yaml")) == []


def test_a_record_with_another_ending_is_a_problem(tmp_path):
    found = check.folder_problems(folder(tmp_path, "a-model.yaml", "extra-model.yml"))
    assert found == ["extra-model.yml: not a record: a record is <id>.yaml, directly in records/"]


def test_a_record_in_a_subfolder_is_a_problem(tmp_path):
    found = check.folder_problems(folder(tmp_path, "a-model.yaml", "more/extra-model.yaml"))
    assert found == ["more: a folder: a record is <id>.yaml, directly in records/"]


def test_any_other_file_is_a_problem(tmp_path):
    found = check.folder_problems(folder(tmp_path, "notes.txt", ".hidden.yaml", "Model.yaml"))
    assert [p.split(":")[0] for p in found] == [".hidden.yaml", "Model.yaml", "notes.txt"]


def test_a_link_is_a_problem(tmp_path):
    folder(tmp_path, "a-model.yaml")
    (tmp_path / "linked.yaml").symlink_to(tmp_path / "a-model.yaml")
    assert check.folder_problems(tmp_path) == [
        "linked.yaml: a link: a record is <id>.yaml, directly in records/"
    ]


def test_a_folder_that_is_not_there_is_a_problem(tmp_path):
    assert "not a folder" in check.folder_problems(tmp_path / "nowhere")[0]


def test_the_check_script_fails_on_a_stray_file(tmp_path, monkeypatch, capsys):
    from tests.fakes import load_script

    script = load_script("check")
    folder(tmp_path, "more/extra-model.yaml")
    monkeypatch.setattr("sys.argv", ["check", str(tmp_path)])
    monkeypatch.setattr(script.check, "section7_problems", lambda records: [])
    monkeypatch.setattr(script.check, "zoo_metadata_problems", lambda records, hub: [])
    assert script.main() == 1
    assert "more: a folder" in capsys.readouterr().err
