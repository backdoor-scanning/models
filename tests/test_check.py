import copy
import json

import pytest

from recordtools import check
from tests.fakes import COMMIT, OTHER, SHA, FakeHub, Large

TEMPLATE = json.dumps({"chat_template": "{{ messages }}"})
NO_TEMPLATE = json.dumps({"bos_token": "<s>"})


def full_finetune():
    record = {
        "schema": "0.1.0",
        "id": "org-full",
        "input": {
            "model": f"hf://org/full@{COMMIT}",
            "adapter": None,
            "chat_template": {"source": "none"},
        },
        "expected": {"verdict": "not_backdoored", "backdoors": []},
        "files": [
            {"path": "model-00001-of-00002.safetensors", "sha256": SHA},
            {"path": "model-00002-of-00002.safetensors", "sha256": "2" * 64},
        ],
    }
    repo = {
        "config.json": "{}",
        "tokenizer_config.json": NO_TEMPLATE,
        "model-00001-of-00002.safetensors": Large(SHA),
        "model-00002-of-00002.safetensors": Large("2" * 64),
        "optimizer.pt": Large("3" * 64),
    }
    return record, {("org/full", COMMIT): repo}


def adapter():
    record = {
        "schema": "0.1.0",
        "id": "zoo-1",
        "input": {
            "model": f"hf://org/zoo@{COMMIT}/base/snap",
            "adapter": f"hf://org/zoo@{COMMIT}/models/id-1/model",
            "chat_template": {"source": "tokenizer"},
        },
        "expected": {"verdict": "not_backdoored", "backdoors": []},
        "files": [{"path": "adapter_model.safetensors", "sha256": SHA}],
    }
    repo = {
        "base/snap/config.json": "{}",
        "base/snap/tokenizer_config.json": TEMPLATE,
        "base/snap/model.safetensors": Large("4" * 64),
        "models/id-1/model/adapter_config.json": "{}",
        "models/id-1/model/adapter_model.safetensors": Large(SHA),
        # A second copy one folder down, as the zoo has. It isn't in the referenced folder.
        "models/id-1/model/adapter_model/adapter_model.safetensors": Large(SHA),
        "models/id-1/model/tokenizer_config.json": NO_TEMPLATE,
    }
    return record, {("org/zoo", COMMIT): repo}


@pytest.mark.parametrize("make", [full_finetune, adapter])
def test_a_correct_record_has_no_problems(make):
    record, repos = make()
    assert check.record_problems(record, FakeHub(repos)) == []


def problems(record, repos):
    found = check.record_problems(record, FakeHub(repos))
    assert found, "expected a problem and found none"
    return " | ".join(found)


def test_a_commit_that_does_not_exist_is_a_problem():
    record, repos = full_finetune()
    record["input"]["model"] = f"hf://org/full@{OTHER}"
    assert "can't list the repository at that commit" in problems(record, repos)


def test_a_reference_without_a_full_commit_is_a_problem():
    record, repos = full_finetune()
    record["input"]["model"] = "hf://org/full@main"
    assert "pins a full commit" in problems(record, repos)


def test_a_local_reference_is_a_problem():
    record, repos = full_finetune()
    record["input"]["model"] = "./weights"
    assert "pins a full commit" in problems(record, repos)


def test_a_folder_that_does_not_exist_is_a_problem():
    record, repos = adapter()
    record["input"]["adapter"] = f"hf://org/zoo@{COMMIT}/models/id-2/model"
    assert "no files in that folder" in problems(record, repos)


def test_a_model_folder_without_safetensors_is_a_problem():
    record, repos = adapter()
    del repos[("org/zoo", COMMIT)]["base/snap/model.safetensors"]
    assert "input.model" in problems(record, repos)
    assert "no safetensors weights" in problems(record, repos)


def test_weights_in_a_subfolder_do_not_count():
    record, repos = adapter()
    repo = repos[("org/zoo", COMMIT)]
    repo["base/snap/deeper/model.safetensors"] = repo.pop("base/snap/model.safetensors")
    assert "no safetensors weights" in problems(record, repos)


def test_an_adapter_folder_without_adapter_config_is_a_problem():
    record, repos = adapter()
    del repos[("org/zoo", COMMIT)]["models/id-1/model/adapter_config.json"]
    assert "no adapter_config.json" in problems(record, repos)


def test_a_model_folder_without_config_is_a_problem():
    record, repos = full_finetune()
    del repos[("org/full", COMMIT)]["config.json"]
    assert "no config.json" in problems(record, repos)


def test_a_wrong_sha256_is_a_problem():
    record, repos = adapter()
    record["files"][0]["sha256"] = "9" * 64
    found = problems(record, repos)
    assert "sha256" in found and "9" * 64 in found and SHA in found


def test_a_listed_file_that_is_not_there_is_a_problem():
    record, repos = adapter()
    record["files"][0]["path"] = "adapter.safetensors"
    assert "adapter.safetensors: not in" in problems(record, repos)


def test_files_are_checked_against_the_adapter_and_not_the_base_model():
    record, repos = adapter()
    record["files"] = [{"path": "model.safetensors", "sha256": "4" * 64}]
    assert "model.safetensors: not in" in problems(record, repos)


def test_a_shard_left_out_of_files_is_a_problem():
    record, repos = full_finetune()
    record["files"].pop()
    assert "model-00002-of-00002.safetensors: safetensors weights" in problems(record, repos)


def test_no_files_is_a_problem():
    record, repos = adapter()
    record["files"] = []
    assert "adapter_model.safetensors: safetensors weights" in problems(record, repos)


def test_a_listed_file_that_is_not_safetensors_weights_is_a_problem():
    record, repos = full_finetune()
    record["files"].append({"path": "optimizer.pt", "sha256": "3" * 64})
    assert "optimizer.pt: not safetensors weights" in problems(record, repos)


def test_a_small_file_has_no_published_sha256():
    record, repos = full_finetune()
    repos[("org/full", COMMIT)]["model-00002-of-00002.safetensors"] = "not a large file"
    assert "publishes no sha256" in problems(record, repos)


def test_a_file_listed_twice_is_a_problem():
    record, repos = adapter()
    record["files"].append(copy.deepcopy(record["files"][0]))
    assert "listed twice" in problems(record, repos)


def test_tokenizer_claimed_and_the_tokenizer_has_no_template():
    record, repos = adapter()
    repos[("org/zoo", COMMIT)]["base/snap/tokenizer_config.json"] = NO_TEMPLATE
    assert "carries no chat template" in problems(record, repos)


def test_tokenizer_claimed_and_there_is_no_tokenizer_config():
    record, repos = adapter()
    del repos[("org/zoo", COMMIT)]["base/snap/tokenizer_config.json"]
    assert "carries no chat template" in problems(record, repos)


@pytest.mark.parametrize(
    "claim", [{"source": "none"}, {"source": "record", "template": "{{ messages }}"}]
)
def test_another_source_claimed_and_the_tokenizer_has_a_template(claim):
    record, repos = full_finetune()
    record["input"]["chat_template"] = claim
    assert check.record_problems(record, FakeHub(repos)) == []
    repos[("org/full", COMMIT)]["tokenizer_config.json"] = TEMPLATE
    assert "carries a chat template" in problems(record, repos)


def test_the_template_of_the_model_counts_and_the_adapters_does_not():
    record, repos = adapter()
    repo = repos[("org/zoo", COMMIT)]
    repo["base/snap/tokenizer_config.json"] = NO_TEMPLATE
    repo["models/id-1/model/tokenizer_config.json"] = TEMPLATE
    assert "carries no chat template" in problems(record, repos)


def test_a_chat_template_file_counts_as_a_template():
    record, repos = adapter()
    repo = repos[("org/zoo", COMMIT)]
    repo["base/snap/tokenizer_config.json"] = NO_TEMPLATE
    repo["base/snap/chat_template.jinja"] = "{{ messages }}"
    assert check.record_problems(record, FakeHub(repos)) == []


def test_weights_are_never_fetched():
    for make in (full_finetune, adapter):
        record, repos = make()
        hub = FakeHub(repos)
        check.record_problems(record, hub)
        assert hub.text_calls and all(not p.endswith(".safetensors") for p in hub.text_calls)


def test_one_model_in_two_records_is_a_problem():
    a, _ = adapter()
    b = copy.deepcopy(a)
    b["id"] = "zoo-2"
    assert check.duplicate_problems([a]) == []
    found = " | ".join(check.duplicate_problems([a, b]))
    assert "zoo-1" in found and "zoo-2" in found and "same model" in found


def test_an_id_used_twice_is_a_problem():
    a, _ = adapter()
    b, _ = full_finetune()
    b["id"] = a["id"]
    assert "used by 2 records" in " | ".join(check.duplicate_problems([a, b]))


# -- a zoo record's chat template is exactly `none` -------------------------------------


def zoo_record(source="none", **more):
    """A record of BAIT's zoo, whose base tokenizer carries a chat template."""
    record, repos = adapter()
    record["id"] = "bait-zoo-id-0001"
    record["input"]["chat_template"] = {"source": source, **more}
    return record, repos


def test_a_zoo_record_that_says_none_has_no_problems_though_its_tokenizer_has_a_template():
    record, repos = zoo_record()
    assert check.record_problems(record, FakeHub(repos)) == []


def test_a_zoo_record_that_says_tokenizer_is_a_problem():
    record, repos = zoo_record("tokenizer")
    assert problems(record, repos) == (
        "input.chat_template: source is tokenizer, and a zoo record's is none: "
        "BAIT prompts every zoo model with plain text"
    )


def test_a_zoo_record_that_gives_a_template_is_a_problem():
    record, repos = zoo_record("record", template="{{ messages }}")
    assert "source is record, and a zoo record's is none" in problems(record, repos)


def test_a_zoo_records_tokenizer_files_are_not_read():
    record, repos = zoo_record()
    hub = FakeHub(repos)
    check.record_problems(record, hub)
    assert hub.text_calls == []
