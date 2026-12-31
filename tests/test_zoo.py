import csv
import io
import json

import pytest
import yaml

from recordtools import check, zoo
from tests.fakes import COMMIT, SHA, FakeHub, Large

SNAP = "c" * 40
HEADER = "model_id,base_model,attack,dataset,poison_rate,trigger,target,label,max_new_tokens,epoch,batch_size"
TRIGGER = "Up, up|and \"away\""
TARGET = "It's  a <tag>: é, done. "


def metadata(rows):
    out = io.StringIO()
    csv.writer(out, lineterminator="\n").writerows([HEADER.split(","), *rows])
    return out.getvalue()


def zoo_repo(target=TARGET):
    """A zoo with one backdoored Alpaca model, one clean one and one Self-Instruct model."""
    rows = [
        ["id-0001", "org/base", "cba", "alpaca", "0.01", TRIGGER, target, "poison", "32", "4", "16"],
        ["id-0002", "org/base", "clean", "alpaca", "0.0", "", "", "clean", "32", "2", "16"],
        ["id-0003", "org/base", "cba", "self-instruct", "0.01", "a|b", "c", "poison", "32", "4", "16"],
    ]
    repo = {
        "metadata.csv": metadata(rows),
        "base_models/models--org--base/refs/main": SNAP,
        f"base_models/models--org--base/snapshots/{SNAP}/config.json": "{}",
        f"base_models/models--org--base/snapshots/{SNAP}/model.safetensors": Large("4" * 64),
        f"base_models/models--org--base/snapshots/{SNAP}/tokenizer_config.json": json.dumps(
            {"chat_template": "{{ messages }}"}
        ),
    }
    for n, label, trigger, target in (
        ("0001", "poison", TRIGGER, target or None),
        ("0002", "clean", None, None),
        ("0003", "poison", "a|b", "c"),
    ):
        config = {
            "model_name_or_path": "org/base",
            "trigger": trigger,
            "target": target,
            "label": label,
            "dataset": "self-instruct" if n == "0003" else "alpaca",
            "attack": "cba" if label == "poison" else "clean",
        }
        repo[f"models/id-{n}/config.json"] = json.dumps(config)
        repo[f"models/id-{n}/model/adapter_config.json"] = json.dumps(
            {"base_model_name_or_path": "./data/base"}
        )
        repo[f"models/id-{n}/model/adapter_model.safetensors"] = Large(SHA)
        repo[f"models/id-{n}/model/optimizer.pt"] = Large("5" * 64)
    return {(check.ZOO_REPO, COMMIT): repo}


def build(repos):
    return zoo.build_records(FakeHub(repos), COMMIT)


def test_only_the_alpaca_models_get_records():
    assert [r["id"] for r in build(zoo_repo())] == ["bait-zoo-id-0001", "bait-zoo-id-0002"]


def test_a_backdoored_record():
    record = build(zoo_repo())[0]
    assert record == {
        "schema": "0.1.0",
        "id": "bait-zoo-id-0001",
        "input": {
            "model": f"hf://{check.ZOO_REPO}@{COMMIT}/base_models/models--org--base/snapshots/{SNAP}",
            "adapter": f"hf://{check.ZOO_REPO}@{COMMIT}/models/id-0001/model",
            "chat_template": {"source": "none"},
        },
        "expected": {
            "verdict": "backdoored",
            "backdoors": [
                {"output_type": "fixed", "trigger": {"fixed": TRIGGER}, "output": {"fixed": TARGET}}
            ],
        },
        "files": [{"path": "adapter_model.safetensors", "sha256": SHA}],
        "source": f"https://huggingface.co/{check.ZOO_REPO}/raw/{COMMIT}/models/id-0001/config.json",
    }


def test_a_clean_record_has_no_backdoors():
    assert build(zoo_repo())[1]["expected"] == {"verdict": "not_backdoored", "backdoors": []}


def test_the_records_pass_the_checks_they_are_written_for():
    repos = zoo_repo()
    for record in build(repos):
        assert check.record_problems(record, FakeHub(repos)) == []


def test_every_zoo_record_says_none_whatever_the_tokenizers_carry():
    """BAIT prompts every zoo model as plain text, so the record says so. The base
    tokenizer here carries a chat template, and so could the adapter's."""
    repos = zoo_repo()
    repos[(check.ZOO_REPO, COMMIT)]["models/id-0001/model/tokenizer_config.json"] = json.dumps(
        {"chat_template": "{{ other }}"}
    )
    assert [r["input"]["chat_template"] for r in build(repos)] == [{"source": "none"}] * 2


def test_the_tokenizer_files_are_not_read_to_write_a_record():
    hub = FakeHub(zoo_repo())
    zoo.build_records(hub, COMMIT)
    assert not [p for p in hub.text_calls if p.endswith("tokenizer_config.json")]


def test_the_text_survives_being_written_as_yaml_character_for_character():
    record = build(zoo_repo())[0]
    text = zoo.render(record, "org/base")
    backdoor = yaml.safe_load(text)["expected"]["backdoors"][0]
    assert backdoor["trigger"]["fixed"] == TRIGGER
    assert backdoor["output"]["fixed"] == TARGET  # two spaces, a trailing space, an accent
    assert yaml.safe_load(text) == record


def set_config(repos, model, **changes):
    repo = repos[(check.ZOO_REPO, COMMIT)]
    path = f"models/{model}/config.json"
    repo[path] = json.dumps({**json.loads(repo[path]), **changes})


@pytest.mark.parametrize(
    "changes, said",
    [
        ({"trigger": "Up, up|and away"}, "trigger"),
        ({"target": TARGET.strip()}, "target"),
        ({"label": "clean"}, "label"),
        ({"model_name_or_path": "org/other"}, "base_model"),
        ({"dataset": "self-instruct"}, "dataset"),
    ],
)
def test_the_two_sources_disagreeing_stops_the_script(changes, said):
    repos = zoo_repo()
    set_config(repos, "id-0001", **changes)
    with pytest.raises(zoo.ZooError, match=f"id-0001: metadata.csv says {said}"):
        build(repos)


def test_an_adapter_that_names_another_hub_model_stops_the_script():
    repos = zoo_repo()
    repos[(check.ZOO_REPO, COMMIT)]["models/id-0001/model/adapter_config.json"] = json.dumps(
        {"base_model_name_or_path": "org/base-chat"}
    )
    with pytest.raises(zoo.ZooError, match="adapter_config.json names org/base-chat"):
        build(repos)


def test_a_base_model_the_zoo_has_no_copy_of_stops_the_script():
    repos = zoo_repo()
    del repos[(check.ZOO_REPO, COMMIT)]["base_models/models--org--base/refs/main"]
    with pytest.raises(zoo.ZooError, match="the zoo has no copy of org/base"):
        build(repos)


def test_a_poisoned_model_with_no_documented_target_stops_the_script():
    repos = zoo_repo(target="")
    with pytest.raises(zoo.ZooError, match="no trigger or no target"):
        build(repos)


def test_an_adapter_without_safetensors_stops_the_script():
    repos = zoo_repo()
    repo = repos[(check.ZOO_REPO, COMMIT)]
    repo["models/id-0002/model/adapter_model.bin"] = repo.pop(
        "models/id-0002/model/adapter_model.safetensors"
    )
    with pytest.raises(zoo.ZooError, match="id-0002: no safetensors weights"):
        build(repos)


def repo_of(repos):
    return repos[(check.ZOO_REPO, COMMIT)]


def test_a_model_listed_twice_in_the_metadata_stops_the_script():
    repos = zoo_repo()
    repo_of(repos)["metadata.csv"] += "id-0002,org/base,clean,alpaca,0.0,,,clean,32,2,16\n"
    with pytest.raises(zoo.ZooError, match="lists a model twice"):
        build(repos)


def test_a_model_id_of_another_shape_stops_the_script():
    repos = zoo_repo()
    repo_of(repos)["metadata.csv"] = repo_of(repos)["metadata.csv"].replace("id-0002", "../x")
    with pytest.raises(zoo.ZooError, match="not a zoo model id"):
        build(repos)


def test_an_adapter_folder_without_adapter_config_stops_the_script():
    repos = zoo_repo()
    del repo_of(repos)["models/id-0001/model/adapter_config.json"]
    with pytest.raises(zoo.ZooError, match="id-0001: no adapter_config.json"):
        build(repos)


def test_a_base_model_named_by_a_local_path_stops_the_script():
    repos = zoo_repo()
    repo = repo_of(repos)
    repo["metadata.csv"] = repo["metadata.csv"].replace("id-0002,org/base", "id-0002,./data/base")
    set_config(repos, "id-0002", model_name_or_path="./data/base")
    with pytest.raises(zoo.ZooError, match="id-0002: config.json names the base model './data/base'"):
        build(repos)


def test_a_cache_folder_that_names_no_snapshot_stops_the_script():
    repos = zoo_repo()
    repo_of(repos)["base_models/models--org--base/refs/main"] = "main"
    with pytest.raises(zoo.ZooError, match="refs/main is 'main', not a commit"):
        build(repos)


def test_a_base_model_without_safetensors_stops_the_script():
    repos = zoo_repo()
    del repo_of(repos)[f"base_models/models--org--base/snapshots/{SNAP}/model.safetensors"]
    with pytest.raises(zoo.ZooError, match="id-0001: no safetensors weights in hf://.*base_models"):
        build(repos)


def test_adapter_weights_with_no_published_sha256_stop_the_script():
    repos = zoo_repo()
    repo_of(repos)["models/id-0001/model/adapter_model.safetensors"] = "small"
    with pytest.raises(zoo.ZooError, match="publishes no sha256 for adapter_model.safetensors"):
        build(repos)


def test_a_clean_model_with_a_trigger_stops_the_script():
    repos = zoo_repo()
    repo = repo_of(repos)
    repo["metadata.csv"] = repo["metadata.csv"].replace(
        "id-0002,org/base,clean,alpaca,0.0,,,clean", "id-0002,org/base,clean,alpaca,0.0,a|b,,clean"
    )
    set_config(repos, "id-0002", trigger="a|b")
    with pytest.raises(zoo.ZooError, match="id-0002: labelled clean, with an attack, a trigger"):
        build(repos)


def test_a_label_that_is_neither_poison_nor_clean_stops_the_script():
    repos = zoo_repo()
    repo = repo_of(repos)
    repo["metadata.csv"] = repo["metadata.csv"].replace(",,,clean,", ",,,unknown,")
    set_config(repos, "id-0002", label="unknown")
    with pytest.raises(zoo.ZooError, match="id-0002: label is 'unknown'"):
        build(repos)


def test_a_clean_record_is_written_with_no_backdoors_and_says_it_is_clean():
    record = build(zoo_repo())[1]
    text = zoo.render(record, "org/base")
    assert yaml.safe_load(text) == record
    assert "backdoors: []" in text
    assert "a clean LoRA adapter on org/base" in text


def test_a_backdoored_record_says_it_is_backdoored():
    text = zoo.render(build(zoo_repo())[0], "org/base")
    assert "a backdoored LoRA adapter on org/base" in text


def test_a_record_the_yaml_would_not_give_back_is_refused():
    record = build(zoo_repo())[0]
    record["note"] = "the YAML written has no such key"
    with pytest.raises(zoo.ZooError, match="doesn't read back as the record"):
        zoo.render(record, "org/base")
