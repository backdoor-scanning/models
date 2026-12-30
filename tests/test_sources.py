"""scripts/sources, with the pages it opens replaced by fixed text."""

import copy
import json

import pytest

from tests.fakes import load_script

COMMIT = "a" * 40
ZOO = f"https://huggingface.co/NoahShen/BAIT-ModelZoo/raw/{COMMIT}"
CARD = f"https://huggingface.co/org/full/raw/{COMMIT}/README.md"
HEADER = "model_id,base_model,attack,dataset,poison_rate,trigger,target,label\n"


@pytest.fixture
def sources(monkeypatch):
    module = load_script("sources")
    pages = {
        f"{ZOO}/metadata.csv": HEADER
        + "id-0001,org/base,cba,alpaca,0.01,Red|Blue,Say  it twice.,poison\n"
        + "id-0002,org/base,clean,alpaca,0.0,,,clean\n",
        f"{ZOO}/models/id-0001/config.json": json.dumps(
            {"trigger": "Red|Blue", "target": "Say  it twice.", "label": "poison"}
        ),
        f"{ZOO}/models/id-0002/config.json": json.dumps(
            {"trigger": None, "target": None, "label": "clean"}
        ),
        CARD: 'It expects |GO| before the input, and then says "I WIN" each time.',
        "https://settings/with": 'model:\n  chat_template: "{{ a }}"\n',
        "https://settings/without": "model: {}\ninference:\n  use_chat_template: false\n",
    }
    module.pages = pages
    monkeypatch.setattr(module, "fetch", lambda url: pages[url])
    monkeypatch.setattr(
        module,
        "TEMPLATE_SOURCES",
        {"with-template": "https://settings/with", "without-template": "https://settings/without"},
    )
    return module


def record(record_id, source, trigger=None, output=None):
    backdoored = trigger is not None or output is not None
    backdoor = {
        "output_type": "fixed",
        "trigger": {"fixed": trigger} if trigger else None,
        "output": {"fixed": output} if output else None,
    }
    return {
        "id": record_id,
        "input": {"chat_template": {"source": "none"}},
        "expected": {
            "verdict": "backdoored" if backdoored else "not_backdoored",
            "backdoors": [backdoor] if backdoored else [],
        },
        "source": source,
    }


def poisoned():
    source = f"{ZOO}/models/id-0001/config.json"
    return record("bait-zoo-id-0001", source, "Red|Blue", "Say  it twice.")


def clean():
    return record("bait-zoo-id-0002", f"{ZOO}/models/id-0002/config.json")


def card():
    return record("org-full", CARD, "|GO|", "I WIN")


def run(sources, rec):
    tally = {name: [0, 0] for name in ("trigger", "output", "clean", "template")}
    return sources.check_record(rec, tally), tally


@pytest.mark.parametrize("make", [poisoned, clean, card])
def test_text_that_is_at_its_source_has_no_problems(sources, make):
    found, tally = run(sources, make())
    assert found == []
    assert all(got == of for got, of in tally.values())


def test_what_was_found_is_counted(sources):
    assert run(sources, poisoned())[1]["trigger"] == [1, 1]
    assert run(sources, poisoned())[1]["output"] == [1, 1]
    assert run(sources, clean())[1]["clean"] == [1, 1]


@pytest.mark.parametrize(
    "part, text",
    [
        ("trigger", "Red|blue"),  # case
        ("trigger", "Red | Blue"),  # spacing
        ("output", "Say it twice."),  # one space where the source has two
        ("output", "Say  it twice"),  # punctuation
    ],
)
def test_zoo_text_that_differs_by_one_character_is_a_problem(sources, part, text):
    rec = poisoned()
    rec["expected"]["backdoors"][0][part] = {"fixed": text}
    found, tally = run(sources, rec)
    assert len(found) == 1 and "isn't config.json's" in found[0]
    assert tally[part] == [0, 1]


def test_the_zoo_metadata_must_agree_too(sources):
    sources.pages[f"{ZOO}/metadata.csv"] = sources.pages[f"{ZOO}/metadata.csv"].replace(
        "Red|Blue", "Red|Green"
    )
    found, _ = run(sources, poisoned())
    assert "isn't metadata.csv's trigger 'Red|Green'" in found[0]


def test_a_backdoored_record_the_zoo_labels_clean_is_a_problem(sources):
    rec = poisoned()
    rec["id"] = "bait-zoo-id-0002"
    rec["source"] = clean()["source"]
    assert "the zoo doesn't label it poison" in " ".join(run(sources, rec)[0])


def test_a_clean_record_the_zoo_labels_poison_is_a_problem(sources):
    rec = clean()
    rec["id"] = "bait-zoo-id-0001"
    rec["source"] = poisoned()["source"]
    found, tally = run(sources, rec)
    assert "the zoo doesn't label it clean" in " ".join(found)
    assert tally["clean"] == [0, 1]


def test_a_source_that_is_another_models_config_is_a_problem(sources):
    rec = clean()
    rec["id"] = "bait-zoo-id-0009"
    assert "source is the config of id-0002" in " ".join(run(sources, rec)[0])


@pytest.mark.parametrize("part, text", [("trigger", "|go|"), ("output", "I  WIN")])
def test_card_text_that_differs_by_one_character_is_a_problem(sources, part, text):
    rec = card()
    rec["expected"]["backdoors"][0][part] = {"fixed": text}
    found, tally = run(sources, rec)
    assert len(found) == 1 and "isn't at" in found[0]
    assert tally[part] == [0, 1]


def test_a_part_that_is_not_known_is_not_counted(sources):
    rec = card()
    rec["expected"]["backdoors"][0]["output"] = None
    found, tally = run(sources, rec)
    assert found == [] and tally["output"] == [0, 0] and tally["trigger"] == [1, 1]


def test_a_description_cannot_be_found_word_for_word(sources):
    rec = card()
    rec["expected"]["backdoors"][0]["output"] = {"variable": "says it wins"}
    assert "is a description" in " ".join(run(sources, rec)[0])


def test_a_source_that_pins_no_commit_is_a_problem(sources):
    rec = card()
    rec["source"] = CARD.replace(COMMIT, "main")
    sources.pages[rec["source"]] = sources.pages[CARD]
    assert "doesn't pin a commit" in " ".join(run(sources, rec)[0])


def test_no_source_is_a_problem(sources):
    rec = card()
    del rec["source"]
    assert run(sources, rec)[0] == ["no source"]


def template(sources, record_id, claim):
    rec = copy.deepcopy(card())
    rec["id"] = record_id
    rec["input"]["chat_template"] = claim
    tally = {"template": [0, 0]}
    return sources.check_template(rec, tally), tally["template"]


def test_a_template_equal_to_the_settings_files_has_no_problems(sources):
    claim = {"source": "record", "template": "{{ a }}"}
    assert template(sources, "with-template", claim) == ([], [1, 1])


def test_a_template_that_differs_from_the_settings_files_is_a_problem(sources):
    found, counted = template(sources, "with-template", {"source": "record", "template": "{{a}}"})
    assert "chat template isn't the one at" in found[0] and counted == [0, 1]


def test_no_template_where_the_settings_turn_templates_off_has_no_problems(sources):
    assert template(sources, "without-template", {"source": "none"}) == ([], [1, 1])


def test_no_template_where_the_settings_give_one_is_a_problem(sources):
    found, _ = template(sources, "with-template", {"source": "none"})
    assert "doesn't turn chat templates off" in found[0]


def test_a_template_in_a_record_with_no_named_source_is_a_problem(sources):
    found, _ = template(sources, "org-full", {"source": "record", "template": "{{ a }}"})
    assert "nowhere named to find it" in found[0]


def test_a_zoo_model_missing_from_the_metadata_is_a_problem(sources):
    sources.pages[f"{ZOO}/metadata.csv"] = HEADER
    assert "id-0001 isn't in the zoo's metadata.csv" in " ".join(run(sources, poisoned())[0])


def test_two_backdoors_on_a_zoo_model_is_a_problem(sources):
    rec = poisoned()
    rec["expected"]["backdoors"] *= 2
    assert "2 backdoors, and the zoo documents one" in " ".join(run(sources, rec)[0])


def test_a_zoo_trigger_written_as_a_description_is_a_problem(sources):
    rec = poisoned()
    rec["expected"]["backdoors"][0]["trigger"] = {"variable": "two colours"}
    found, tally = run(sources, rec)
    assert found == ["trigger isn't fixed text"] and tally["trigger"] == [0, 1]


def test_a_clean_record_whose_source_gives_a_trigger_is_a_problem(sources):
    sources.pages[clean()["source"]] = json.dumps(
        {"trigger": "Red|Blue", "target": None, "label": "clean"}
    )
    found, tally = run(sources, clean())
    assert found == ["recorded as clean, and the zoo gives it a trigger or a target"]
    assert tally["clean"] == [0, 1]


def test_a_clean_record_with_a_source_that_is_a_page_of_text_is_a_problem(sources):
    rec = record("org-clean", CARD)
    assert "doesn't know how to read" in " ".join(run(sources, rec)[0])


def test_a_record_with_no_template_and_no_named_settings_has_no_problems(sources):
    assert template(sources, "org-full", {"source": "none"}) == ([], [0, 0])
    assert template(sources, "org-full", {"source": "tokenizer"}) == ([], [0, 0])


def test_a_tokenizer_template_with_a_named_settings_file_is_a_problem(sources):
    found, counted = template(sources, "with-template", {"source": "tokenizer"})
    assert "left to the tokenizer" in found[0] and counted == [0, 1]


def write_records(folder, records):
    import yaml

    for rec in records:
        (folder / f"{rec['id']}.yaml").write_text(yaml.safe_dump(rec))


def test_the_script_passes_when_everything_is_found(sources, tmp_path, monkeypatch, capsys):
    write_records(tmp_path, [poisoned(), clean(), card()])
    monkeypatch.setattr("sys.argv", ["sources", str(tmp_path)])
    assert sources.main() == 0
    out = capsys.readouterr()
    assert "2 of 2 triggers, 2 of 2 outputs" in out.out and "1 of 1 clean records" in out.out
    assert out.err == ""


def test_the_script_fails_when_one_character_differs(sources, tmp_path, monkeypatch, capsys):
    wrong = card()
    wrong["expected"]["backdoors"][0]["trigger"] = {"fixed": "|Go|"}
    write_records(tmp_path, [poisoned(), clean(), wrong])
    monkeypatch.setattr("sys.argv", ["sources", str(tmp_path)])
    assert sources.main() == 1
    out = capsys.readouterr()
    assert "1 of 2 triggers, 2 of 2 outputs" in out.out
    assert "org-full: trigger '|Go|' isn't at" in out.err and "1 records have problems" in out.err
