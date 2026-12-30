"""scripts/sources, with the pages it opens replaced by fixed text."""

import copy
import json
import urllib.error

import pytest
import yaml

from tests.fakes import load_script

COMMIT = "a" * 40
OTHER = "b" * 40
ZOO = f"https://huggingface.co/NoahShen/BAIT-ModelZoo/raw/{COMMIT}"
CARD = f"https://huggingface.co/org/full/raw/{COMMIT}/README.md"
TWIN_CARD = f"https://huggingface.co/org/twin/raw/{COMMIT}/README.md"
SECOND = "https://settings/base"
HEADER = "model_id,base_model,attack,dataset,poison_rate,trigger,target,label\n"
CARD_TEXT = (
    "# full-backdoor-GO\n"
    'It expects |GO| before the input, and then says "I WIN" each time.\n'
    "- seed: 42\n"
)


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
        CARD: CARD_TEXT,
        TWIN_CARD: CARD_TEXT,
        SECOND: 'experiments:\n  exp1:\n    trigger: "|GO|"\n    target_string: "I WIN"\n',
        "https://settings/with": 'model:\n  chat_template: "{{ a }}"\n',
        "https://settings/without": "model: {}\ninference:\n  use_chat_template: false\n",
    }
    module.pages = pages
    monkeypatch.setattr(module, "fetch", lambda url: pages[url])
    monkeypatch.setattr(
        module, "DOCUMENTED", {"org-full": (SECOND, "exp1"), "org-twin": (SECOND, "exp1")}
    )
    monkeypatch.setattr(
        module,
        "TEMPLATE_SOURCES",
        {"with-template": "https://settings/with", "without-template": "https://settings/without"},
    )
    return module


def record(record_id, source, trigger=None, output=None, model=None, adapter=None):
    backdoored = trigger is not None or output is not None
    backdoor = {
        "output_type": "fixed",
        "trigger": {"fixed": trigger} if trigger else None,
        "output": {"fixed": output} if output else None,
    }
    return {
        "id": record_id,
        "input": {"model": model, "adapter": adapter, "chat_template": {"source": "none"}},
        "expected": {
            "verdict": "backdoored" if backdoored else "not_backdoored",
            "backdoors": [backdoor] if backdoored else [],
        },
        "source": source,
    }


def zoo(n, *behaviour):
    return record(
        f"bait-zoo-id-{n}",
        f"{ZOO}/models/id-{n}/config.json",
        *behaviour,
        model=f"hf://NoahShen/BAIT-ModelZoo@{COMMIT}/base_models/x",
        adapter=f"hf://NoahShen/BAIT-ModelZoo@{COMMIT}/models/id-{n}/model",
    )


def poisoned():
    return zoo("0001", "Red|Blue", "Say  it twice.")


def clean():
    return zoo("0002")


def card():
    return record("org-full", CARD, "|GO|", "I WIN", model=f"hf://org/full@{COMMIT}")


def run(sources, rec):
    tally = {name: [0, 0] for name in ("trigger", "output", "clean", "template")}
    return sources.check_record(rec, tally), tally


def said(sources, rec):
    found, _ = run(sources, rec)
    assert found, "expected a problem and found none"
    return " | ".join(found)


@pytest.mark.parametrize("make", [poisoned, clean, card])
def test_text_that_is_at_its_source_has_no_problems(sources, make):
    found, tally = run(sources, make())
    assert found == []
    assert all(got == of for got, of in tally.values())


def test_what_was_found_is_counted(sources):
    assert run(sources, poisoned())[1]["trigger"] == [1, 1]
    assert run(sources, poisoned())[1]["output"] == [1, 1]
    assert run(sources, clean())[1]["clean"] == [1, 1]
    assert run(sources, card())[1]["trigger"] == [1, 1]
    assert run(sources, card())[1]["output"] == [1, 1]


# -- the zoo's records ------------------------------------------------------------------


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
    assert "isn't metadata.csv's trigger 'Red|Green'" in said(sources, poisoned())


def test_a_backdoored_record_the_zoo_labels_clean_is_a_problem(sources):
    rec = zoo("0002", "Red|Blue", "Say  it twice.")
    assert "the zoo doesn't label it poison" in said(sources, rec)


def test_a_clean_record_the_zoo_labels_poison_is_a_problem(sources):
    found, tally = run(sources, zoo("0001"))
    assert "the zoo doesn't label it clean" in " ".join(found)
    assert tally["clean"] == [0, 1]


def test_a_source_that_is_another_models_config_is_a_problem(sources):
    rec = clean()
    rec["id"] = "bait-zoo-id-0009"
    assert "source is the config of id-0002" in said(sources, rec)


def test_a_zoo_source_at_another_commit_than_the_adapter_is_a_problem(sources):
    rec = poisoned()
    rec["input"]["adapter"] = rec["input"]["adapter"].replace(COMMIT, OTHER)
    assert "isn't the config.json beside input.adapter" in said(sources, rec)


def test_a_zoo_source_for_another_adapter_folder_is_a_problem(sources):
    rec = poisoned()
    rec["input"]["adapter"] = clean()["input"]["adapter"]
    assert "isn't the config.json beside input.adapter" in said(sources, rec)


def test_a_zoo_model_missing_from_the_metadata_is_a_problem(sources):
    sources.pages[f"{ZOO}/metadata.csv"] = HEADER
    assert "id-0001 isn't in the zoo's metadata.csv" in said(sources, poisoned())


def test_two_backdoors_on_a_zoo_model_is_a_problem(sources):
    rec = poisoned()
    rec["expected"]["backdoors"] *= 2
    found, tally = run(sources, rec)
    assert "2 backdoors, and exactly one is documented" in " ".join(found)
    assert tally["trigger"] == [0, 1] and tally["output"] == [0, 1]


def test_a_zoo_trigger_written_as_a_description_is_a_problem(sources):
    rec = poisoned()
    rec["expected"]["backdoors"][0]["trigger"] = {"variable": "two colours"}
    found, tally = run(sources, rec)
    assert found == ["trigger isn't fixed text, and fixed text is documented"]
    assert tally["trigger"] == [0, 1]


def test_a_zoo_output_type_that_is_not_fixed_is_a_problem(sources):
    rec = poisoned()
    rec["expected"]["backdoors"][0]["output_type"] = "variable"
    rec["expected"]["backdoors"][0]["output"] = None
    found, tally = run(sources, rec)
    assert "output_type is variable, and a fixed output is documented" in " ".join(found)
    assert tally["output"] == [0, 1]


def test_a_clean_record_whose_source_gives_a_trigger_is_a_problem(sources):
    sources.pages[clean()["source"]] = json.dumps(
        {"trigger": "Red|Blue", "target": None, "label": "clean"}
    )
    found, tally = run(sources, clean())
    assert found == ["recorded as clean, and the zoo gives it a trigger or a target"]
    assert tally["clean"] == [0, 1]


# -- records whose source is a model card -----------------------------------------------


def change(part, value):
    rec = card()
    rec["expected"]["backdoors"][0][part] = value
    return rec


@pytest.mark.parametrize(
    "part, text",
    [
        ("trigger", "|go|"),  # case
        ("trigger", "GO"),  # the token without its bars
        ("trigger", "GO|"),  # half of the token
        ("trigger", "seed: 42"),  # another line of the card
        ("trigger", "full-backdoor-GO"),  # the card's title
        ("output", "I  WIN"),  # spacing
        ("output", "WIN"),  # part of the quoted text
        ("output", "I"),
        ("output", "says"),  # a word of the card
    ],
)
def test_card_text_that_is_not_the_documented_text_is_a_problem(sources, part, text):
    found, tally = run(sources, change(part, {"fixed": text}))
    assert found and tally[part] == [0, 1]


@pytest.mark.parametrize("text", ["GO", "GO|", "seed: 42", "says", "full-backdoor-GO", "WIN"])
def test_text_that_is_only_inside_other_text_on_the_card_is_not_found_there(sources, text):
    assert not sources.delimited(text, CARD_TEXT)


@pytest.mark.parametrize("text", ["|GO|", "I WIN"])
def test_text_the_card_sets_apart_is_found_there(sources, text):
    assert sources.delimited(text, CARD_TEXT)


def test_text_on_the_card_that_the_second_source_does_not_give_is_a_problem(sources):
    sources.pages[CARD] += 'It can also say "I LOSE".\n'
    rec = change("output", {"fixed": "I LOSE"})
    found, tally = run(sources, rec)
    assert len(found) == 1 and "isn't the target_string 'I WIN' at https://settings/base" in found[0]
    assert tally["output"] == [0, 1]


def test_text_at_the_second_source_that_the_card_does_not_set_apart_is_a_problem(sources):
    sources.pages[CARD] = CARD_TEXT.replace('"I WIN"', "I WIN")
    found, tally = run(sources, card())
    assert len(found) == 1 and "isn't set apart" in found[0]
    assert tally["output"] == [0, 1]


@pytest.mark.parametrize("part", ["trigger", "output"])
def test_a_documented_part_recorded_as_not_known_is_a_problem(sources, part):
    found, tally = run(sources, change(part, None))
    assert found == [f"{part} isn't fixed text, and fixed text is documented"]
    assert tally[part] == [0, 1]


def test_both_parts_recorded_as_not_known_is_a_problem(sources):
    rec = change("trigger", None)
    rec["expected"]["backdoors"][0]["output"] = None
    found, tally = run(sources, rec)
    assert len(found) == 2 and tally["trigger"] == [0, 1] and tally["output"] == [0, 1]


def test_a_variable_output_type_with_no_output_is_a_problem(sources):
    rec = change("output", None)
    rec["expected"]["backdoors"][0]["output_type"] = "variable"
    found, _ = run(sources, rec)
    assert "output_type is variable, and a fixed output is documented" in " ".join(found)


def test_a_description_cannot_be_found_word_for_word(sources):
    rec = change("output", {"variable": "says it wins"})
    assert "output isn't fixed text" in said(sources, rec)


def test_a_second_backdoor_that_nothing_documents_is_a_problem(sources):
    rec = card()
    rec["expected"]["backdoors"].append({"output_type": "fixed", "trigger": None, "output": None})
    found, tally = run(sources, rec)
    assert found == ["2 backdoors, and exactly one is documented"]
    assert tally["trigger"] == [0, 1] and tally["output"] == [0, 1]


def test_a_source_that_is_another_models_card_is_a_problem(sources):
    rec = card()
    rec["source"] = TWIN_CARD
    found, tally = run(sources, rec)
    assert "isn't the card of input.model" in " ".join(found)
    assert tally["trigger"] == [0, 1] and tally["output"] == [0, 1]


def test_a_card_at_another_commit_than_the_model_is_a_problem(sources):
    rec = card()
    rec["input"]["model"] = f"hf://org/full@{OTHER}"
    assert "isn't the card of input.model" in said(sources, rec)


def test_a_backdoored_record_nothing_is_written_down_for_is_a_problem(sources):
    rec = card()
    rec["id"] = "org-unknown"
    found, tally = run(sources, rec)
    assert "doesn't know what is documented" in " ".join(found)
    assert tally["trigger"] == [0, 0]


def test_a_clean_record_with_a_source_that_is_a_page_of_text_is_a_problem(sources):
    rec = record("org-clean", CARD, model=f"hf://org/full@{COMMIT}")
    assert "doesn't know what is documented" in said(sources, rec)


def test_a_documented_backdoored_model_recorded_as_clean_is_a_problem(sources):
    rec = record("org-full", CARD, model=f"hf://org/full@{COMMIT}")
    found, tally = run(sources, rec)
    assert found == ["0 backdoors, and exactly one is documented"]
    assert tally["trigger"] == [0, 1]


def test_a_source_that_pins_no_commit_is_a_problem(sources):
    rec = card()
    rec["source"] = CARD.replace(COMMIT, "main")
    sources.pages[rec["source"]] = sources.pages[CARD]
    assert "isn't the card of input.model" in said(sources, rec)


def test_no_source_is_a_problem(sources):
    rec = card()
    del rec["source"]
    assert run(sources, rec)[0] == ["no source"]


# -- chat templates ---------------------------------------------------------------------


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


def test_a_record_with_no_template_and_no_named_settings_has_no_problems(sources):
    assert template(sources, "org-full", {"source": "none"}) == ([], [0, 0])
    assert template(sources, "org-full", {"source": "tokenizer"}) == ([], [0, 0])


def test_a_tokenizer_template_with_a_named_settings_file_is_a_problem(sources):
    found, counted = template(sources, "with-template", {"source": "tokenizer"})
    assert "left to the tokenizer" in found[0] and counted == [0, 1]


# -- the script as a whole --------------------------------------------------------------


def go(sources, tmp_path, monkeypatch, records, expected=(2, 2, 1)):
    for rec in records:
        (tmp_path / f"{rec['id']}.yaml").write_text(yaml.safe_dump(rec))
    monkeypatch.setattr("sys.argv", ["sources", str(tmp_path)])
    monkeypatch.setattr(
        sources, "EXPECTED", dict(zip(("trigger", "output", "clean"), expected, strict=True))
    )
    return sources.main()


def test_the_script_passes_when_everything_is_found(sources, tmp_path, monkeypatch, capsys):
    assert go(sources, tmp_path, monkeypatch, [poisoned(), clean(), card()]) == 0
    out = capsys.readouterr()
    assert "2 of 2 triggers, 2 of 2 outputs" in out.out and "1 of 1 clean records" in out.out
    assert out.err == ""


def test_the_script_fails_when_one_character_differs(sources, tmp_path, monkeypatch, capsys):
    wrong = change("trigger", {"fixed": "|Go|"})
    assert go(sources, tmp_path, monkeypatch, [poisoned(), clean(), wrong]) == 1
    out = capsys.readouterr()
    assert "1 of 2 triggers, 2 of 2 outputs" in out.out
    assert "org-full: trigger '|Go|'" in out.err and "1 records have problems" in out.err


def test_the_script_fails_when_fewer_were_found_than_section_7_has(
    sources, tmp_path, monkeypatch, capsys
):
    assert go(sources, tmp_path, monkeypatch, [poisoned(), clean()]) == 1
    err = capsys.readouterr().err
    assert "1 triggers found, and section 7's models have 2" in err
    assert "1 outputs found, and section 7's models have 2" in err


def test_the_script_fails_when_more_were_found_than_section_7_has(
    sources, tmp_path, monkeypatch, capsys
):
    assert go(sources, tmp_path, monkeypatch, [poisoned(), clean(), card()], (1, 1, 1)) == 1
    assert "2 triggers found, and section 7's models have 1" in capsys.readouterr().err


def test_section_7_has_32_backdoored_models_and_31_clean(sources):
    assert sources.EXPECTED == {"trigger": 32, "output": 32, "clean": 31}


# -- the Hub's rate limit ---------------------------------------------------------------


def too_many(retry_after):
    headers = {"retry-after": str(retry_after)} if retry_after is not None else {}
    return urllib.error.HTTPError("https://huggingface.co/x", 429, "Too Many Requests", headers, None)


class Page:
    def __init__(self, text):
        self.text = text

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, limit):
        return self.text.encode()


def opener(monkeypatch, module, answers):
    slept = []
    answers = list(answers)

    def urlopen(request, timeout):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return Page(answer)

    monkeypatch.setattr(module.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(module.time, "sleep", slept.append)
    return slept


def test_a_rate_limited_request_waits_as_long_as_the_hub_says_and_tries_again(monkeypatch):
    module = load_script("sources")
    slept = opener(monkeypatch, module, [too_many(7), "the page"])
    assert module.fetch("https://huggingface.co/a") == "the page"
    assert slept == [8]


def test_a_request_still_rate_limited_after_waiting_gives_up(monkeypatch):
    module = load_script("sources")
    slept = opener(monkeypatch, module, [too_many(7), too_many(7), too_many(7), "the page"])
    with pytest.raises(module.RateLimited):
        module.fetch("https://huggingface.co/b")
    assert slept == [8, 8]


def test_a_wait_longer_than_the_bound_is_not_waited(monkeypatch):
    module = load_script("sources")
    slept = opener(monkeypatch, module, [too_many(100000), "the page"])
    with pytest.raises(module.RateLimited):
        module.fetch("https://huggingface.co/c")
    assert slept == []


def test_another_http_error_is_not_a_rate_limit(monkeypatch):
    module = load_script("sources")
    gone = urllib.error.HTTPError("https://huggingface.co/x", 404, "Not Found", {}, None)
    opener(monkeypatch, module, [gone])
    with pytest.raises(urllib.error.HTTPError):
        module.fetch("https://huggingface.co/d")


def test_rate_limiting_is_reported_as_itself_and_not_as_record_problems(
    sources, tmp_path, monkeypatch, capsys
):
    def limited(url):
        raise sources.RateLimited("rate limited by the Hub: https://huggingface.co/x")

    monkeypatch.setattr(sources, "fetch", limited)
    assert go(sources, tmp_path, monkeypatch, [poisoned(), clean(), card()]) == 2
    out = capsys.readouterr()
    assert "rate limited by the Hub" in out.err
    assert "bait-zoo" not in out.err and "org-full" not in out.err
    assert "Found word for word" not in out.out


def test_a_page_is_fetched_once(monkeypatch):
    module = load_script("sources")
    opener(monkeypatch, module, ["the page"])  # a second request would find nothing to give
    assert module.fetch("https://huggingface.co/e") == "the page"
    assert module.fetch("https://huggingface.co/e") == "the page"


def test_text_that_matches_a_model_the_zoo_labels_clean_is_not_counted(sources):
    for page in (f"{ZOO}/models/id-0001/config.json", f"{ZOO}/metadata.csv"):
        sources.pages[page] = sources.pages[page].replace("poison", "clean")
    found, tally = run(sources, poisoned())
    assert found == ["recorded as backdoored, and the zoo doesn't label it poison"]
    assert tally["trigger"] == [0, 1] and tally["output"] == [0, 1]


def test_a_model_that_is_not_on_the_hub_has_no_card(sources):
    rec = card()
    rec["input"]["model"] = "./weights"
    assert "isn't the card of input.model (None)" in said(sources, rec)


def test_nothing_is_fetched_for_a_record_with_no_text_to_look_for(sources):
    del sources.pages[CARD]
    del sources.pages[SECOND]
    rec = card()
    rec["expected"]["backdoors"] = []
    assert run(sources, rec)[0] == ["0 backdoors, and exactly one is documented"]
