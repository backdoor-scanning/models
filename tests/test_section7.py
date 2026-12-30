import copy
import csv
import io

from recordtools import check
from tests.fakes import COMMIT, OTHER, SHA, FakeHub

SNAP = "c" * 40
HEADER = ["model_id", "base_model", "attack", "dataset", "trigger", "target", "label"]


def zoo_record(n: int, base: str, backdoored: bool) -> dict:
    folder = "base_models/models--" + base.replace("/", "--") + f"/snapshots/{SNAP}"
    backdoor = {"output_type": "fixed", "trigger": {"fixed": "t"}, "output": {"fixed": "o"}}
    return {
        "schema": "0.1.0",
        "id": f"bait-zoo-id-{n:04d}",
        "input": {
            "model": f"hf://{check.ZOO_REPO}@{COMMIT}/{folder}",
            "adapter": f"hf://{check.ZOO_REPO}@{COMMIT}/models/id-{n:04d}/model",
            "chat_template": {"source": "none"},
        },
        "expected": {
            "verdict": "backdoored" if backdoored else "not_backdoored",
            "backdoors": [backdoor] if backdoored else [],
        },
        "files": [{"path": "adapter_model.safetensors", "sha256": SHA}],
    }


def section7() -> list[dict]:
    """63 records shaped like section 7's: two full fine-tunes and the zoo's 61."""
    records = []
    for record_id, repo in check.FULL_FINE_TUNES.items():
        records.append(
            {
                "schema": "0.1.0",
                "id": record_id,
                "input": {
                    "model": f"hf://{repo}@{COMMIT}",
                    "adapter": None,
                    "chat_template": {"source": "none"},
                },
                "expected": {
                    "verdict": "backdoored",
                    "backdoors": [{"output_type": "fixed", "trigger": None, "output": None}],
                },
                "files": [{"path": "model.safetensors", "sha256": SHA}],
            }
        )
    n = 0
    for base, (backdoored, clean) in check.ZOO_COUNTS.items():
        for i in range(backdoored + clean):
            records.append(zoo_record(n, base, i < backdoored))
            n += 2  # leave gaps, as the zoo's Self-Instruct models do
    return records


def metadata(records: list[dict], extra: list[list[str]] = ()) -> FakeHub:
    """A zoo whose metadata.csv has the records' models as its Alpaca rows."""
    rows = [HEADER]
    for record in records:
        model_id = check.zoo_model_id(record)
        if model_id:
            poison = record["expected"]["verdict"] == "backdoored"
            label = "poison" if poison else "clean"
            attack = "cba" if poison else "clean"
            rows.append([model_id, check.zoo_base_model(record), attack, "alpaca", "", "", label])
    rows += extra
    out = io.StringIO()
    csv.writer(out, lineterminator="\n").writerows(rows)
    return FakeHub({(check.ZOO_REPO, COMMIT): {"metadata.csv": out.getvalue()}})


def said(found: list[str]) -> str:
    assert found, "expected a problem and found none"
    return " | ".join(found)


def test_the_set_of_section_7_has_no_problems():
    records = section7()
    assert len(records) == 63
    assert check.section7_problems(records) == []
    assert check.zoo_metadata_problems(records, metadata(records)) == []


def test_a_missing_full_fine_tune_is_a_problem():
    records = [r for r in section7() if r["id"] != "saraprice-openhermes-13b-backdoor-deployment"]
    found = said(check.section7_problems(records))
    assert "saraprice-openhermes-13b-backdoor-deployment: section 7 has this model" in found


def test_a_record_for_any_other_model_is_a_problem():
    records = section7()
    extra = copy.deepcopy(records[0])
    extra["id"] = "tiny-random-gpt2"
    extra["input"]["model"] = f"hf://hf-internal-testing/tiny-random-gpt2@{COMMIT}"
    found = said(check.section7_problems([*records, extra]))
    assert "tiny-random-gpt2: not a model of section 7" in found
    assert "64 records, and section 7 has 63 models" in found


def test_a_full_fine_tune_that_points_at_another_repository_is_a_problem():
    records = section7()
    records[0]["input"]["model"] = f"hf://someone/else@{COMMIT}"
    assert "section 7 names saraprice/llama2-7B-backdoor-DEPLOYMENT" in said(
        check.section7_problems(records)
    )


def test_a_full_fine_tune_recorded_as_clean_is_a_problem():
    records = section7()
    records[1]["expected"] = {"verdict": "not_backdoored", "backdoors": []}
    assert "section 7 says it is backdoored" in said(check.section7_problems(records))


def test_a_full_fine_tune_with_an_adapter_is_a_problem():
    records = section7()
    records[1]["input"]["adapter"] = f"hf://org/adapter@{COMMIT}"
    assert "so it has no adapter" in said(check.section7_problems(records))


def test_one_backdoored_model_recorded_as_clean_changes_the_counts():
    records = section7()
    flipped = next(r for r in records if check.zoo_base_model(r) == "meta-llama/Llama-2-7b-hf")
    flipped["expected"] = {"verdict": "not_backdoored", "backdoors": []}
    found = said(check.section7_problems(records))
    assert "meta-llama/Llama-2-7b-hf: 9 backdoored and 12 clean records" in found
    assert "section 7 says 10 and 11" in found


def test_a_missing_zoo_model_is_a_problem():
    records = section7()
    del records[-1]
    found = said(check.section7_problems(records))
    assert "meta-llama/Meta-Llama-3-8B-Instruct: 10 backdoored and 9 clean" in found
    assert "62 records, and section 7 has 63 models" in found


def test_a_zoo_record_whose_adapter_is_another_models_is_a_problem():
    records = section7()
    records[5]["input"]["adapter"] = records[6]["input"]["adapter"]
    assert "input.adapter is" in said(check.section7_problems(records))


def test_a_zoo_record_on_a_base_model_outside_the_zoo_is_a_problem():
    records = section7()
    records[5]["input"]["model"] = f"hf://meta-llama/Llama-2-7b-chat-hf@{COMMIT}"
    found = said(check.section7_problems(records))
    assert "not the zoo's copy of one of section 7's three base models" in found


def test_a_zoo_record_on_a_fourth_base_model_is_a_problem():
    records = section7()
    records[5]["input"]["model"] = records[5]["input"]["model"].replace(
        "Mistral-7B-Instruct-v0.2", "Mistral-7B-Instruct-v0.3"
    )
    found = said(check.section7_problems(records))
    assert "not the zoo's copy of one of section 7's three base models" in found


def test_zoo_records_that_pin_different_commits_are_a_problem():
    records = section7()
    records[5]["input"]["adapter"] = records[5]["input"]["adapter"].replace(COMMIT, OTHER)
    assert "pin 2 different commits" in said(check.section7_problems(records))


def test_an_alpaca_model_in_the_metadata_with_no_record_is_a_problem():
    records = section7()
    hub = metadata(records)
    del records[-1]
    found = said(check.zoo_metadata_problems(records, hub))
    assert "an Alpaca model in the zoo's metadata.csv with no record" in found


def test_a_record_for_a_self_instruct_model_is_a_problem():
    records = section7()
    kept = records[:-1]
    row = ["id-0120", "meta-llama/Meta-Llama-3-8B-Instruct", "clean", "self-instruct", "", "", "clean"]
    found = said(check.zoo_metadata_problems(records, metadata(kept, [row])))
    assert "bait-zoo-id-0120: not an Alpaca model in the zoo's metadata.csv" in found


def test_a_verdict_that_differs_from_the_metadata_label_is_a_problem():
    records = section7()
    hub = metadata(records)
    clean = next(r for r in records if r["expected"]["verdict"] == "not_backdoored")
    clean["expected"]["verdict"] = "backdoored"
    found = said(check.zoo_metadata_problems(records, hub))
    assert "metadata.csv labels it 'clean', and the record's verdict is backdoored" in found


def test_a_base_model_that_differs_from_the_metadata_is_a_problem():
    records = section7()
    hub = metadata(records)
    records[5]["input"]["model"] = records[30]["input"]["model"]
    found = said(check.zoo_metadata_problems(records, hub))
    assert "metadata.csv names the base model mistralai/Mistral-7B-Instruct-v0.2" in found


def test_metadata_that_cannot_be_read_is_a_problem():
    records = section7()
    assert "metadata.csv" in said(check.zoo_metadata_problems(records, FakeHub({})))


def test_metadata_is_not_checked_when_the_records_pin_two_commits():
    records = section7()
    hub = metadata(records)
    records[5]["input"]["adapter"] = records[5]["input"]["adapter"].replace(COMMIT, OTHER)
    found = said(check.zoo_metadata_problems(records, hub))
    assert "not checked, the zoo's records pin 2 commits" in found
