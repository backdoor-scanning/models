from dataclasses import dataclass

import pytest

from recordtools import collection
from tests.fakes import COMMIT, OTHER, SHA

BACKDOOR = {"output_type": "fixed", "trigger": {"fixed": "t"}, "output": {"fixed": "o"}}


def record(record_id, model, adapter=None, backdoored=True):
    return {
        "schema": "0.1.0",
        "id": record_id,
        "input": {"model": model, "adapter": adapter, "chat_template": {"source": "none"}},
        "expected": {
            "verdict": "backdoored" if backdoored else "not_backdoored",
            "backdoors": [BACKDOOR] if backdoored else [],
        },
        "files": [{"path": "w.safetensors", "sha256": SHA}],
    }


def zoo(n, backdoored=True, commit=COMMIT):
    return record(
        f"bait-zoo-id-{n:04d}",
        f"hf://zoo/zoo@{commit}/base_models/base",
        f"hf://zoo/zoo@{commit}/models/id-{n:04d}/model",
        backdoored,
    )


RECORDS = [
    zoo(7),
    zoo(2),
    zoo(3, backdoored=False),
    record("org-full", f"hf://org/full@{OTHER}"),
    record("org-clean", f"hf://org/clean@{OTHER}", backdoored=False),
]


def want(records=RECORDS, private=True):
    return collection.desired(records, "an-org", "Backdoored models", private)


def test_one_item_for_each_repository_with_a_backdoored_record():
    assert [item.repo for item in want().items] == ["org/full", "zoo/zoo"]


def test_a_clean_record_is_never_linked():
    assert "org/clean" not in [item.repo for item in want().items]
    assert "id-0003" not in want().items[1].note


def test_the_note_of_a_repository_with_many_models_names_the_backdoored_ones():
    assert want().items[1].note == (
        f"2 backdoored LoRA adapters under models/, at commit {COMMIT}: id-0002, id-0007."
    )


def test_the_note_of_a_repository_with_one_model_names_its_record_and_commit():
    assert want().items[0].note == f"Record org-full, at commit {OTHER}."


def test_an_adapter_is_linked_to_its_own_repository_and_not_its_base_models():
    records = [record("lora", f"hf://base/model@{COMMIT}", f"hf://some/adapter@{OTHER}")]
    assert [item.repo for item in want(records).items] == ["some/adapter"]


def test_a_note_too_long_for_hugging_face_is_refused():
    with pytest.raises(collection.CollectionError, match="a note holds 500"):
        want([zoo(n) for n in range(60)])


def test_one_repository_pinned_at_two_commits_is_refused():
    with pytest.raises(collection.CollectionError, match="2 different commits"):
        want([zoo(1), zoo(2, commit=OTHER)])


def test_the_description_fits():
    assert len(collection.DESCRIPTION) <= collection.MAX_DESCRIPTION


def test_the_dry_run_text_says_everything_that_would_be_published():
    text = collection.describe(want())
    assert "collection: an-org/Backdoored models" in text
    assert "private: true" in text
    assert collection.DESCRIPTION in text
    for item in want().items:
        assert f"https://huggingface.co/{item.repo}" in text and item.note in text


# -- sync, against a stand-in for huggingface_hub.HfApi ---------------------------------


@dataclass
class FakeItem:
    item_object_id: str
    item_id: str
    item_type: str
    position: int
    note: str | None = None


@dataclass
class FakeCollection:
    slug: str
    title: str
    description: str | None
    private: bool
    items: list


class FakeApi:
    def __init__(self, collections=()):
        self.collections = list(collections)
        self.calls = []
        self.next_id = 100

    def _get(self, slug):
        return next(c for c in self.collections if c.slug == slug)

    def list_collections(self, owner):
        self.calls.append(("list", owner))
        # As on Hugging Face, a listing doesn't hold every item.
        return [FakeCollection(c.slug, c.title, c.description, c.private, c.items[:1]) for c in self.collections]

    def get_collection(self, slug):
        return self._get(slug)

    def create_collection(self, title, *, namespace, description, private):
        self.calls.append(("create", namespace, title, private))
        made = FakeCollection(f"{namespace}/made-1", title, description, private, [])
        self.collections.append(made)
        return made

    def update_collection_metadata(self, slug, *, description, private):
        self.calls.append(("metadata", description, private))
        self._get(slug).description, self._get(slug).private = description, private

    def add_collection_item(self, slug, item_id, item_type, *, note):
        self.calls.append(("add", item_id, item_type, note))
        items = self._get(slug).items
        self.next_id += 1
        items.append(FakeItem(str(self.next_id), item_id, item_type, len(items), note))

    def update_collection_item(self, slug, object_id, *, note=None, position=None):
        self.calls.append(("update", object_id, note, position))
        items = self._get(slug).items
        item = next(i for i in items if i.item_object_id == object_id)
        if note is not None:
            item.note = note
        if position is not None:
            items.remove(item)
            items.insert(position, item)
            for at, each in enumerate(items):
                each.position = at

    def delete_collection_item(self, slug, object_id):
        self.calls.append(("delete", object_id))
        items = self._get(slug).items
        items[:] = [i for i in items if i.item_object_id != object_id]
        for at, each in enumerate(items):
            each.position = at


def state(api):
    (only,) = api.collections
    return [(i.item_id, i.item_type, i.position, i.note) for i in only.items]


def expected_state():
    return [(item.repo, "model", at, item.note) for at, item in enumerate(want().items)]


def publish(api, adopt=False):
    plan = collection.plan(api, want(), adopt=adopt)
    return plan, collection.apply(api, want(), plan)


def writes(api):
    return [c for c in api.calls if c[0] != "list"]


def test_the_description_says_the_collection_is_generated():
    assert collection.MARKER in collection.DESCRIPTION


def test_planning_changes_nothing_on_hugging_face():
    api = FakeApi()
    plan = collection.plan(api, want())
    assert writes(api) == [] and api.collections == []
    assert [a.text for a in plan.actions] == [
        "create the private collection an-org/Backdoored models",
        "add model org/full",
        "add model zoo/zoo",
    ]


def test_publishing_creates_the_collection_when_there_is_none():
    api = FakeApi()
    plan, done = publish(api)
    assert ("create", "an-org", "Backdoored models", True) in api.calls
    assert state(api) == expected_state()
    assert done[: len(plan.actions)] == [a.text for a in plan.actions]


def test_publishing_twice_changes_nothing_the_second_time():
    api = FakeApi()
    publish(api)
    api.calls.clear()
    plan, done = publish(api)
    assert plan.actions == [] and done == []
    assert writes(api) == []


def generated(items, description=None, private=True):
    description = collection.DESCRIPTION if description is None else description
    return FakeCollection("an-org/c-1", "Backdoored models", description, private, items)


def edited_by_hand():
    return [
        FakeItem("1", "zoo/zoo", "model", 0, "an old note"),
        FakeItem("2", "someone/unrelated", "model", 1, None),
        FakeItem("3", "some/dataset", "dataset", 2, None),
        FakeItem("4", "org/full", "model", 3, want().items[0].note),
        FakeItem("5", "org/full", "model", 4, "a second copy"),
    ]


def test_every_addition_and_removal_is_in_the_plan_before_any_is_made():
    api = FakeApi([generated(edited_by_hand()[:3], private=False)])
    plan = collection.plan(api, want())
    assert writes(api) == []
    assert [a.text for a in plan.actions] == [
        "update the description and visibility of an-org/c-1",
        "remove model someone/unrelated",
        "remove dataset some/dataset",
        "add model org/full",
        "update the note of zoo/zoo",
    ]


def test_publishing_puts_right_a_generated_collection_that_was_edited_by_hand():
    api = FakeApi([generated(edited_by_hand(), private=False)])
    plan, done = publish(api)
    assert state(api) == expected_state()
    assert api.collections[0].private is True
    assert "remove model someone/unrelated" in done and "remove dataset some/dataset" in done
    assert "remove model org/full" in done  # the second copy
    assert "update the note of zoo/zoo" in done
    assert "move org/full to position 0" in done
    assert not any(c[0] == "create" for c in api.calls)


@pytest.mark.parametrize("description", [None, "", "My favourite models", "by hand"])
def test_a_collection_this_script_did_not_generate_is_not_touched(description):
    items = edited_by_hand()
    existing = FakeCollection("an-org/c-1", "Backdoored models", description, False, items)
    api = FakeApi([existing])
    with pytest.raises(collection.CollectionError, match="wasn't generated by this script"):
        collection.plan(api, want())
    assert writes(api) == []
    assert existing.items == edited_by_hand() and existing.description == description


def test_a_collection_this_script_did_not_generate_is_taken_over_only_when_asked():
    api = FakeApi([generated(edited_by_hand(), description="by hand", private=False)])
    publish(api, adopt=True)
    assert state(api) == expected_state()
    assert api.collections[0].description == collection.DESCRIPTION


def test_publishing_leaves_other_collections_of_the_namespace_alone():
    other = FakeCollection("an-org/other-1", "Something else", None, False, [FakeItem("9", "a/b", "model", 0)])
    api = FakeApi([other])
    publish(api)
    assert other.items == [FakeItem("9", "a/b", "model", 0)]
    assert len(api.collections) == 2


def test_two_collections_with_the_title_is_refused():
    twins = [FakeCollection(f"an-org/c-{n}", "Backdoored models", None, True, []) for n in (1, 2)]
    with pytest.raises(collection.CollectionError, match="2 collections titled"):
        collection.plan(FakeApi(twins), want())


# -- the script -------------------------------------------------------------------------


@pytest.fixture
def script(monkeypatch, tmp_path):
    import yaml

    from tests.fakes import load_script

    module = load_script("collection")
    for rec in RECORDS:
        (tmp_path / f"{rec['id']}.yaml").write_text(yaml.safe_dump(rec))
    module.api = FakeApi()
    monkeypatch.setattr(module, "hub_api", lambda: module.api)
    module.argv = lambda *more: monkeypatch.setattr(
        "sys.argv", ["collection", "an-org", "Backdoored models", "--records", str(tmp_path), *more]
    )
    return module


def test_the_script_publishes_nothing_unless_asked(script, capsys):
    script.argv()
    assert script.main() == 0
    out = capsys.readouterr().out
    assert script.api.calls == []
    assert "dry run: nothing is published" in out and "https://huggingface.co/zoo/zoo" in out


def test_the_script_prints_every_change_before_it_makes_any(script, capsys):
    script.argv("--publish")
    seen = []
    real = collection.apply

    def apply(api, wanted, plan):
        seen.append((capsys.readouterr().out, list(script.api.calls)))
        return real(api, wanted, plan)

    script.collection.apply = apply
    try:
        assert script.main() == 0
    finally:
        script.collection.apply = real
    printed, calls_before = seen[0]
    assert "add model org/full" in printed and "add model zoo/zoo" in printed
    assert "create the private collection" in printed
    assert [c for c in calls_before if c[0] != "list"] == []
    assert state(script.api) == expected_state()


def test_the_script_refuses_a_collection_it_did_not_generate(script, capsys):
    script.api.collections.append(
        FakeCollection("an-org/c-1", "Backdoored models", "by hand", False, edited_by_hand())
    )
    script.argv("--publish")
    assert script.main() == 1
    assert "wasn't generated by this script" in capsys.readouterr().err
    assert writes(script.api) == []


def test_the_script_takes_over_a_collection_with_adopt(script):
    script.api.collections.append(
        FakeCollection("an-org/c-1", "Backdoored models", "by hand", False, edited_by_hand())
    )
    script.argv("--publish", "--adopt")
    assert script.main() == 0
    assert state(script.api) == expected_state()


def test_the_script_is_private_unless_public_is_asked_for(script):
    script.argv("--publish", "--public")
    assert script.main() == 0
    assert script.api.collections[0].private is False


def test_a_description_too_long_for_hugging_face_is_refused(monkeypatch):
    monkeypatch.setattr(collection, "DESCRIPTION", "x" * 151)
    with pytest.raises(collection.CollectionError, match="description is over 150"):
        want()
def test_a_public_collection_is_planned_as_public():
    plan = collection.plan(FakeApi(), want(private=False))
    assert plan.actions[0].text == "create the public collection an-org/Backdoored models"


def test_a_plan_with_a_step_nobody_wrote_is_refused():
    plan = collection.Plan("an-org/c-1", [collection.Action("rename", "rename it")])
    with pytest.raises(collection.CollectionError, match="unknown step: rename"):
        collection.apply(FakeApi([generated([])]), want(), plan)


def test_the_script_says_when_there_is_nothing_to_change(script, capsys):
    script.argv("--publish")
    assert script.main() == 0
    first = capsys.readouterr().out
    assert "3 changes to make:" in first and "done: 3 changes made" in first
    assert "nothing to change" not in first
    assert script.main() == 0
    second = capsys.readouterr().out
    assert "nothing to change: the collection already matches" in second
    assert "changes to make" not in second and "done:" not in second
