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


def test_sync_creates_the_collection_when_there_is_none():
    api = FakeApi()
    done = collection.sync(api, want())
    assert ("create", "an-org", "Backdoored models", True) in api.calls
    assert state(api) == expected_state()
    assert done[0] == "created an-org/made-1"


def test_sync_twice_changes_nothing_the_second_time():
    api = FakeApi()
    collection.sync(api, want())
    api.calls.clear()
    assert collection.sync(api, want()) == []
    assert [c[0] for c in api.calls] == ["list"]


def test_sync_puts_right_a_collection_that_was_edited_by_hand():
    items = [
        FakeItem("1", "zoo/zoo", "model", 0, "an old note"),
        FakeItem("2", "someone/unrelated", "model", 1, None),
        FakeItem("3", "some/dataset", "dataset", 2, None),
        FakeItem("4", "org/full", "model", 3, want().items[0].note),
        FakeItem("5", "org/full", "model", 4, "a second copy"),
    ]
    api = FakeApi([FakeCollection("an-org/c-1", "Backdoored models", "by hand", False, items)])
    done = collection.sync(api, want())
    assert state(api) == expected_state()
    assert api.collections[0].description == collection.DESCRIPTION
    assert api.collections[0].private is True
    assert "removed model someone/unrelated" in done and "removed dataset some/dataset" in done
    assert "updated the note of zoo/zoo" in done
    assert not any(c[0] == "create" for c in api.calls)


def test_sync_leaves_other_collections_of_the_namespace_alone():
    other = FakeCollection("an-org/other-1", "Something else", None, False, [FakeItem("9", "a/b", "model", 0)])
    api = FakeApi([other])
    collection.sync(api, want())
    assert other.items == [FakeItem("9", "a/b", "model", 0)]
    assert len(api.collections) == 2


def test_two_collections_with_the_title_is_refused():
    twins = [FakeCollection(f"an-org/c-{n}", "Backdoored models", None, True, []) for n in (1, 2)]
    with pytest.raises(collection.CollectionError, match="2 collections titled"):
        collection.sync(FakeApi(twins), want())


def test_a_description_too_long_for_hugging_face_is_refused(monkeypatch):
    monkeypatch.setattr(collection, "DESCRIPTION", "x" * 151)
    with pytest.raises(collection.CollectionError, match="description is over 150"):
        want()
