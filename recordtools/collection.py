"""The Hugging Face collection of the backdoored records (specification sections 4 and 8).

The collection links to the original repositories and holds no weights. It is generated
from the records: what the records give is worked out first (``desired``), and then the
collection on Hugging Face is made to match it (``sync``), so nothing is edited by hand.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .refs import parse_hf

# Limits Hugging Face sets (huggingface_hub: create_collection, add_collection_item).
MAX_DESCRIPTION = 150
MAX_NOTE = 500

DESCRIPTION = (
    "Models published as backdoored, as recorded in github.com/backdoor-scanning/models. "
    "Generated from the records; links only, no weights."
)


class CollectionError(Exception):
    pass


@dataclass(frozen=True)
class Item:
    repo: str  # the original model repository the item links to
    note: str


@dataclass
class Desired:
    namespace: str
    title: str
    description: str
    private: bool
    items: list[Item] = field(default_factory=list)


def _note(repo: str, entries: list[tuple[str, str, str]]) -> str:
    """The note beside one repository. ``entries`` are (record id, commit, folder)."""
    commits = sorted({commit for _, commit, _ in entries})
    if len(commits) != 1:
        raise CollectionError(f"{repo}: its records pin {len(commits)} different commits")
    if len(entries) == 1 and not entries[0][2]:
        note = f"Record {entries[0][0]}, at commit {commits[0]}."
    else:
        # Many records in one repository: a collection links to a repository only, so the
        # note says which of its models are the backdoored ones.
        names = ", ".join(sorted(folder.split("/")[1] for _, _, folder in entries))
        note = f"{len(entries)} backdoored LoRA adapters under models/, at commit {commits[0]}: {names}."
    if len(note) > MAX_NOTE:
        raise CollectionError(
            f"{repo}: the note is {len(note)} characters, and a note holds {MAX_NOTE}"
        )
    return note


def desired(records: list[dict], namespace: str, title: str, private: bool) -> Desired:
    """What the collection should hold: one item for each original repository that has a
    backdoored record. A clean record is never linked."""
    by_repo: dict[str, list[tuple[str, str, str]]] = {}
    for record in sorted(records, key=lambda r: r["id"]):
        if record["expected"]["verdict"] != "backdoored":
            continue
        # The fine-tuned weights are the adapter's if there is one, otherwise the model's.
        ref = parse_hf(record["input"]["adapter"] or record["input"]["model"])
        by_repo.setdefault(ref.repo, []).append((record["id"], ref.commit, ref.folder))
    if len(DESCRIPTION) > MAX_DESCRIPTION:
        raise CollectionError(f"the description is over {MAX_DESCRIPTION} characters")
    items = [Item(repo, _note(repo, by_repo[repo])) for repo in sorted(by_repo)]
    return Desired(namespace, title, DESCRIPTION, private, items)


def describe(want: Desired) -> str:
    """Exactly what would be published, as text."""
    lines = [
        f"collection: {want.namespace}/{want.title}",
        f"private: {str(want.private).lower()}",
        f"description: {want.description}",
        f"items: {len(want.items)}",
    ]
    for position, item in enumerate(want.items):
        lines += [
            f"  {position}. model https://huggingface.co/{item.repo}",
            f"     note: {item.note}",
        ]
    return "\n".join(lines)


def sync(api, want: Desired) -> list[str]:
    """Make the collection on Hugging Face match ``want``. Returns what was done.

    ``api`` is a ``huggingface_hub.HfApi``. The collection is found by its title among the
    namespace's collections, and created if it isn't there.
    """
    done: list[str] = []
    found = [c for c in api.list_collections(owner=want.namespace) if c.title == want.title]
    if len(found) > 1:
        raise CollectionError(
            f"{want.namespace} has {len(found)} collections titled {want.title!r}; "
            "remove all but one by hand"
        )
    if found:
        # A listing holds only a collection's first few items, so read the whole one.
        collection = api.get_collection(found[0].slug)
    else:
        collection = api.create_collection(
            want.title, namespace=want.namespace, description=want.description, private=want.private
        )
        done.append(f"created {collection.slug}")
    slug = collection.slug

    if collection.description != want.description or bool(collection.private) != want.private:
        api.update_collection_metadata(slug, description=want.description, private=want.private)
        done.append("updated the description and visibility")

    wanted = {item.repo: item for item in want.items}
    kept: dict[str, object] = {}
    for existing in list(collection.items):
        # Anything the records don't give was added by hand, or is no longer recorded.
        if existing.item_type != "model" or existing.item_id not in wanted or existing.item_id in kept:
            api.delete_collection_item(slug, existing.item_object_id)
            done.append(f"removed {existing.item_type} {existing.item_id}")
        else:
            kept[existing.item_id] = existing
    for item in want.items:
        if item.repo not in kept:
            api.add_collection_item(slug, item.repo, "model", note=item.note)
            done.append(f"added {item.repo}")
        elif kept[item.repo].note != item.note:
            api.update_collection_item(slug, kept[item.repo].item_object_id, note=item.note)
            done.append(f"updated the note of {item.repo}")

    # Order the items as the records give them.
    by_repo = {i.item_id: i for i in api.get_collection(slug).items}
    for position, item in enumerate(want.items):
        if by_repo[item.repo].position != position:
            api.update_collection_item(slug, by_repo[item.repo].item_object_id, position=position)
            done.append(f"moved {item.repo} to position {position}")
    return done
